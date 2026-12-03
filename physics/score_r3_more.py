"""Re-scoring of r3 K-sample height submissions (inverse-baseline specification, section 22,
item 1). Reads existing predictions only. Imports the locked score_r3_extra.py
(7bb142da) / fc_score_r3.py (4cb6000d) / training/metrics_torch.py and changes none of them.

strata     once per split: the observability layer of every pixel and the reference TX cell ->
           reports/r3_more/strata_<split>.npz (keys sorted by scene_key; near20 / los packbits; tx_row / tx_col / tx_z) + .json.
           Layers, each pixel in the first that holds:
             near20  Euclidean distance (pixel centres, scipy.ndimage.distance_transform_edt) <= 20 px (1 px = 1 m) to the
                     given-route mask = fc_score_r3.Truth.regions 'given' (drives 0-3 OR; the FC given column's mask)
             los     the segment from the reference TX (fc_score_r3.Reference tx_rc, tx_z = v2plus_qc.tx_place on the
                     true heights) to (r, c, h_true(r, c) + 1.5 m) is not blocked: points every 0.5 px along it, none
                     within 1 px of either end; blocked when the true height of a point's cell (np.rint) >= the
                     segment height there
             rest    the others
score      one submission (--source), reference row (--ref, score_r3_extra's: empty / swap / gt / flat / shuffled /
           bldgmedian) or ladder rung (--ladder block16 / jitter3.5 / dilate2 / erode2; the shuffled rung is
           --ref shuffled) -> <out>/more_<split>_<tag>.jsonl + .meta.json, one row per item (scene_key order):
             crps_b{4,8,16,32}_m     block CRPS: metrics_torch.block_means(., b) + empirical_crps on the path of
                                     scene_metrics (draws = heights / H_MAX x H_MAX, target clip(raw, 0, H_MAX))
             crpsfair_b{..}_m        empirical_crps(fair=True); K >= 2, else None
             mae_med_m, mae_med_floor_m, mae_med_bldg_m, n_px_floor, n_px_bldg
                                     |np.median over the K draws - target|; floor = raw == 0, bldg = raw > 0
             mae_mean_m, mae_mean_floor_m, mae_mean_bldg_m   the same for the mean over K (= pixel_mean_mae_m)
             occ_brier, occ_hist_pos, occ_hist_neg [K+1], occ_auc_item
                                     p = share of the K draws with h > 0.5 m (score_r3_extra OCC_THR_M, as IoU),
                                     y = clip(truth, 0, H_MAX) > 0.5; histograms of the draw count over y / not y;
                                     occ_auc_item from them (ties 1/2), None when one class is empty
             crps_px_m               per-pixel empirical CRPS, map mean (K = 1: MAE)
             n_px_<L>, crps_px_<L>_m, mae_med_<L>_m, occ_brier_<L>   L in near20 / los / rest; None when n_px_<L> = 0
             tx_buried, tx_on_bldg [K]   fc_eval.to_int_m(h_k)[tx_row, tx_col] >= tx_z / > 0
           Regression gate (--crps FILE = the set's crps_<split>_<tag>.jsonl from score_r3_extra / fc_score_r3 crps):
           every scored item's crps_b16_m must equal crps_block_mean_m at k = K exactly and mae_mean_m match
           pixel_mean_mae_m within 1e-9 m; otherwise exit 1 and the final file is not written.
summarize  per rows file: item means of every scalar column overall, per city and as the equal-city mean
           (<col>_eqcity = mean of the city means); pooled occ_auc from the summed histograms; occ_auc_item mean and the
           items skipped; tx_buried / tx_on_bldg shares over items x draws. CIs are computed outside this script.
usage (cwd = the code root, python3 with torch + scipy, R2M_DATA_VERSION=v2):
  python3 physics/score_r3_more.py strata --split id_test [--procs 8] [--out F --max-items m]
  python3 physics/score_r3_more.py score --source preds_r3/<run>/g4/<split> --split <split> --out DIR [--crps FILE]
  python3 physics/score_r3_more.py score --ref empty --split <split> --out DIR [--crps FILE]
  python3 physics/score_r3_more.py score --ladder block16 --split <split> --out DIR
  python3 physics/score_r3_more.py summarize --rows FILE [FILE ...] --json-out F
"""
import argparse
import hashlib
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

if os.environ.setdefault('R2M_DATA_VERSION', 'v2') != 'v2':
    sys.exit('score_r3_more scores v2 / r3 data: R2M_DATA_VERSION must be v2')
PHYS = Path(__file__).resolve().parent
sys.path.insert(0, str(PHYS))
import score_r3_extra as X  # noqa: E402

S, F, F3 = X.S, X.F, X.F3
LOCKED = {'score_r3_extra.py': '7bb142da28a3a24ff730bc1834509c008e1389fa1b66e392547ecbe91dfc8bf1',
          'fc_score_r3.py': '4cb6000dcc86d61393ddef16544bcc758a63c7fa1074f627f2c4d134fd29a0dc'}
STRATA_DIR = PHYS.parent / 'reports' / 'r3_more'
BLOCKS = (4, 8, 16, 32)
NEAR_PX, RX_M, STEP_PX, END_PX = 20.0, 1.5, 0.5, 1.0
LAYERS = ('near20', 'los', 'rest')
LADDERS = ('block16', 'jitter3.5', 'dilate2', 'erode2')
JITTER_M, JITTER_SEED, GREY_PX = 3.5, 20261017, 5


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def check_locked():
    for n, s in LOCKED.items():
        if sha256(PHYS / n) != s:
            sys.exit(f'{n} is not the locked version {s[:12]}')


def code_sha():
    return dict(X.code_sha(), **{'score_r3_more.py': sha256(Path(__file__).resolve()),
                                 'metrics_torch.py': sha256(PHYS.parent / 'training' / 'metrics_torch.py')})


# ---------------------------------------------------------------- strata
def los_visible(h, tx_rc, tx_z):
    """h [N,N] true heights (m) -> bool [N,N]: (r, c, h + RX_M) visible from the TX (tx_rc, tx_z)."""
    h = np.asarray(h, np.float64)
    n = h.shape[0]
    tr, tc = float(tx_rc[0]), float(tx_rc[1])
    rr, cc = np.mgrid[0:n, 0:n].astype(np.float64)
    d = np.hypot(rr - tr, cc - tc)
    zt = h + RX_M
    s = STEP_PX * np.arange(1, int(np.ceil(d.max() / STEP_PX)) + 1)[None, :]
    vis = np.ones((n, n), bool)
    for r0 in range(0, n, 8):
        sl = slice(r0, r0 + 8)
        dd = d[sl].reshape(-1, 1)
        ok = (s > END_PX) & (s < dd - END_PX)
        t = s / np.maximum(dd, 1e-12)
        ir = np.clip(np.rint(tr + t * (rr[sl].reshape(-1, 1) - tr)).astype(np.int64), 0, n - 1)
        ic = np.clip(np.rint(tc + t * (cc[sl].reshape(-1, 1) - tc)).astype(np.int64), 0, n - 1)
        zl = tx_z + t * (zt[sl].reshape(-1, 1) - tx_z)
        vis[sl] = ~(ok & (h[ir, ic] >= zl)).any(1).reshape(-1, n)
    return vis


def strata_item(h, given, tx_rc, tx_z):
    """-> near20, los (bool [N,N], disjoint); rest = neither."""
    from scipy import ndimage
    given = np.asarray(given, bool)
    near = (ndimage.distance_transform_edt(~given) <= NEAR_PX) if given.any() else np.zeros(given.shape, bool)
    return near, los_visible(h, tx_rc, tx_z) & ~near


def _strata_block(job):
    split, keys = job
    rows, truth, ref = X.index_rows(split), S.Truth(), S.Reference()
    out = []
    for k in keys:
        r = rows[k]
        d = ref.get(r)
        near, los = strata_item(truth.heights(r), truth.regions(r)['given'], d['tx_rc'], d['tx_z'])
        out.append((k, np.packbits(near.ravel()), np.packbits(los.ravel()), int(round(d['tx_rc'][0])),
                    int(round(d['tx_rc'][1])), d['tx_z'], float(near.mean()), float(los.mean())))
    return out


def cmd_strata(a):
    import multiprocessing as mp
    check_locked()
    keys = sorted(X.index_rows(a.split))
    if a.max_items:
        keys = keys[:a.max_items]
    out = Path(a.out or STRATA_DIR / f'strata_{a.split}.npz')
    out.parent.mkdir(parents=True, exist_ok=True)
    n = max(1, min(a.procs, len(keys)))
    blocks = [(a.split, keys[i * len(keys) // n:(i + 1) * len(keys) // n]) for i in range(n)]   # contiguous: chunk cache
    t0 = time.time()
    with mp.get_context('fork').Pool(n) as pool:
        res = [x for blk in pool.map(_strata_block, blocks) for x in blk]
    assert [x[0] for x in res] == keys
    arr = dict(keys=np.array(keys), near20=np.stack([x[1] for x in res]), los=np.stack([x[2] for x in res]),
               tx_row=np.array([x[3] for x in res], np.int16), tx_col=np.array([x[4] for x in res], np.int16),
               tx_z=np.array([x[5] for x in res], np.float64))
    tmp = out.with_name(out.stem + '.tmp.npz')
    np.savez(tmp, **arr)
    os.replace(tmp, out)
    info = dict(split=a.split, n_items=len(keys), npz=out.name, npz_sha256=sha256(out), code_sha256=code_sha(),
                rule=dict(near20=f'edt to Truth.regions given <= {NEAR_PX} px', los=f'segment TX -> h_true + {RX_M} m, '
                          f'points every {STEP_PX} px, none within {END_PX} px of either end, cell = np.rint, blocked '
                          'if h_true(cell) >= segment height', rest='others', order=list(LAYERS)),
                share_mean=dict(near20=float(np.mean([x[6] for x in res])), los=float(np.mean([x[7] for x in res]))),
                test=bool(a.max_items), seconds=round(time.time() - t0, 1),
                written=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    j = out.with_suffix('.json')
    j.with_name(j.name + '.tmp').write_text(json.dumps(info, indent=1))
    os.replace(j.with_name(j.name + '.tmp'), j)
    print(json.dumps({k: info[k] for k in ('split', 'n_items', 'npz_sha256', 'share_mean', 'seconds')}))


class Strata:
    def __init__(self, path):
        z = np.load(path)
        self.pos = {str(k): i for i, k in enumerate(z['keys'])}
        self.z = {k: z[k] for k in z.files}
        self.path, self.sha = str(path), sha256(path)

    def get(self, key):
        i = self.pos[key]
        n = F.g.N
        unpack = lambda m: np.unpackbits(self.z[m][i])[:n * n].reshape(n, n).astype(bool)
        return dict(near20=unpack('near20'), los=unpack('los'), tx_row=int(self.z['tx_row'][i]),
                    tx_col=int(self.z['tx_col'][i]), tx_z=float(self.z['tx_z'][i]))


# ---------------------------------------------------------------- sources
def ladder_heights(kind, key, h):
    """Degraded true heights (spec section 22 item 4) -> int metres [N,N] (fc_eval.to_int_m)."""
    from scipy import ndimage
    h = np.asarray(h, np.float64)
    n = h.shape[0]
    if kind == 'block16':
        b = h.reshape(n // 16, 16, n // 16, 16).mean((1, 3))
        g = np.repeat(np.repeat(b, 16, 0), 16, 1)
    elif kind == 'jitter3.5':
        lab, nb = X.buildings(h)
        d = np.random.default_rng([JITTER_SEED, zlib.crc32(key.encode())]).uniform(-JITTER_M, JITTER_M, nb)
        g = h.copy()
        m = lab > 0
        g[m] = np.clip(h[m] + d[lab[m] - 1], 1, 255)
    elif kind == 'dilate2':
        g = ndimage.grey_dilation(h, size=(GREY_PX, GREY_PX))
    elif kind == 'erode2':
        g = ndimage.grey_erosion(h, size=(GREY_PX, GREY_PX))
    else:
        raise ValueError(kind)
    return F.to_int_m(g)


def sources(a, rows, truth):
    """-> (tag, K, key -> heights [K,N,N] m, missing, description)."""
    if a.ladder:
        return (f'ladder_{a.ladder}', 1, lambda k: [ladder_heights(a.ladder, k, truth.heights(rows[k])).astype(np.float64)],
                [], f'ladder {a.ladder} (spec section 22 item 4)')
    return X.sources_for(a, rows, truth)


# ---------------------------------------------------------------- per item
_T = {}


def torch_parts():
    if not _T:
        import torch
        sys.path.insert(0, str(PHYS.parent / 'training'))
        from common import HEIGHT_SCALE_M
        from metrics_torch import block_means, empirical_crps
        assert HEIGHT_SCALE_M == F3.H_MAX, HEIGHT_SCALE_M
        _T.update(torch=torch, H=HEIGHT_SCALE_M, block_means=block_means, empirical_crps=empirical_crps)
    return _T


def item_values(h, raw, K, st):
    """h [>=K,N,N] draws (m), raw true heights, st = Strata.get(key) -> dict of the row's metric fields."""
    T = torch_parts()
    torch, H, block_means, empirical_crps = T['torch'], T['H'], T['block_means'], T['empirical_crps']
    arr = np.asarray(h, np.float64)[:K]
    s = torch.from_numpy(arr / H).double() * H                       # cmd_crps -> scene_metrics path
    raw_t = torch.from_numpy(np.asarray(raw).astype(np.float64))
    y = raw_t.double().clamp(0, H)
    bldg = (raw_t > 0).numpy()
    v = {}
    for b in BLOCKS:
        bs, yb = block_means(s, b), block_means(y, b)
        v[f'crps_b{b}_m'] = float(empirical_crps(bs, yb).mean())
        v[f'crpsfair_b{b}_m'] = float(empirical_crps(bs, yb, fair=True).mean()) if K >= 2 else None
    yn = y.numpy()
    err_mean = (s.mean(0) - y).abs()
    em = err_mean.numpy()
    med = np.median(s.numpy(), axis=0)
    ed = np.abs(med - yn)
    nb = int(bldg.sum())
    nf = bldg.size - nb
    v.update(mae_med_m=float(ed.mean()), mae_med_floor_m=float(ed[~bldg].mean()) if nf else None,
             mae_med_bldg_m=float(ed[bldg].mean()) if nb else None, n_px_floor=nf, n_px_bldg=nb,
             mae_mean_m=float(err_mean.mean()), mae_mean_floor_m=float(em[~bldg].mean()) if nf else None,
             mae_mean_bldg_m=float(em[bldg].mean()) if nb else None)
    occ_t = np.clip(np.asarray(raw, np.float64), 0, F3.H_MAX) > X.OCC_THR_M
    cnt = (arr > X.OCC_THR_M).sum(0)
    brier = (cnt / K - occ_t) ** 2
    pos, neg = np.bincount(cnt[occ_t], minlength=K + 1), np.bincount(cnt[~occ_t], minlength=K + 1)
    v.update(occ_brier=float(brier.mean()), occ_hist_pos=pos.tolist(), occ_hist_neg=neg.tolist(), occ_auc_item=auc(pos, neg))
    cm = empirical_crps(s, y).numpy()
    v['crps_px_m'] = float(cm.mean())
    rest = ~(st['near20'] | st['los'])
    for name, m in (('near20', st['near20']), ('los', st['los']), ('rest', rest)):
        k = int(m.sum())
        v[f'n_px_{name}'] = k
        v[f'crps_px_{name}_m'] = float(cm[m].mean()) if k else None
        v[f'mae_med_{name}_m'] = float(ed[m].mean()) if k else None
        v[f'occ_brier_{name}'] = float(brier[m].mean()) if k else None
    ti = F.to_int_m(arr)[:, st['tx_row'], st['tx_col']]
    v.update(tx_buried=(ti >= st['tx_z']).tolist(), tx_on_bldg=(ti > 0).tolist())
    return v


def auc(pos, neg):
    """AUC from per-level counts (p increasing with the level), ties 1/2; None if a class is empty."""
    pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
    P, N = pos.sum(), neg.sum()
    if P == 0 or N == 0:
        return None
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (P * N))


def cmd_score(a):
    check_locked()
    if sum(map(bool, (a.source, a.ref, a.ladder))) != 1:
        sys.exit('one of --source / --ref / --ladder')
    rows, truth = X.index_rows(a.split), S.Truth()
    st = Strata(a.strata or STRATA_DIR / f'strata_{a.split}.npz')
    tag, K, get, missing, desc = sources(a, rows, truth)
    keys = X.scored_items(a, rows, missing)
    gate = None
    if a.crps:
        gate = {}
        for line in open(a.crps):
            x = json.loads(line)
            gate[x['scene_key']] = x['metrics'][str(K)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f'more_{a.split}_{tag}'
    tmp = out / f'.{name}.jsonl.tmp'
    bad, t0 = [], time.time()
    with open(tmp, 'w') as f:
        for key in keys:
            r = rows[key]
            v = item_values(get(key), truth.heights(r), K, st.get(key))
            if gate is not None:
                g = gate.get(key)
                if g is None or v['crps_b16_m'] != g['crps_block_mean_m'] or abs(v['mae_mean_m'] - g['pixel_mean_mae_m']) > 1e-9:
                    bad.append((key, v['crps_b16_m'], None if g is None else g['crps_block_mean_m']))
            f.write(json.dumps(dict(split=a.split, source=tag, scene_key=key, tx=int(r['test_tx_k']), K=K, **v)) + '\n')
    if bad:
        sys.exit(f'regression gate failed on {len(bad)} / {len(keys)} items vs {a.crps}: {bad[:3]}')
    X.write_meta(out, f'{name}.meta.json', source=desc, split=a.split, K=K, missing=missing, n_items=len(keys),
                 strata=st.path, strata_sha256=st.sha, regression_gate=dict(crps=a.crps, items=len(keys)) if gate else None,
                 more_code_sha256=code_sha(), spec='R3_INVERSE_BASELINES_SPEC section 22 (appendix 15) item 1',
                 test=bool(a.no_check or a.max_items or a.keys))
    os.replace(tmp, out / f'{name}.jsonl')
    print(json.dumps(dict(out=str(out / f'{name}.jsonl'), items=len(keys), K=K, gate=bool(gate),
                          seconds=round(time.time() - t0, 1))))


# ---------------------------------------------------------------- summarize
def summarize_rows(rows):
    skip = {'split', 'source', 'scene_key', 'tx', 'K', 'occ_hist_pos', 'occ_hist_neg', 'tx_buried', 'tx_on_bldg'}
    cols = [c for c in rows[0] if c not in skip]
    city = {}
    for x in rows:
        city.setdefault(x['scene_key'].split('/')[0], []).append(x)

    def means(rs):
        out = {}
        for c in cols:
            vals = [x[c] for x in rs if x[c] is not None]
            out[c] = float(np.mean(vals)) if vals else None
            if len(vals) != len(rs):
                out[f'{c}__n'] = len(vals)
        pos = np.sum([x['occ_hist_pos'] for x in rs], 0)
        neg = np.sum([x['occ_hist_neg'] for x in rs], 0)
        out['occ_auc'] = auc(pos, neg)
        out['occ_auc_item__skipped'] = sum(x['occ_auc_item'] is None for x in rs)
        out['tx_buried_share'] = float(np.mean([b for x in rs for b in x['tx_buried']]))
        out['tx_on_bldg_share'] = float(np.mean([b for x in rs for b in x['tx_on_bldg']]))
        out['n_items'] = len(rs)
        return out

    res = dict(all=means(rows), city={c: means(rs) for c, rs in sorted(city.items())})
    eq = {}
    for c in list(res['all']):
        vals = [m[c] for m in res['city'].values() if isinstance(m.get(c), float)]
        if not c.endswith(('__n', '__skipped')) and c != 'n_items' and len(vals) == len(res['city']):
            eq[f'{c}_eqcity'] = float(np.mean(vals))
    res['eqcity'] = eq
    return res


def cmd_summarize(a):
    res = {}
    for p in a.rows:
        rows = [json.loads(l) for l in open(p)]
        res[Path(p).name] = dict(summarize_rows(rows), rows_sha256=sha256(p), split=rows[0]['split'],
                                 source=rows[0]['source'], K=rows[0]['K'])
    res['_code_sha256'] = code_sha()
    t = Path(a.json_out).with_name(Path(a.json_out).name + '.tmp')
    t.write_text(json.dumps(res, indent=1))
    os.replace(t, a.json_out)
    print(json.dumps({k: dict(n=v['all']['n_items'], crps_b16_m=v['all'].get('crps_b16_m'),
                              mae_med_m=v['all'].get('mae_med_m'), occ_auc=v['all'].get('occ_auc'))
                      for k, v in res.items() if not k.startswith('_')}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('strata')
    p.add_argument('--split', required=True)
    p.add_argument('--procs', type=int, default=8)
    p.add_argument('--out')
    p.add_argument('--max-items', type=int)
    p = sp.add_parser('score')
    p.add_argument('--source')
    p.add_argument('--ref', choices=X.REFS)
    p.add_argument('--ladder', choices=LADDERS)
    p.add_argument('--split', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--crps', help='regression gate: the set crps_<split>_<tag>.jsonl')
    p.add_argument('--strata', help='default reports/r3_more/strata_<split>.npz')
    p.add_argument('--max-items', type=int)
    p.add_argument('--keys', nargs='+', help='tests only')
    p.add_argument('--allow-missing', action='store_true')
    p.add_argument('--no-check', action='store_true', help='tests on fake submissions only')
    p = sp.add_parser('summarize')
    p.add_argument('--rows', nargs='+', required=True)
    p.add_argument('--json-out', required=True)
    a = ap.parse_args()
    dict(strata=cmd_strata, score=cmd_score, summarize=cmd_summarize)[a.cmd](a)


if __name__ == '__main__':
    main()
