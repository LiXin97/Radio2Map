"""Task F (forward) evaluation (spec: the Task F evaluation specification).

Task F: height map (m) + TX (row, col, antenna height z, macro/micro) -> dense received power (dBm, 256x256, [-120, -70]).
A submission is a directory of npz shards: scene_key [n] str, tx [n] int, maps [n, K, 256, 256] dBm (float16/32; K = 1
for a deterministic model, K_F = 4 for a generative one). Each sample is clipped to [-120, -70] (not rounded) and scored
on its own; an item is the mean of its K sample scores (never the score of the sample-mean map). Pixels where both the
reference P and the prediction are at the floor (-120) are dropped ('union', the FC rule). Columns (spec section 3):
  rmse_out_union      MAIN: RMSE (dB) over the union pixels that are outdoor (true height 0)
  rmse_union          RMSE (dB) over the union pixels of the full map (buildings included)
  rmse_route_union    same, on route pixels (groups 0-9, training/build_cache.observation_mask rasterisation)
  floor_f1            floor agreement F1 over the full map
  nmse                sum (x_hat - x)^2 / sum x^2 over the full map, x = (P + 120) / 50
  pts_main_union      FC's measurement-point statistic on this map (fc_eval.fc_values): median |error| (dB) on the
  pts_given_union     union points of routes 1-9 minus route 0 / of route 0; on a forward map from the TRUE heights
                      this is the RT reference row (the model's own forward error floor at the measurement points)
  diagnostics         mae_union, rmse_nf (P > -120 only), rmse_all (every pixel), floor_frac (reference floor share),
                      n_union
Reference 'v1resim': sim_v2/v1_resim_s5x chunks (v1 geometry, S5x, macro/micro TX rule) + v1 routes; test entry =
(block, tx 1), as FC spec section 1 (v2 / v2+: the (block, tx) list comes from the packaged test manifest instead). Splits: artifacts/prospective_splits.json (test sets equal fc_eval.split_keys).

The pack step splits each split into a public input file (heights, TX metadata: what a model may read) and a private
reference file (P, route pixels: only this script reads it). The three reference rows (truth seed 7, empty, swapped
geometry; spec section 5) are S5x full maps that the team stores as submission shards in sim_v2/fc_ref_maps
(maps_<split>_<gt|empty|swap>_w<i>.npz; select one with --pattern). Diagnostic row computed here: 'swapmap' (the
whole reference map of the block n//2 further in the sorted split). Light subset (spec section 4, shared by both
directions): 200 keys per split, sorted scene_key, np.random.default_rng(20261011).choice(n, 200, replace=False).

usage (CPU, numpy only, one process):
  taskf_eval.py pack --split id_test [--available-only]          -> fwd_data/v1resim/<split>_{inputs,ref}.npz
  taskf_eval.py score --split id_test --source DIR|swapmap --out DIR [--tag name] [--pattern 'maps_id_test_gt_*.npz']
  taskf_eval.py summarize --out DIR [--json-out f]
  taskf_eval.py light --version v1 --splits id_test ood_test       -> artifacts/light_subset_<version>.json
"""
import argparse
import json
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fc_eval as F            # noqa: E402
import v1_resim as R           # noqa: E402

g = F.g
N, FLOOR, CEIL = g.N, g.FLOOR, g.CEIL
MIN_POINTS = F.MIN_POINTS
COND_TX = F.COND_TX
SPLITS = g.CODE / 'artifacts' / 'prospective_splits.json'
PACK = g.ROOT / 'fwd_data' / 'v1resim'
MAIN = 'rmse_out_union'
LIGHT_SEED, LIGHT_N = 20261011, 200
STRATA = ('stratum', 'city_role', 'height_quality')   # optional per-entry strings in the inputs pack (spec 4)
METRICS = ('rmse_out_union', 'rmse_union', 'rmse_route_union', 'floor_f1', 'nmse', 'pts_main_union', 'pts_given_union',
           'mae_union', 'rmse_nf', 'rmse_all', 'floor_frac')


def split_keys(split):
    v = json.loads(SPLITS.read_text())[split]
    return sorted(f'{c}/{b}' for c, bs in v.items() for b in bs) if isinstance(v, dict) else sorted(v)


def npz_member(path, name):
    """Memory-map one stored (uncompressed) member of an npz so a few rows cost a few reads, not the whole chunk."""
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(name + '.npy')
    if info.compress_type != zipfile.ZIP_STORED:
        return np.load(path)[name]
    with open(path, 'rb') as f:
        f.seek(info.header_offset)
        h = f.read(30)
        f.seek(info.header_offset + 30 + int.from_bytes(h[26:28], 'little') + int.from_bytes(h[28:30], 'little'))
        version = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = read(f)
        offset = f.tell()
    return np.memmap(path, dtype=dtype, mode='r', shape=shape, offset=offset, order='F' if fortran else 'C')


def pack_paths(split, root=PACK):
    return Path(root) / f'{split}_inputs.npz', Path(root) / f'{split}_ref.npz'


def cmd_pack(a):
    keys = split_keys(a.split)
    ref = F.V1Resim()
    by_chunk = defaultdict(list)
    for k in keys:
        by_chunk[ref.chunk_of(k)].append(k)
    rows, missing = {}, []
    for c in sorted(by_chunk):
        p = ref.root / 'chunks' / f'chunk_{c:04d}.npz'
        if not p.exists():
            missing += by_chunk[c]
            continue
        z = np.load(p)
        blk, tx = z['block'], z['tx']
        maps = npz_member(p, 'maps')
        for k in by_chunk[c]:
            i = np.nonzero((blk == k) & (tx == COND_TX))[0]
            if len(i) != 1:
                raise KeyError(f'{k} tx {COND_TX} not in chunk {c}')
            i = int(i[0])
            rows[k] = dict(P=np.array(maps[i]), tx_rc=z['tx_rc'][i], tx_z=z['tx_z'][i], macro=z['macro'][i],
                           roof=z['roof'][i])
    if missing and not a.available_only:
        raise SystemExit(f'{len(missing)} blocks of {a.split} have no chunk yet (use --available-only for development)')
    ks = sorted(rows)
    main_given = [F.route_sets(k) for k in ks]
    out_in, out_ref = pack_paths(a.split, a.pack)
    out_in.parent.mkdir(parents=True, exist_ok=True)
    common = dict(scene_key=np.array(ks), tx=np.full(len(ks), COND_TX, np.int16))
    np.savez(out_in, **common,
             heights=np.stack([g.load_block(*k.split('/')) for k in ks]).astype(np.uint8),
             tx_rc=np.stack([rows[k]['tx_rc'] for k in ks]).astype(np.float32),
             tx_z=np.array([rows[k]['tx_z'] for k in ks], np.float32),
             macro=np.array([rows[k]['macro'] for k in ks], bool), roof=np.array([rows[k]['roof'] for k in ks], bool),
             city_role=np.full(len(ks), 'heldout' if a.split == 'ood_test' else 'train'),
             complete=np.array(not missing), n_split=np.array(len(keys)))
    np.savez(out_ref, **common, P=np.stack([rows[k]['P'] for k in ks]).astype(np.int8),
             route_main=np.packbits(np.stack([m for m, _ in main_given]), axis=-1),
             route_given=np.packbits(np.stack([gv for _, gv in main_given]), axis=-1),
             complete=np.array(not missing), n_split=np.array(len(keys)))
    print(json.dumps(dict(split=a.split, n=len(ks), n_split=len(keys), missing=len(missing),
                          inputs=str(out_in), ref=str(out_ref))))


def load_pack(split, root=PACK):
    pi, pr = pack_paths(split, root)
    zi, zr = dict(np.load(pi)), dict(np.load(pr))
    assert (zi['scene_key'] == zr['scene_key']).all()
    for r in ('route_main', 'route_given'):
        zr[r] = np.unpackbits(zr[r], axis=-1, count=N).astype(bool)
    zr['routes'] = zr['route_main'] | zr['route_given']
    return zi, zr


def taskf_values(pred, P, h_true, route):
    """Per-sample Task F columns (spec section 3). pred: dBm map (any float; clipped here, not rounded);
    P: reference dBm map; h_true: true heights (m), for the outdoor diagnostic; route: route pixels (groups 0-9)."""
    s = np.clip(np.asarray(pred, np.float64), FLOOR, CEIL)
    P = np.asarray(P, np.float64)
    e = s - P
    pf, sf = P <= FLOOR, s <= FLOOR
    U = ~(pf & sf)

    def rmse(T):
        return float(np.sqrt(np.mean(e[T] ** 2))) if T.sum() >= MIN_POINTS else None

    tp, fp, fn = int((pf & sf).sum()), int((~pf & sf).sum()), int((pf & ~sf).sum())
    x, xh = (P - FLOOR) / (CEIL - FLOOR), (s - FLOOR) / (CEIL - FLOOR)
    den = float((x ** 2).sum())
    return dict(rmse_union=rmse(U), rmse_route_union=rmse(route & U),
                floor_f1=2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None,
                nmse=float(((xh - x) ** 2).sum() / den) if den > 0 else None,
                mae_union=float(np.mean(np.abs(e[U]))) if U.sum() >= MIN_POINTS else None,
                rmse_nf=rmse(~pf), rmse_all=rmse(np.ones_like(U)), rmse_out_union=rmse(U & (h_true == 0)),
                floor_frac=float(pf.mean()), n_union=int(U.sum()))


def point_values(pred, P, main, given):
    """FC spec section 4-5 statistic of a predicted map at the measurement points (union points, median |error|)."""
    v = F.fc_values(np.asarray(pred, np.float64), np.asarray(P, np.float64), (main, given))
    return dict(pts_main_union=v['fc_main_union'], pts_given_union=v['fc_given_union'])


def submission_index(d, pattern='*.npz'):
    """(scene_key, tx) -> (file, row) over the shards of a submission directory matching pattern."""
    idx = {}
    for f in sorted(Path(d).glob(pattern)):
        z = np.load(f)
        for r, (k, t) in enumerate(zip(z['scene_key'], z['tx'])):
            if (str(k), int(t)) in idx:
                raise ValueError(f'duplicate entry {k} tx {t} in {f} (narrow --pattern)')
            idx[(str(k), int(t))] = (f, r)
    return idx


def light_subset(split, ordered=False):
    """The shared light subset; ordered=True returns the keys in draw order (a prefix of it is the nested smaller
    subset used when the API budget runs short, e.g. for GPT Image 2)."""
    keys = split_keys(split)
    pick = np.random.default_rng(LIGHT_SEED).choice(len(keys), min(LIGHT_N, len(keys)), replace=False)
    return [keys[i] for i in pick] if ordered else sorted(keys[i] for i in pick)


def cmd_light(a):
    out = g.CODE / 'artifacts' / f'light_subset_{a.version}.json'
    d = dict(rule=f'per split: sorted scene_key, np.random.default_rng({LIGHT_SEED}).choice(n, {LIGHT_N}, '
                  'replace=False); entry = condition TX + route group 0 (FC spec section 1); shared by Task I and Task F '
                  '(TASKF_EVAL_SPEC section 4)',
             data=a.version, cond_tx=COND_TX, route_group=F.COND_ROUTE,
             splits={s: light_subset(s) for s in a.splits},
             order={s: light_subset(s, ordered=True) for s in a.splits})
    if out.exists() and json.loads(out.read_text())['splits'] != d['splits']:
        raise SystemExit(f'{out} exists with a different subset; not overwritten')
    out.write_text(json.dumps(d, indent=1))
    print(json.dumps(dict(out=str(out), n={s: len(v) for s, v in d['splits'].items()})))


def cmd_score(a):
    zi, zr = load_pack(a.split, a.pack)
    keys = [str(k) for k in zi['scene_key']]
    pos = {k: i for i, k in enumerate(keys)}
    if a.source == 'swapmap':
        full = split_keys(a.split)
        partner = {k: full[(i + len(full) // 2) % len(full)] for i, k in enumerate(full)}
        sub, tag = None, 'swapmap'
    else:
        sub, tag = submission_index(a.source, a.pattern), a.tag or Path(a.source).name
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fn = out / f'taskf_{a.split}_{tag}.jsonl'
    if fn.exists():
        fn.unlink()        # scoring is cheap and deterministic: always rewrite
    skipped, missing, t0 = 0, [], time.time()
    with open(fn, 'w') as log:
        cache = (None, None)
        for k in keys:
            i = pos[k]
            tx = int(zi['tx'][i])
            if sub is None:
                if partner[k] not in pos:      # development pack without the partner block
                    skipped += 1
                    continue
                maps = zr['P'][pos[partner[k]]][None].astype(np.float32)
            else:
                if (k, tx) not in sub:
                    missing.append(k)
                    continue
                f, row = sub[(k, tx)]
                if cache[0] != f:
                    cache = (f, np.load(f)['maps'])
                maps = np.asarray(cache[1][row], np.float32)
                if maps.ndim != 3 or maps.shape[1:] != (N, N):
                    raise ValueError(f'{k}: maps[row] must be [K, {N}, {N}], got {maps.shape}')
                if not np.isfinite(maps).all():
                    raise ValueError(f'{k}: non-finite values in the submission')
            h = zi['heights'][i].astype(np.int64)
            for kk, m in enumerate(maps):
                row = dict(split=a.split, source=tag, scene_key=k, tx=tx, k=kk, city=k.split('/')[0],
                           macro=bool(zi['macro'][i]), roof=bool(zi['roof'][i]),
                           **{f: str(zi[f][i]) for f in STRATA if f in zi},
                           **taskf_values(m, zr['P'][i], h, zr['routes'][i]),
                           **point_values(m, zr['P'][i], zr['route_main'][i], zr['route_given'][i]))
                log.write(json.dumps(row) + '\n')
    if missing and not a.allow_missing:
        raise SystemExit(f'{len(missing)} entries missing from the submission, e.g. {missing[:3]}')
    print(json.dumps(dict(split=a.split, source=tag, n_items=len(keys) - skipped - len(missing), skipped=skipped,
                          missing=len(missing), complete_pack=bool(zi['complete']), sec=round(time.time() - t0, 1),
                          out=str(fn))))


def summarize_items(items, col):
    """items: {(scene_key, tx): [sample rows]} -> mean, CI, n, null items, within-item SD for one column."""
    per, sd, null = [], [], 0
    for key in sorted(items):
        v = [r[col] for r in items[key]]
        if any(x is None for x in v):
            null += 1
            continue
        per.append(float(np.mean(v)))
        sd.append(float(np.std(v)))
    m, ci = F.boot(per) if per else (None, None)
    return dict(mean=m, ci95=ci, n=len(per), null_items=null, within_item_sd=float(np.mean(sd)) if sd else None)


def aggregate(rows):
    """Spec section 4: per item mean over its K samples, items with a null sample dropped (counted), split mean with
    the make_tables.boot CI; also by TX type, by city and by each STRATA field present; drop of every other split
    (ood_test, ...) relative to id_test for the same source."""
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r['split'], r['source'])][(r['scene_key'], r['tx'])].append(r)
    res = {}
    for (split, source), items in sorted(groups.items()):
        o = dict(n_items=len(items), n_samples=sum(len(v) for v in items.values()),
                 K=sorted({len(v) for v in items.values()}))
        for col in METRICS:
            o[col] = summarize_items(items, col)
            for field, vals in (('macro', (True, False)), ('city', None)) + tuple((f, None) for f in STRATA):
                vals = vals or sorted({v[0].get(field) for v in items.values()} - {None})
                for val in vals:
                    sub = {k: v for k, v in items.items() if v[0].get(field) == val}
                    if sub:
                        name = {True: 'macro', False: 'micro'}.get(val, val) if field == 'macro' else f'{field}={val}'
                        o[col][name] = {kk: vv for kk, vv in summarize_items(sub, col).items()
                                        if kk in ('mean', 'n', 'null_items')}
        res[f'{split}/{source}'] = o
    for key, o in list(res.items()):
        split, source = key.split('/', 1)
        idt = res.get(f'id_test/{source}')
        if split != 'id_test' and idt:
            res[f'drop_vs_id/{split}/{source}'] = {c: (o[c]['mean'] - idt[c]['mean']
                                                       if None not in (o[c]['mean'], idt[c]['mean']) else None)
                                                   for c in METRICS}
    return res


def cmd_summarize(a):
    res = aggregate([json.loads(l) for f in sorted(Path(a.out).glob('taskf_*.jsonl')) for l in open(f)])
    print(json.dumps(res, indent=1))
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['pack', 'score', 'summarize', 'light'])
    ap.add_argument('--split', default='id_test')
    ap.add_argument('--splits', nargs='+', default=['id_test', 'ood_test'])
    ap.add_argument('--version', default='v1')
    ap.add_argument('--source', default='swapmap')
    ap.add_argument('--pattern', default='*.npz')
    ap.add_argument('--tag')
    ap.add_argument('--pack', default=str(PACK))
    ap.add_argument('--available-only', action='store_true')
    ap.add_argument('--allow-missing', action='store_true')
    ap.add_argument('--out')
    ap.add_argument('--json-out')
    a = ap.parse_args()
    dict(pack=cmd_pack, score=cmd_score, summarize=cmd_summarize, light=cmd_light)[a.cmd](a)


if __name__ == '__main__':
    main()
