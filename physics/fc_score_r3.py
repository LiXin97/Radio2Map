"""Formal r3 scoring of K-sample height submissions: FC (FC evaluation specification + amendment 1) and block
CRPS / interval coverage (as training/final_eval.py, raw samples, no calibration). The locked physics/fc_eval.py,
fc_eval_v2.py, fc_eval_r3.py and the r3 FC smoke plumbing (fc_v2_smoke.s5x_chunks) are imported, not modified.

One submission = one (run, condition, split) directory preds_r3/<run>/<cond>/<split> that passes `fc_eval_r3.py check`
(no --dry-run). Items = fc_eval_r3.expected_items(split) (one per tile, TX = test_tx_k).

fc        per item and draw k: fc_eval.to_int_m(heights[k]) -> gate-2 scene -> S5x render at the reference TX (FC_SEED 7)
          -> fc_eval_v2.fc_values_sets on the four r3 regions of fc_eval_v2.r3_regions(given=4): heldout =
          heldout_street_g4 (main), full = true outdoor, heldout10 = heldout_buf10_g4, given = drives 0-3. The regions do
          not depend on the condition (amendment 1 section 3: the 1 / 2 / 4-drive density curve is scored on H).
          Reference P / TX = the S5x trace of (tile, test_tx_k) from the plan built on the row's files.heights.
          Rows -> <out>/fc_<split>_<tag>_w<i>.jsonl (append + resume: keep --out on a local disk, copy back after).
          --ref gt|empty|swap scores the reference rows instead (swap partner: i + n//2 in the sorted item list, or
          the partner recorded in --regress rows).
crps      per item: training/metrics_torch.scene_metrics on heights / 255 vs the true heights (files.heights) for
          k in (1, 4, 5, 16) and final_eval.pit_and_interval at k = 16 (tie rng seed 20260920, items in scene_key order).
summarize FC columns each on its item list of reports/v2_freeze_check/r3/fc_item_lists_r3.json (fc_heldout_* on
          fc_main_ok, fc_heldout10_* on fc_buf10_ok, fc_given_* on fc_given_ok, fc_full_* on all items), aggregated by
          fc_eval.aggregate (per item mean over K, split mean, make_tables.boot CI); the condition tag gives the density
          key fc_heldout_union_<cond>. CRPS fields by evaluation.aggregate plus a boot CI on the scene values.
regress   recompute reports/v2_freeze_check/r3/fc_refrows_rows.jsonl (fc_v2_smoke, gt / empty / swap, K = 1) with this
          module's plumbing; every fc_* / n_* / floor_* field must be identical.

usage (node, CPU, FC like fc_eval: MI_VARIANT=llvm_ad_mono_polarized DRJIT_LIBLLVM_PATH=... python3.12 -s):
  fc_score_r3.py fc  --source preds_r3/<run>/<cond>/<split> --split id_test --out DIR [--worker i --nworkers n] [--threads 8]
  fc_score_r3.py fc  --ref gt --split id_test --out DIR [--max-items m]
  fc_score_r3.py crps --source preds_r3/<run>/<cond>/<split> --split id_test --out DIR [--max-items m]
  fc_score_r3.py summarize --out DIR [DIR ...] --json-out f
  fc_score_r3.py regress --out f.json [--max-rows n] [--threads 8]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

if os.environ.setdefault('R2M_DATA_VERSION', 'v2') != 'v2':     # before anything imports training/common
    sys.exit('fc_score_r3 scores v2 / r3 data: R2M_DATA_VERSION must be v2 (HEIGHT_SCALE_M 255)')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fc_eval as F  # noqa: E402
import fc_eval_r3 as F3  # noqa: E402
import fc_eval_v2 as F2  # noqa: E402

DATA_ROOT = Path(os.environ.get('R2M_DATA_ROOT', str(HERE.parents[2])))
LISTS = HERE.parent / 'reports' / 'v2_freeze_check' / 'r3' / 'fc_item_lists_r3.json'
REFROWS = HERE.parent / 'reports' / 'v2_freeze_check' / 'r3' / 'fc_refrows_rows.jsonl'
REGIONS = (('heldout', 'fc_main_ok'), ('full', None), ('heldout10', 'fc_buf10_ok'), ('given', 'fc_given_ok'))
CRPS_KS, PIT_SEED = (1, 4, 5, 16), 20260920
CODE = ('fc_score_r3.py', 'fc_eval.py', 'fc_eval_v2.py', 'fc_eval_r3.py')


def code_sha():
    return {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in CODE}


def index_rows(split):
    """scene_key -> FREEZE_INDEX row for the tiles of an id_test / ood_test split (fc_eval_r3.expected_items order)."""
    want = F3.expected_items(split)
    rows = {}
    for line in open(F3.INDEX):
        r = json.loads(line)
        k = f"{r['city']}/{r['tile_id']}"
        if k in want:
            assert int(r['test_tx_k']) == want[k], k
            rows[k] = r
    assert set(rows) == set(want), 'items without an index row'
    return dict(sorted(rows.items()))


class Truth:
    """True heights, drive masks and held-out masks per index row (files opened once per file)."""

    def __init__(self):
        self.h, self.z, self.held = {}, {}, {}

    @staticmethod
    def _table(path, names):
        z = np.load(path)
        return dict(zip(map(str, z['tile_ids']), range(len(z['tile_ids'])))), {n: z[n] for n in names(z)}

    def heights(self, r):
        p = str(DATA_ROOT / r['files']['heights'])
        if p not in self.h:
            self.h[p] = self._table(p, lambda z: ['heights'])
        pos, a = self.h[p]
        return a['heights'][pos[r['tile_id']]]

    def regions(self, r):
        p, q = str(DATA_ROOT / r['files']['drives']), str(DATA_ROOT / r['files']['heldout'])
        if p not in self.z:
            self.z[p] = zipfile.ZipFile(p)
        if q not in self.held:
            self.held[q] = self._table(q, lambda z: [n for n in z.files if n.startswith('heldout_')])
        t = r['tile_id']
        m = np.stack([F.observation_mask(json.loads(self.z[p].read(f'{t}/drive_{j}.json'))['trajs'], (F.g.N, F.g.N))
                      for j in range(4)])
        pos, hm = self.held[q]
        return F2.r3_regions(self.heights(r), m, {n: v[pos[t]] for n, v in hm.items()}, 4)


class Reference:
    """S5x trace of (tile, test TX): chunk of the plan built on the row's heights file (fc_v2_smoke.s5x_chunks)."""

    def __init__(self):
        import fc_v2_smoke
        self.where = fc_v2_smoke.s5x_chunks()
        self.cache = (None, None)

    def chunk(self, r):
        return self.where[os.path.realpath(DATA_ROOT / r['files']['heights']), r['tile_id']][0]

    def get(self, r):
        cf = self.chunk(r)
        if self.cache[0] != cf:
            self.cache = (cf, dict(np.load(cf)))
        d = self.cache[1]
        i = np.nonzero((d['tile'] == r['tile_id']) & (d['tx'] == int(r['test_tx_k'])))[0]
        if len(i) != 1:
            raise KeyError(f"{r['tile_id']} tx {r['test_tx_k']} not in {cf}")
        i = int(i[0])
        return dict(P=d['maps'][i].astype(np.float64), tx_rc=tuple(float(v) for v in d['tx_rc'][i]),
                    tx_z=float(d['tx_z'][i]), macro=bool(d['macro'][i]), roof=bool(d['roof'][i]))


class Submission:
    """(scene_key) -> heights [K,256,256] m of a checked submission directory (last few shards kept in memory)."""

    def __init__(self, src, keep=3):
        self.idx = {k: v for (k, _), v in F.submission_index(src).items()}
        self.keep, self.cache = keep, OrderedDict()

    def get(self, key):
        f, row = self.idx[key]
        if f not in self.cache:
            z = np.load(f)
            self.cache[f] = {n: z[n] for n in z.files}
            while len(self.cache) > self.keep:
                self.cache.popitem(last=False)
        return F3.load_heights(self.cache[f], row)


def checked(src, split, skip):
    if skip:
        return
    p = subprocess.run([sys.executable, str(HERE / 'fc_eval_r3.py'), 'check', '--source', str(src), '--split', split],
                       capture_output=True, text=True)
    if p.returncode:
        sys.exit(f'fc_eval_r3 check failed for {src}:\n{p.stdout[-2000:]}')


def tag_of(src):
    s = Path(src)
    return f'{s.parent.parent.name}__{s.parent.name}'        # <run>__<cond>


def manifest_sha(src):
    m = Path(src).parent.parent / 'MANIFEST.json'
    return F3.sha256(m) if m.exists() else None      # missing only with --no-check


def write_meta(out, name, **kw):
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f'.{name}.tmp'
    tmp.write_text(json.dumps(dict(kw, code_sha256=code_sha(), index_sha256=F3.sha256(F3.INDEX),
                                   lists_sha256=F3.sha256(LISTS), written=time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                                                                        time.gmtime())), indent=1))
    os.replace(tmp, out / name)


def fc_rows(sim, ref, truth, items, sources, log, done, split):
    """items: [(scene_key, row)]; sources(scene_key) -> (tag, [heights per draw]); one jsonl row per draw."""
    for key, r in items:
        tag, hs = sources(key)
        todo = [k for k in range(len(hs)) if (key, k) not in done]
        if not todo:
            continue
        ref_d, regions = ref.get(r), truth.regions(r)
        for k in todo:
            t0 = time.time()
            sim.load(F.to_int_m(hs[k]), F.SETTING, tag='fc')
            db, _ = sim.render(ref_d['tx_rc'], ref_d['tx_z'], F.SPT, F.FC_SEED)
            row = dict(split=split, source=tag, scene_key=key, city=r['city'], tx=int(r['test_tx_k']), k=k,
                       macro=ref_d['macro'], roof=ref_d['roof'], **F2.fc_values_sets(db, ref_d['P'], regions),
                       sec=round(time.time() - t0, 3))
            log.write(json.dumps(row) + '\n')
            log.flush()


def cmd_fc(a):
    rows = index_rows(a.split)
    ref, truth = Reference(), Truth()
    keys = list(rows)
    by_chunk = defaultdict(list)                              # contiguous chunk groups per worker (one chunk load each)
    for k in keys[:a.max_items] if a.max_items else keys:
        by_chunk[ref.chunk(rows[k])].append(k)
    mine = [k for j, c in enumerate(sorted(by_chunk)) if j % a.nworkers == a.worker for k in by_chunk[c]]
    if a.ref:
        partner = {k: keys[(i + len(keys) // 2) % len(keys)] for i, k in enumerate(keys)}
        tag = a.ref
        src = {'gt': lambda k: [truth.heights(rows[k])], 'empty': lambda k: [np.zeros((F.g.N, F.g.N))],
               'swap': lambda k: [truth.heights(rows[partner[k]])]}[a.ref]
        sources = lambda k: (tag, src(k))   # noqa: E731
    else:
        checked(a.source, a.split, a.no_check)
        sub, tag = Submission(a.source), tag_of(a.source)
        sources = lambda k: (tag, sub.get(k))   # noqa: E731
    out = Path(a.out)
    write_meta(out, f'fc_{a.split}_{tag}_w{a.worker:03d}.meta.json', source=a.source or a.ref, split=a.split,
               worker=a.worker, nworkers=a.nworkers, n_items=len(mine),
               manifest_sha256=None if a.ref else manifest_sha(a.source))
    fn = out / f'fc_{a.split}_{tag}_w{a.worker:03d}.jsonl'
    done = {(x['scene_key'], x['k']) for x in map(json.loads, open(fn))} if fn.exists() else set()
    sim = F.R.Sim(a.threads, f'/tmp/fc_r3_{os.getpid()}')
    with open(fn, 'a') as log:
        fc_rows(sim, ref, truth, [(k, rows[k]) for k in mine], sources, log, done, a.split)


def cmd_crps(a):
    import torch
    sys.path.insert(0, str(HERE.parent / 'training'))
    from final_eval import pit_and_interval
    from metrics_torch import scene_metrics
    from common import HEIGHT_SCALE_M
    assert HEIGHT_SCALE_M == F3.H_MAX, HEIGHT_SCALE_M
    checked(a.source, a.split, a.no_check)
    rows, truth, sub, tag = index_rows(a.split), Truth(), Submission(a.source), tag_of(a.source)
    rng = np.random.default_rng(PIT_SEED)
    out = Path(a.out)
    write_meta(out, f'crps_{a.split}_{tag}.meta.json', source=a.source, split=a.split,
               manifest_sha256=manifest_sha(a.source))
    tmp = out / f'.crps_{a.split}_{tag}.jsonl.tmp'
    with open(tmp, 'w') as f:
        for key, r in list(rows.items())[:a.max_items]:
            h = torch.from_numpy(sub.get(key) / F3.H_MAX)[:, None]           # [K,1,H,W] normalised, as the samplers
            raw = torch.from_numpy(truth.heights(r).astype(np.float64))
            m = scene_metrics(h, raw, ks=CRPS_KS)
            m[16].update(pit_and_interval(h, raw, rng))
            f.write(json.dumps(dict(split=a.split, source=tag, scene_key=key, tx=int(r['test_tx_k']),
                                    metrics={str(k): v for k, v in m.items()})) + '\n')
    os.replace(tmp, out / f'crps_{a.split}_{tag}.jsonl')


def summarize_fc(rows, lists):
    res = {}
    for region, lst in REGIONS:
        keep = [x for x in rows if lst is None or x['scene_key'] in lists[lst]]
        names = [f'{region}_{v}' for v in ('union', 'nf', 'all')] + [f'floor_f1_{region}', f'floor_frac_{region}']
        trimmed = [dict({c: x[c] for c in ('split', 'source', 'scene_key', 'tx', 'macro', 'sec')},
                        **{(n if n.startswith('floor_') else f'fc_{n}'): x[n if n.startswith('floor_') else f'fc_{n}']
                           for n in names}) for x in keep]
        for grp, o in F.aggregate(trimmed).items():
            g = res.setdefault(grp, {})
            if lst is None:                                 # full = every scored item
                g.update(n_items_scored=o['n_items'], n_samples=o['n_samples'], sec_per_sample=o.get('sec_per_sample'))
            g[f'n_items_{region}'] = o['n_items']
            g[f'list_{region}'] = lst or 'all'
            for n in names:
                g[n] = o[n]
    return res


def cmd_summarize(a):
    sys.path.insert(0, str(HERE.parent / 'training'))
    lists = {k: set(v) for k, v in json.loads(LISTS.read_text()).items() if k.startswith('fc_') and k.endswith('_ok')}
    fc, crps = [], []
    for d in a.out:
        for f in sorted(Path(d).glob('fc_*.jsonl')):
            fc += [json.loads(line) for line in open(f)]
        for f in sorted(Path(d).glob('crps_*.jsonl')):
            crps += [json.loads(line) for line in open(f)]
    res = dict(fc=summarize_fc(fc, lists) if fc else {}, crps={}, flat={}, code_sha256=code_sha(),
               lists_sha256=F3.sha256(LISTS))
    if crps:
        from evaluation import aggregate
        groups = defaultdict(list)
        for x in crps:
            groups[f"{x['split']}/{x['source']}"].append(x)
        for grp, xs in sorted(groups.items()):
            xs = sorted(xs, key=lambda x: x['scene_key'])
            res['crps'][grp] = {str(k): aggregate([dict(scene_key=x['scene_key'], metrics={str(k): {
                f: v for f, v in x['metrics'][str(k)].items() if not isinstance(v, list)}}) for x in xs], k)
                for k in CRPS_KS}                                  # list fields (PIT histograms) summed, as final_eval
            for h in ('pit_hist', 'pit_hist_bldg'):
                res['crps'][grp]['16'][f'{h}_total'] = np.sum([x['metrics']['16'][h] for x in xs], 0).tolist()
            res['crps'][grp]['crps_block_mean_m_ci95'] = F.boot([x['metrics']['16']['crps_block_mean_m'] for x in xs])[1]
    for grp, g in res['fc'].items():                          # flat keys: <split>/<run>__<cond>/<column>
        cond = grp.rsplit('__', 1)[-1]
        for region, _ in REGIONS:
            v = g[f'{region}_union']
            res['flat'][f'{grp}/fc_{region}_union'] = v['fc_db']
            res['flat'][f'{grp}/fc_{region}_union_ci95'] = v['ci95']
        res['flat'][f'{grp}/fc_heldout_union_{cond}'] = g['heldout_union']['fc_db']
    for grp, g in res['crps'].items():
        s = g['16']
        for f in ('crps_block_mean_m', 'energy_block_m', 'pixel_mean_mae_m', 'block_q05_q95_coverage_bldg',
                  'block_q05_q95_width_bldg_m', 'block_cov_empty_tol05', 'block_cov_tol05'):
            res['flat'][f'{grp}/{f}'] = s.get(f)
        res['flat'][f'{grp}/crps_block_mean_m_ci95'] = g['crps_block_mean_m_ci95']
    tmp = Path(a.json_out).with_suffix('.tmp')
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, a.json_out)
    print(json.dumps(res['flat'], indent=1))


def cmd_regress(a):
    ref_rows = [json.loads(line) for line in open(REFROWS)][:a.max_rows]
    by_tile = {}
    for split in ('id_test', 'ood_test'):
        for k, r in index_rows(split).items():
            assert r['tile_id'] not in by_tile, f"tile id {r['tile_id']} not unique"
            by_tile[r['tile_id']] = r
    ref, truth = Reference(), Truth()
    sim = F.R.Sim(a.threads, f'/tmp/fc_r3_regress_{os.getpid()}')
    bad, n = [], 0
    for x in ref_rows:
        r = by_tile[x['scene_key']]
        h = {'gt': lambda: truth.heights(r), 'empty': lambda: np.zeros((F.g.N, F.g.N)),
             'swap': lambda: truth.heights(by_tile[x['swap_with']])}[x['source']]()
        d, regions = ref.get(r), truth.regions(r)
        sim.load(F.to_int_m(h), F.SETTING, tag='fc')
        db, _ = sim.render(d['tx_rc'], d['tx_z'], F.SPT, F.FC_SEED)
        new = F2.fc_values_sets(db, d['P'], regions)
        old = {c: v for c, v in x.items() if c.startswith(('fc_', 'n_', 'floor_'))}
        n += 1
        if json.dumps(old, sort_keys=True) != json.dumps(new, sort_keys=True) or (x['tx'], x['macro']) != (
                int(r['test_tx_k']), d['macro']):
            bad.append(dict(scene_key=x['scene_key'], source=x['source'], old=old, new=new))
    rep = dict(rule='fc_score_r3 plumbing recomputes fc_v2_smoke reference rows bit for bit', refrows=str(REFROWS),
               refrows_sha256=F3.sha256(REFROWS), n_rows=n, n_identical=n - len(bad), ok=not bad, mismatches=bad[:10],
               code_sha256=code_sha())
    tmp = Path(a.out).with_suffix('.tmp')
    tmp.write_text(json.dumps(rep, indent=1))
    os.replace(tmp, a.out)
    print(json.dumps({k: rep[k] for k in ('n_rows', 'n_identical', 'ok')}))
    sys.exit(0 if rep['ok'] else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('fc')
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--source')
    g.add_argument('--ref', choices=['gt', 'empty', 'swap'])
    p.add_argument('--split', required=True, choices=list(F3.SPLIT_OF))
    p.add_argument('--out', required=True)
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--nworkers', type=int, default=1)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--max-items', type=int)
    p.add_argument('--no-check', action='store_true', help='skip fc_eval_r3 check (tests on fake submissions only)')
    p = sp.add_parser('crps')
    p.add_argument('--source', required=True)
    p.add_argument('--split', required=True, choices=list(F3.SPLIT_OF))
    p.add_argument('--out', required=True)
    p.add_argument('--max-items', type=int)
    p.add_argument('--no-check', action='store_true')
    p = sp.add_parser('summarize')
    p.add_argument('--out', nargs='+', required=True)
    p.add_argument('--json-out', required=True)
    p = sp.add_parser('regress')
    p.add_argument('--out', required=True)
    p.add_argument('--max-rows', type=int)
    p.add_argument('--threads', type=int, default=8)
    a = ap.parse_args()
    dict(fc=cmd_fc, crps=cmd_crps, summarize=cmd_summarize, regress=cmd_regress)[a.cmd](a)


if __name__ == '__main__':
    main()
