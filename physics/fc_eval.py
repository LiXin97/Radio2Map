"""Forward-consistency (FC) evaluation (spec: the FC evaluation specification).

Each sample height map is rounded to integer metres, turned into the gate-2 welded scene, re-simulated with S5x at the
reference TX (row, col, z from the reference metadata; Monte Carlo seed 7, data uses 42), clipped to [-120, -70] dBm,
and compared with the reference map P on route pixels: main FC = routes 1-9 minus route 0, given FC = route 0, both on
the 'union' points (drop only points where measured and simulated are both floor) -> columns fc_main_union /
fc_given_union; per-sample median |error| (dB), mean over the K samples, mean over the split (>= 50 points).
fc_*_nf, fc_*_all and floor_* are diagnostics (spec section 4).

Reference: 'v1resim' = sim_v2/v1_resim_s5x chunks (v1 geometry, S5x, macro/micro TX rule) + v1 routes.
Sources: a submission directory of npz shards (scene_key [n], tx [n], heights [n,K,256,256] m) or the reference rows
'gt' (true heights), 'empty' (all zero), 'swap' (true heights of the block n//2 further in the sorted split list).

Importable, simulator-free API (for round-trip RT and other route-pixel metrics; P_hat is any predicted dBm map):
  route_sets(scene_key) -> (main, given) route masks;  fc_values(P_hat, P, sets) -> per-sample metric row fields;
  aggregate(rows) -> split summaries with the bootstrap CI;  split_keys(split);  V1Resim().get(key, tx) -> P, TX meta.
  (importing this module needs only numpy + training/build_cache; Sionna is imported only when a Sim is built.)

usage (CPU: MI_VARIANT=llvm_ad_mono_polarized DRJIT_LIBLLVM_PATH=..., or GPU with OptiX):
  fc_eval.py run --split id_test --source gt|empty|swap|<submission dir> --worker i --nworkers n --out DIR [--max-items m]
  fc_eval.py summarize --out DIR [--json-out f]
"""
import argparse
import json
import os
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'gate2_tools'))
sys.path.insert(0, str(HERE.parent / 'training'))
import gate2_sim as g          # noqa: E402
import explore as X            # noqa: E402
import v1_resim as R           # noqa: E402
from build_cache import observation_mask  # noqa: E402

SETTING = 'S5x'
SPT = X.SPT[SETTING]
FC_SEED = 7
MIN_POINTS = 50
COND_TX, COND_ROUTE = 1, 0
V1RESIM = g.ROOT / 'sim_v2' / 'v1_resim_s5x'
BOOT_SEED, BOOT_N = 20260918, 2000


def split_keys(split):
    d = json.loads(g.SPLITS.read_text())
    if split == 'ood_test':
        return sorted(f'{c}/{b}' for c, bs in d['ood_test'].items() for b in bs)
    name = {'id_test': 'test', 'model_selection': 'val'}.get(split, split)
    return sorted(f'{c}/{b}' for c, s in d['splits_by_city'].items() for b in s.get(name, []))


class V1Resim:
    """Reference maps / TX metadata from the v1 re-simulation chunks (chunk = sorted-block index // 20)."""

    def __init__(self, root=V1RESIM):
        self.root = Path(root)
        self.pos = {k: i for i, k in enumerate(R.all_blocks())}
        self.cache = (None, None)

    def chunk_of(self, key):
        return self.pos[key] // R.BPC

    def get(self, key, tx):
        c = self.chunk_of(key)
        if self.cache[0] != c:
            self.cache = (c, dict(np.load(self.root / 'chunks' / f'chunk_{c:04d}.npz')))
        d = self.cache[1]
        i = np.nonzero((d['block'] == key) & (d['tx'] == tx))[0]
        if len(i) != 1:
            raise KeyError(f'{key} tx {tx} not in chunk {c}')
        i = int(i[0])
        return dict(P=d['maps'][i].astype(np.float64), tx_rc=tuple(float(v) for v in d['tx_rc'][i]),
                    tx_z=float(d['tx_z'][i]), macro=bool(d['macro'][i]), roof=bool(d['roof'][i]))


def route_sets(key):
    """-> boolean route masks (main = routes 1-9 minus route 0, given = route 0) (spec section 4)."""
    m = [observation_mask(json.loads((g.DATASET / key / f'trajectories_{k}.json').read_text())['trajs'], (g.N, g.N))
         for k in range(10)]
    return np.logical_or.reduce(m[1:]) & ~m[0], m[0]


def fc_values(sim_db, P, sets):
    """Per route set, three point sets (draft; the spec picks one as FC, the others are diagnostics):
    nf = measured non-floor (P > -120); union = either measured or simulated non-floor (drops only both-floor points);
    all = every route point. Error |clip(sim) - P| on [-120, -70]; also floor agreement F1 on the route points."""
    s = np.clip(sim_db, g.FLOOR, g.CEIL)
    pf, sf = P <= g.FLOOR, s <= g.FLOOR
    out = {}
    for name, S in zip(('main', 'given'), sets):
        for var, T in (('nf', S & ~pf), ('union', S & ~(pf & sf)), ('all', S)):
            n = int(T.sum())
            out[f'n_{name}_{var}'] = n
            out[f'fc_{name}_{var}'] = float(np.median(np.abs(s[T] - P[T]))) if n >= MIN_POINTS else None
        tp, fp, fn = int((S & pf & sf).sum()), int((S & ~pf & sf).sum()), int((S & pf & ~sf).sum())
        out[f'floor_f1_{name}'] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
        out[f'floor_frac_{name}'] = float(pf[S].mean()) if S.any() else None
    return out


def to_int_m(h):
    return np.round(np.clip(np.asarray(h, np.float64), 0, 255)).astype(np.int64)


def submission_index(d):
    """(scene_key, tx) -> (file, row) over the npz shards of a submission directory."""
    idx = {}
    for f in sorted(Path(d).glob('*.npz')):
        z = np.load(f)
        for r, (k, t) in enumerate(zip(z['scene_key'], z['tx'])):
            idx[(str(k), int(t))] = (f, r)
    return idx


def cmd_run(a):
    keys = split_keys(a.split)
    ref = V1Resim()
    items = [(k, COND_TX) for k in keys]
    if a.available_only:   # development: only blocks whose reference chunk is already written
        items = [it for it in items if (ref.root / 'chunks' / f'chunk_{ref.chunk_of(it[0]):04d}.npz').exists()]
    if a.max_items:
        items = items[:a.max_items]
    partner = {k: keys[(i + len(keys) // 2) % len(keys)] for i, k in enumerate(keys)}
    # contiguous chunk groups per worker (one npz read per chunk)
    by_chunk = defaultdict(list)
    for it in items:
        by_chunk[ref.chunk_of(it[0])].append(it)
    mine = [it for j, c in enumerate(sorted(by_chunk)) if j % a.nworkers == a.worker for it in by_chunk[c]]
    sub = None if a.source in ('gt', 'empty', 'swap') else submission_index(a.source)
    tag = a.source if sub is None else Path(a.source).name
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    fn = out / f'fc_{a.split}_{tag}_w{a.worker:03d}.jsonl'
    if fn.exists():
        done = {(r['scene_key'], r['tx'], r['k']) for r in map(json.loads, open(fn))}
    log = open(fn, 'a')
    sim = R.Sim(a.threads, f'/tmp/fc_{os.getpid()}')
    saved = dict(scene_key=[], tx=[], maps=[])   # --save-maps: simulated maps (float16 dBm, clipped, not rounded)
    for key, tx in mine:
        r = ref.get(key, tx)
        sets = route_sets(key)
        if sub is None:
            hs = {'gt': lambda: [g.load_block(*key.split('/'))], 'empty': lambda: [np.zeros((g.N, g.N), np.int64)],
                  'swap': lambda: [g.load_block(*partner[key].split('/'))]}[a.source]()
        else:
            f, row = sub[(key, tx)]
            hs = np.load(f)['heights'][row]
        for k, h in enumerate(hs):
            if (key, tx, k) in done:
                continue
            t0 = time.time()
            sim.load(to_int_m(h), SETTING, tag='fc')
            db, _ = sim.render(r['tx_rc'], r['tx_z'], SPT, FC_SEED)
            if a.save_maps and k == 0:
                saved['scene_key'].append(key); saved['tx'].append(tx)
                saved['maps'].append(np.clip(db, g.FLOOR, g.CEIL).astype(np.float16)[None])
            row = dict(split=a.split, source=tag, scene_key=key, tx=tx, k=k, macro=r['macro'], roof=r['roof'],
                       **fc_values(db, r['P'], sets), sec=round(time.time() - t0, 3),
                       rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
            log.write(json.dumps(row) + '\n')
            log.flush()
    if a.save_maps and saved['tx']:
        d = Path(a.save_maps)
        d.mkdir(parents=True, exist_ok=True)
        dst = d / f'maps_{a.split}_{tag}_w{a.worker:03d}.npz'
        tmp = dst.with_suffix('.tmp.npz')
        np.savez(tmp, scene_key=np.array(saved['scene_key']), tx=np.array(saved['tx'], np.int16),
                 maps=np.stack(saved['maps']))
        os.replace(tmp, dst)


def boot(d):
    d = np.asarray(d, float)
    b = d[np.random.default_rng(BOOT_SEED).integers(0, len(d), (BOOT_N, len(d)))].mean(1)
    return float(d.mean()), [float(x) for x in np.quantile(b, [.025, .975])]


def aggregate(rows):
    """Importable summary (spec section 5) of per-sample metric rows. Each row needs split, source, scene_key, tx,
    macro (bool) and metric columns named fc_* (dB, None = fewer than MIN_POINTS points) or floor_*; optional sec.
    -> {'<split>/<source>': {metric: {fc_db, ci95, n, null_items, within_item_sd, macro, micro}, n_items, ...}}:
    per item mean over its K samples, items with any null sample dropped (counted), split mean, make_tables.boot CI."""
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r['split'], r['source'])][(r['scene_key'], r['tx'])].append(r)
    res = {}
    for (split, source), items in sorted(groups.items()):
        first = next(iter(items.values()))[0]
        o = dict(n_items=len(items), n_samples=sum(len(v) for v in items.values()))
        if 'sec' in first:
            o['sec_per_sample'] = float(np.mean([r['sec'] for v in items.values() for r in v]))
        names = sorted(k[3:] for k in first if k.startswith('fc_')) + sorted(k for k in first if k.startswith('floor_'))
        for name in names:
            col = name if name.startswith('floor_') else f'fc_{name}'
            per, sd, null = [], [], 0
            for key in sorted(items):
                v = [r[col] for r in items[key]]
                if any(x is None for x in v):
                    null += 1
                    continue
                per.append(float(np.mean(v)))
                sd.append(float(np.std(v)))
            m, ci = boot(per) if per else (None, None)
            o[name] = dict(fc_db=m, ci95=ci, n=len(per), null_items=null, within_item_sd=float(np.mean(sd)) if sd else None)
            for typ in ('macro', 'micro'):
                pv = [float(np.mean([r[col] for r in items[k]])) for k in sorted(items)
                      if items[k][0].get('macro') == (typ == 'macro') and all(r[col] is not None for r in items[k])]
                o[name][typ] = dict(fc_db=float(np.mean(pv)) if pv else None, n=len(pv))
        res[f'{split}/{source}'] = o
    return res


def cmd_summarize(a):
    res = aggregate([json.loads(l) for f in sorted(Path(a.out).glob('fc_*.jsonl')) for l in open(f)])
    print(json.dumps(res, indent=1))
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['run', 'summarize'])
    ap.add_argument('--split', default='id_test')
    ap.add_argument('--source', default='gt')
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--nworkers', type=int, default=1)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--max-items', type=int)
    ap.add_argument('--available-only', action='store_true')
    ap.add_argument('--save-maps', help='dir: also save the k=0 simulated map per item (float16 dBm, clipped, not rounded)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--json-out')
    a = ap.parse_args()
    dict(run=cmd_run, summarize=cmd_summarize)[a.cmd](a)


if __name__ == '__main__':
    main()
