"""Build the v2 benchmark training cache (v2+ cities) in the build_cache.py format, readable by datasets.GPUSplit.

Same files as build_cache.py, per split:
  <split>_height.npy  float32 [N,256,256]     <city>_heights_v2.npz heights (integer metres 0-255, not clipped at 100)
  <split>_rssi.npy    uint8   [N,21,256,256]  clip(dBm,-120,-70)+120 of the S5x trace for TX k = 1..20, then slot 21 =
                                              the tile's test_tx_k (tx id 0 in meta; a copy even when k <= 20)
  <split>_mask.npy    uint8   [N,10,256,32]   np.packbits(observation mask) of drive routes j = 0..9
  <split>_meta.json   scene keys ('<city>/<tile_id>'), tx_ids [1..20, 0], traj_ids [0..9], index_pairs, per-scene stats
TX rule: train on k = 1..20 of the 100 traced TX; evaluation uses only test_tx_k; model selection uses TX 1.
index_pairs: id_test / ood_test [(0, 0)] (test TX, given route 0); model_selection [(1, 0)]; train all (k, j), k 1..20,
j 0..9. Splits: index split train / val / test / holdout -> train / model_selection / id_test / ood_test.
Sources: the frozen index data/v2_freeze/FREEZE_INDEX.jsonl (one file for all cities; each row names its heights and
drive-route files in files.heights / files.trajectories, relative to the data root R2M_DATA_ROOT) or, for development, a glob of
per-city *_index.jsonl with <prefix>_heights_v2.npz and <prefix>_trajectories_v2_drive.zip next to each (never the
corridor zips). Maps come from the S5x plan under sim_v2 that traced the tile from the same heights file (plans
are matched by heights file, not only by tile id). A kept tile without a trace is an error unless --allow-missing
(development samples only). Masks use build_cache.observation_mask. Scene key '<city>/<tile_id>' (city = the index row's
city, e.g. newyork for both the main and the core area; per_scene carries city_key and set).

Routes r3 (frozen index rows with files.drives / files.heldout; schema radio2map-v2bench-cache-2, meta
route_rule 'r3-16draw4'):
  <split>_mask.npy     uint8 [N,P,256,32]  packbits of drive 0..P-1 (<tile>/drive_{j}.json in files.drives; P = --pool 16;
                                           a missing or empty drive is an all-zero slot, meta drive_nonempty [N][P])
  <split>_heldout.npy  uint8 [N,H,256,32]  copied from files.heldout (np.packbits axis=-1, big; [y,x]): heldout_street_g4
                                           (main FC) then whichever of heldout_buf10_g4 / heldout_street_g2 /
                                           heldout_buf10_g2 the files have, meta heldout_names
  Trajectory id = draw number (datasets.CacheSplit.drive_slots): draw 0 = the given drives 0..G-1 (G = --given 4;
  selection / test / holdout; an empty given drive stays empty); draw d >= 1: rng =
  default_rng([draw_seed, crc32(scene_key), tx, d]), n = draw_min if draw_min == draw_max else
  rng.integers(draw_min, draw_max + 1) (--draw-min / --draw-max, default 4 / 4), then min(n, #non-empty) drives drawn
  uniformly without replacement from the scene's non-empty drives. The mask is the OR of the drawn drives (per-item deterministic draws instead of a 1,820-row table).
  index_pairs: train (k, d) for k 1..20, d 1..--draws (64); model_selection [(1, 0)], id_test / ood_test [(0, 0)].
  Route points on building pixels stay in the mask with Y = 0: the cache sets rssi to 0 (= -120 dBm) on every
  building pixel (heights_v2 > 0) of every TX slot and counts the pixel-slots that were not floor before (per_scene
  rssi_building_nonfloor; 1,537 in the 15-tile pilot, mostly low buildings under the 1.5 m receiver plane).

usage (node, CPU only): python3.12 -s training/build_cache_v2.py --index ../data/v2_freeze/FREEZE_INDEX.jsonl --out /tmp/r2m_cache/v2bench
       [--splits train model_selection id_test ood_test] [--cities a b] [--limit n] [--workers 32] [--allow-missing]
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_cache import observation_mask  # noqa: E402
from common import POWER_HIGH_DBM, POWER_LOW_DBM, sha256_file, sha256_json, write_json  # noqa: E402

SIZE = 256
SIM = Path(__file__).resolve().parents[2] / 'sim_v2'
CODE = Path(__file__).resolve().parents[1]     # plan.json relative paths (plans are made with cwd = the code root)
DATA_ROOT = Path(os.environ.get('R2M_DATA_ROOT', str(Path(__file__).resolve().parents[3])))    # frozen index: files.* are relative to this
TX_IDS = list(range(1, 21)) + [0]          # 0 = the tile's test_tx_k
TRAJ_IDS = list(range(10))
HELDOUT_ORDER = ['heldout_street_g4', 'heldout_buf10_g4', 'heldout_street_g2', 'heldout_buf10_g2']   # r3
SPLIT_OF = {'train': 'train', 'val': 'model_selection', 'test': 'id_test', 'holdout': 'ood_test'}
PAIRS = {'train': [[k, j] for k in range(1, 21) for j in TRAJ_IDS], 'model_selection': [[1, 0]],
         'id_test': [[0, 0]], 'ood_test': [[0, 0]]}
_G = {}


def real(p, base=CODE):
    return os.path.realpath(p if os.path.isabs(p) else os.path.join(base, p))


def traced_s5x():
    """(heights file, tile) -> chunk file over every S5x plan."""
    out = {}
    for pd in sorted(glob.glob(str(SIM / 'v2plus_*'))):
        pj = Path(pd) / 'plan.json'
        if not pj.exists() or 'smoke' in pd:
            continue
        plan = json.loads(pj.read_text())
        if plan['setting'] == 'S5x':
            for c, v in plan['cities'].items():
                hp = real(v['files'][f'{c}_heights_v2.npz'])
                for i, t in enumerate(v['tiles']):
                    out[hp, t] = Path(pd) / 'chunks' / c / f'chunk_{i // plan["tiles_per_chunk"]:04d}.npz'
    return out


def arrays(r3):
    return ('height', 'rssi', 'mask', 'heldout') if r3 else ('height', 'rssi', 'mask')


def _open(split):
    if split not in _G['mm']:
        _G['mm'][split] = {s: np.load(_G['out'] / f'{split}_{s}.npy', mmap_mode='r+') for s in arrays(_G['r3'])}
    return _G['mm'][split]


def _heldout(src):
    if src not in _G['held']:
        z = np.load(_G['files'][src]['heldout'])
        _G['held'][src] = (dict(zip(map(str, z['tile_ids']), range(len(z['tile_ids'])))), {n: z[n] for n in _G['hnames']})
    return _G['held'][src]


def process_chunk(job):
    """job = (chunk file, [(split, i, row), ...]) -> [(split, i, stats)]"""
    cf, todo = job
    d = np.load(cf)
    tiles, txs, maps = d['tile'], d['tx'], d['maps']
    res = []
    for split, i, r in todo:
        t0 = time.time()
        c, t, ktest, src = r['city'], r['tile_id'], int(r['test_tx_k']), r['_src']
        g = _open(split)
        rows = {int(k): j for j, k in zip(np.nonzero(tiles == t)[0], txs[tiles == t])}
        for s, k in enumerate(TX_IDS):
            m = maps[rows[ktest if k == 0 else k]].astype(np.float64)
            g['rssi'][i, s] = (np.clip(np.round(m), POWER_LOW_DBM, POWER_HIGH_DBM) - POWER_LOW_DBM).astype(np.uint8)
        hz = _G['heights'].setdefault(src, None)
        if hz is None:
            z = np.load(_G['files'][src]['heights'])
            hz = _G['heights'][src] = (dict(zip(map(str, z['tile_ids']), range(len(z['tile_ids'])))), z['heights'])
        h = hz[1][hz[0][t]]
        g['height'][i] = h.astype(np.float32)
        zf = _G['zips'].get(src) or _G['zips'].setdefault(src, zipfile.ZipFile(_G['files'][src]['routes']))
        extra = {}
        if _G['r3']:
            bld = h > 0
            nonfloor = int((g['rssi'][i][:, bld] > 0).sum())
            rs = np.array(g['rssi'][i])
            rs[:, bld] = 0                                    # Y = 0 (-120 dBm) on building pixels
            g['rssi'][i] = rs
            names = set(zf.namelist()) if src not in _G['names'] else _G['names'][src]
            _G['names'][src] = names
            masks = np.stack([observation_mask(json.loads(zf.read(f'{t}/drive_{j}.json'))['trajs'], (SIZE, SIZE))
                              if f'{t}/drive_{j}.json' in names else np.zeros((SIZE, SIZE), bool) for j in range(_G['pool'])])
            hi, hm = _heldout(src)
            g['heldout'][i] = np.stack([hm[n][hi[t]] for n in _G['hnames']])
            held = np.unpackbits(np.asarray(g['heldout'][i]), axis=-1)[..., :SIZE].astype(bool)
            extra = dict(rssi_building_nonfloor=nonfloor, drive_on_building_px=[int((m & bld).sum()) for m in masks],
                         drive_nonempty=[bool(m.any()) for m in masks],
                         heldout_px={n: int(x.sum()) for n, x in zip(_G['hnames'], held)},
                         drive_ok=r.get('drive_ok'), heldout_ok=r.get('heldout_ok'), drive_len_m=r.get('drive_len_m'))
        else:
            masks = np.stack([observation_mask(json.loads(zf.read(f'{t}/trajectories_{j}.json'))['trajs'], (SIZE, SIZE))
                              for j in TRAJ_IDS])
        g['mask'][i] = np.packbits(masks, axis=-1)
        res.append((split, i, dict(scene=f'{c}/{t}', city=c, city_key=r.get('city_key', c), set=r.get('set'), tile=t,
                                   source_split=r['split'], test_tx_k=ktest, height_dtype=str(h.dtype), **extra,
                                   height_min_m=float(h.min()), height_max_m=float(h.max()),
                                   height_pixels_above_100=int((h > 100).sum()), height_pixels_negative=int((h < 0).sum()),
                                   occupancy_fraction=float((h > 0).mean()),
                                   n_observed_per_traj=[int(m.sum()) for m in masks],
                                   observed_floor_given_test=int(((np.logical_or.reduce(masks[:_G['given']]) if _G['r3'] else masks[0])
                                                                   & (g['rssi'][i, 20] == 0)).sum()),
                                   seconds=round(time.time() - t0, 3))))
    for split in list(_G['mm']):
        for a in _G['mm'][split].values():
            a.flush()
    return res


def _init(out, files, r3, pool, given, hnames):
    _G.update(out=Path(out), files=files, r3=r3, pool=pool, given=given, hnames=hnames, mm={}, heights={}, zips={}, held={},
              names={})


def build(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    idx_files = sorted(glob.glob(a.index))
    files, rows = {}, defaultdict(list)
    for f in idx_files:
        for r in map(json.loads, open(f)):
            if r['drop'] or (a.cities and r['city'] not in a.cities and r.get('city_key') not in a.cities):
                continue
            if 'files' in r:                                  # frozen index row
                src = r['city_key']
                r3 = 'drives' in r['files']
                h, t = (str(DATA_ROOT / r['files'][k]) for k in ('heights', 'drives' if r3 else 'trajectories'))
                if r3:
                    files.setdefault(src, dict(index=f, heights=h, routes=t, heldout=str(DATA_ROOT / r['files']['heldout'])))
            else:
                stem = Path(f).name[:-len('_index.jsonl')]   # <city> or <city>_core (v2 core delivery)
                src = f
                h, t = (str(Path(f).parent / f'{stem}_{x}') for x in ('heights_v2.npz', 'trajectories_v2_drive.zip'))
            files.setdefault(src, dict(index=f, heights=h, routes=t))
            r['_src'] = src                                   # city_key / index file: v2_main and v2_core share city names
            r['_where'] = (real(h), r['tile_id'])
            rows[SPLIT_OF[r['split']]].append(r)
    r3 = {'heldout' in v for v in files.values()}
    if len(r3) != 1:
        raise SystemExit('index mixes r3 drive rows and older route rows')
    r3 = r3.pop()
    pairs, hnames = PAIRS, None
    if r3:
        pairs = dict(PAIRS, train=[[k, d] for k in range(1, 21) for d in range(1, a.draws + 1)])
        with np.load(next(iter(files.values()))['heldout']) as z:
            hnames = [n for n in HELDOUT_ORDER if n in z.files]
        if hnames[:1] != ['heldout_street_g4']:
            raise SystemExit(f'heldout file has no heldout_street_g4: {hnames}')
    where = traced_s5x()
    names = a.splits or list(PAIRS)
    missing = sorted(r['tile_id'] for s in names for r in rows[s] if r['_where'] not in where)
    if missing and not a.allow_missing:
        raise SystemExit(f'{len(missing)} kept tiles have no S5x trace, e.g. {missing[:5]}')
    jobs = defaultdict(list)
    keys = {}
    for split in names:
        rs = sorted((r for r in rows[split] if r['_where'] in where), key=lambda r: (r['city'], r['tile_id']))
        rs = rs[:a.limit] if a.limit else rs
        keys[split] = [f"{r['city']}/{r['tile_id']}" for r in rs]
        n = len(rs)
        shapes = [('height', (n, SIZE, SIZE), np.float32), ('rssi', (n, len(TX_IDS), SIZE, SIZE), np.uint8),
                  ('mask', (n, a.pool if r3 else len(TRAJ_IDS), SIZE, SIZE // 8), np.uint8)]
        if r3:
            shapes.append(('heldout', (n, len(hnames), SIZE, SIZE // 8), np.uint8))
        for suffix, shape, dtype in shapes:
            np.lib.format.open_memmap(out / f'{split}_{suffix}.npy', mode='w+', dtype=dtype, shape=shape).flush()
        for i, r in enumerate(rs):
            jobs[where[r['_where']]].append((split, i, r))
    jobs = sorted(jobs.items(), key=lambda kv: str(kv[0]))
    n_all = sum(len(v) for _, v in jobs)
    print(f'building {n_all} tiles from {len(jobs)} chunks into {out} with {a.workers} workers '
          f'({len(missing)} kept tiles untraced, skipped)' if missing else
          f'building {n_all} tiles from {len(jobs)} chunks into {out} with {a.workers} workers', flush=True)
    per = {split: [None] * len(keys[split]) for split in names}
    t0, done = time.time(), 0
    with mp.get_context('fork').Pool(a.workers, initializer=_init, initargs=(out, files, r3, a.pool, a.given, hnames)) as pool:
        for res in pool.imap_unordered(process_chunk, jobs):
            for split, i, st in res:
                per[split][i] = st
            done += len(res)
            print(f'{done}/{n_all} tiles, {done / (time.time() - t0):.1f}/s', flush=True)
    for split in names:
        stats = per[split]
        meta = dict(schema='radio2map-v2bench-cache-2' if r3 else 'radio2map-v2bench-cache-1', split=split, index_glob=a.index,
                    index_files={f: sha256_file(f) for f in idx_files},
                    route_files={f: v['routes'] for f, v in files.items()},
                    height_files={f: v['heights'] for f, v in files.items()},
                    tx_ids=TX_IDS, traj_ids=list(range(a.draws + 1)) if r3 else TRAJ_IDS, index_pairs=pairs[split],
                    densities=[1.0], multi_index=None,
                    scene_keys=keys[split], scene_keys_sha256=sha256_json(keys[split]),
                    test_tx_k=[s['test_tx_k'] for s in stats],
                    encoding=dict(height='heights_v2 uint8 metres as float32 (0-255; use height_max_m=255)',
                                  rssi=f'uint8 = clip(round(dBm),{POWER_LOW_DBM},{POWER_HIGH_DBM})-({POWER_LOW_DBM}); '
                                       'tx id 0 = the tile test_tx_k (per scene in test_tx_k)',
                                  mask='np.packbits(bool mask [256,256], axis=-1); drive routes; rint/clip, [y,x]'
                                       + ('; one slot per drive, trajectory id = draw number (OR of the drawn drives)'
                                          if r3 else '')),
                    totals=dict(n_scenes=len(stats), cities=sorted({s['city'] for s in stats}),
                                city_keys=sorted({s['city_key'] for s in stats}),
                                height_pixels_above_100=sum(s['height_pixels_above_100'] for s in stats),
                                height_pixels_negative=sum(s['height_pixels_negative'] for s in stats),
                                untraced_kept_tiles_skipped=len([m for m in missing if m]) if a.allow_missing else 0),
                    per_scene=stats, build_seconds=round(time.time() - t0, 1))
        if r3:
            ne = [s['drive_nonempty'] for s in stats]
            meta.update(route_rule='r3-16draw4', pool_size=a.pool, draw_min=a.draw_min, draw_max=a.draw_max,
                        draw_seed=a.draw_seed, draws_per_tx=a.draws, given_drives=list(range(a.given)), drive_nonempty=ne,
                        heldout_names=hnames,
                        draw_rule='draw 0 = given_drives; draw d >= 1: rng = default_rng([draw_seed, crc32(scene_key), tx, d]); '
                                  'n = draw_min if draw_min == draw_max else rng.integers(draw_min, draw_max + 1); '
                                  'rng.choice(non-empty drives, min(n, n_nonempty), replace=False); mask = OR')
            meta['totals'].update(scenes_nonempty_lt_draw_min=sum(sum(v) < a.draw_min for v in ne),
                                  scenes_given_drive_empty=sum(not all(v[:a.given]) for v in ne),
                                  scenes_any_drive_empty=sum(not all(v) for v in ne),
                                  rssi_building_nonfloor=sum(s['rssi_building_nonfloor'] for s in stats),
                                  drive_ok_false=sum(s['drive_ok'] is False for s in stats),
                                  heldout_ok_false=sum(s['heldout_ok'] is False for s in stats))
        if not a.skip_hash:
            meta['array_sha256'] = {s: sha256_file(out / f'{split}_{s}.npy') for s in arrays(r3)}
        write_json(out / f'{split}_meta.json', meta)
        print(split, json.dumps(meta['totals']), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--index', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--splits', nargs='*', choices=list(PAIRS))
    ap.add_argument('--cities', nargs='*')
    ap.add_argument('--limit', type=int, default=0, help='development: first N tiles of each split')
    ap.add_argument('--workers', type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument('--allow-missing', action='store_true')
    ap.add_argument('--pool', type=int, default=16, help='r3: drives per tile in files.drives (16; the 8-drive pilot: 8)')
    ap.add_argument('--given', type=int, default=4, help='r3: draw 0 = drives 0..given-1 (4)')
    ap.add_argument('--draw-min', type=int, default=4, help='r3: drives per training draw, lower end (4)')
    ap.add_argument('--draw-max', type=int, default=4, help='r3: drives per training draw, upper end')
    ap.add_argument('--draws', type=int, default=64, help='r3: draw numbers 1..draws per training TX')
    ap.add_argument('--draw-seed', type=int, default=20261012)
    ap.add_argument('--skip-hash', action='store_true')
    build(ap.parse_args())
