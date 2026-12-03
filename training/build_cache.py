"""Build a compact, lossless-under-protocol cache of the prospective splits.

Per split the cache holds
  <split>_height.npy  float32 [N,256,256]   raw heightMap.npy values (unclipped)
  <split>_rssi.npy    uint8   [N,T,256,256] clip(RSSI,-120,-70)+120 for the T index TX ids
  <split>_mask.npy    uint8   [N,J,256,32]  np.packbits(observation mask, axis=-1) per trajectory
                      (with --densities d1 d2 ...: [N,J,D,256,32]; density d keeps the first round(d*n)
                      sub-trajectories of the file -> nested observation supports)
  <split>_meta.json   scene keys, TX/trajectory ids, per-scene audit stats, array hashes

The mask is built from trajectory coordinates with the same round/clip/[y,x]
convention as scripts/metrics.observation_mask; RSSI values are never
used to infer support. RSSI is stored after the protocol clip, which is lossless
for the model inputs because the dataset stores integer dBm.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DATASET_ROOT, INDEX_FILE, POWER_HIGH_DBM, POWER_LOW_DBM, SPLIT_FILE, SPLIT_NAMES,
                    load_index_pairs, load_splits, sha256_file, sha256_json, write_json)

SIZE = 256
_G = {}


def observation_mask(trajectories, shape):
    """Vectorised copy of scripts/metrics.observation_mask (np.rint, clip, [y,x])."""
    mask = np.zeros(shape, dtype=bool)
    for trajectory in trajectories:
        if not trajectory:
            continue
        xy = np.array([[p['x'], p['y']] for p in trajectory], dtype=np.float64)
        x = np.clip(np.rint(xy[:, 0]), 0, shape[1] - 1).astype(np.int64)
        y = np.clip(np.rint(xy[:, 1]), 0, shape[0] - 1).astype(np.int64)
        mask[y, x] = True
    return mask


def _open(split):
    if _G.get('split') != split:
        out = _G['out']
        _G.update(split=split,
                  height=np.load(out / f'{split}_height.npy', mmap_mode='r+'),
                  rssi=np.load(out / f'{split}_rssi.npy', mmap_mode='r+'),
                  mask=np.load(out / f'{split}_mask.npy', mmap_mode='r+'))
    return _G


def _init(out, root, tx_ids, traj_ids, pairs, densities):
    _G.update(out=Path(out), root=Path(root), tx_ids=tx_ids, traj_ids=traj_ids, pairs=pairs, densities=densities)


def density_subset(trajs, fraction):
    """First round(fraction * n) sub-trajectories (at least one); fraction 1.0 -> all."""
    if fraction >= 1.0 or not trajs:
        return trajs
    return trajs[:max(1, int(round(fraction * len(trajs))))]


def process_scene(job):
    split, i, key = job
    g = _open(split)
    path = g['root'] / key
    t0 = time.time()
    height = np.load(path / 'heightMap.npy', allow_pickle=False)
    if height.shape != (SIZE, SIZE):
        raise ValueError(f'{key}: height shape {height.shape}')
    stats = dict(scene=key, height_dtype=str(height.dtype), height_min_m=float(height.min()),
                 height_max_m=float(height.max()), height_pixels_above_100=int((height > 100).sum()),
                 height_pixels_negative=int((height < 0).sum()), occupancy_fraction=float((height > 0).mean()))
    g['height'][i] = height.astype(np.float32)
    dense_min, non_integer = {}, 0
    rssi_block = np.empty((len(g['tx_ids']), SIZE, SIZE), dtype=np.uint8)
    for j, tx in enumerate(g['tx_ids']):
        r = np.load(path / 'data' / f'{tx:05d}_radioMap.npy', allow_pickle=False)
        if r.shape != (SIZE, SIZE):
            raise ValueError(f'{key}: radio {tx} shape {r.shape}')
        if not np.issubdtype(r.dtype, np.integer):
            non_integer += int((r != np.round(r)).sum())
        dense_min[tx] = float(r.min())
        rssi_block[j] = (np.clip(np.round(r), POWER_LOW_DBM, POWER_HIGH_DBM) - POWER_LOW_DBM).astype(np.uint8)
    g['rssi'][i] = rssi_block
    dens = g['densities']
    masks_d = np.empty((len(g['traj_ids']), len(dens), SIZE, SIZE), dtype=bool)
    for j, traj in enumerate(g['traj_ids']):
        trajs = json.loads((path / f'trajectories_{traj}.json').read_text())['trajs']
        for di, f in enumerate(dens):
            masks_d[j, di] = observation_mask(density_subset(trajs, f), (SIZE, SIZE))
    masks = masks_d[:, -1]                                    # full density (last entry must be 1.0)
    g['mask'][i] = np.packbits(masks, axis=-1) if len(dens) == 1 else np.packbits(masks_d, axis=-1)
    tx_pos = {tx: j for j, tx in enumerate(g['tx_ids'])}
    tr_pos = {tr: j for j, tr in enumerate(g['traj_ids'])}
    floor = [int((masks[tr_pos[tr]] & (rssi_block[tx_pos[tx]] == 0)).sum()) for tx, tr in g['pairs']]
    stats.update(n_observed_per_traj=[int(m.sum()) for m in masks],
                 n_observed_per_traj_per_density=[[int(m.sum()) for m in md] for md in masks_d],
                 observed_floor_per_pair=floor,
                 dense_min_dbm_nonstandard=int(sum(v != POWER_LOW_DBM for v in dense_min.values())),
                 rssi_non_integer_pixels=non_integer, seconds=round(time.time() - t0, 3))
    return split, i, stats


def build(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = load_splits(args.split_file)
    pairs = load_index_pairs(args.index_file)
    densities = [float(d) for d in args.densities]
    if densities[-1] != 1.0 or densities != sorted(densities):
        raise ValueError('--densities must be ascending and end with 1.0')
    multi_index = None
    if args.multi_index_file:
        multi_index = [dict(tx=[int(t) for t in e['tx_indices']], traj=int(e['traj_indices'][0]))
                       for e in json.loads(Path(args.multi_index_file).read_text())]
        if any(len(e['traj']) if isinstance(e['traj'], list) else 0 for e in multi_index):
            raise ValueError('multi index must have one trajectory per entry')
    if args.tx_ids == 'all':
        tx_ids = list(range(1, 101))
    else:
        tx_ids = sorted({tx for tx, _ in pairs} | set(args.extra_tx) | {t for e in (multi_index or []) for t in e['tx']})
    traj_ids = sorted({tr for _, tr in pairs} | set(args.extra_traj) | {e['traj'] for e in (multi_index or [])})
    names = args.splits or list(SPLIT_NAMES)
    jobs = []
    for split in names:
        keys = splits[split][:args.limit] if args.limit else splits[split]
        n = len(keys)
        for suffix, shape, dtype in [('height', (n, SIZE, SIZE), np.float32),
                                     ('rssi', (n, len(tx_ids), SIZE, SIZE), np.uint8),
                                     ('mask', (n, len(traj_ids), SIZE, SIZE // 8) if len(densities) == 1
                                      else (n, len(traj_ids), len(densities), SIZE, SIZE // 8), np.uint8)]:
            np.lib.format.open_memmap(out / f'{split}_{suffix}.npy', mode='w+', dtype=dtype, shape=shape).flush()
        jobs += [(split, i, k) for i, k in enumerate(keys)]
    print(f'building {len(jobs)} scenes into {out} with {args.workers} workers; '
          f'{len(tx_ids)} TX ids, {len(traj_ids)} trajectories', flush=True)
    per = {split: [None] * len(splits[split][:args.limit] if args.limit else splits[split]) for split in names}
    t0 = time.time()
    ctx = mp.get_context('fork')
    with ctx.Pool(args.workers, initializer=_init, initargs=(out, args.dataset_root, tx_ids, traj_ids, pairs, densities)) as pool:
        for done, (split, i, stats) in enumerate(pool.imap_unordered(process_scene, jobs, chunksize=4), 1):
            per[split][i] = stats
            if done % 500 == 0 or done == len(jobs):
                rate = done / (time.time() - t0)
                print(f'{done}/{len(jobs)} scenes, {rate:.1f} scenes/s, eta {(len(jobs) - done) / rate / 60:.1f} min',
                      flush=True)
    for split in names:
        stats = per[split]
        v2 = len(densities) > 1 or args.tx_ids == 'all' or multi_index is not None
        meta = dict(schema='radio2map-cache-v2' if v2 else 'radio2map-cache-v1',
                    densities=densities, multi_index=multi_index,
                    multi_index_file=args.multi_index_file,
                    multi_index_file_sha256=sha256_file(args.multi_index_file) if args.multi_index_file else None,
                    split=split, dataset_root=str(args.dataset_root),
                    split_file=str(args.split_file), split_file_sha256=sha256_file(args.split_file),
                    index_file=str(args.index_file), index_file_sha256=sha256_file(args.index_file),
                    index_pairs=pairs, tx_ids=tx_ids, traj_ids=traj_ids,
                    scene_keys=[s['scene'] for s in stats], scene_keys_sha256=sha256_json([s['scene'] for s in stats]),
                    encoding=dict(height='raw heightMap.npy as float32 (clip/scale at load time)',
                                  rssi=f'uint8 = clip(round(dBm),{POWER_LOW_DBM},{POWER_HIGH_DBM})-({POWER_LOW_DBM})',
                                  mask='np.packbits(bool mask [256,256], axis=-1); rint/clip coordinates, [y,x]'),
                    totals=dict(n_scenes=len(stats),
                                height_pixels_above_100=sum(s['height_pixels_above_100'] for s in stats),
                                height_pixels_negative=sum(s['height_pixels_negative'] for s in stats),
                                scenes_with_negative_height=sum(s['height_pixels_negative'] > 0 for s in stats),
                                height_dtypes=sorted({s['height_dtype'] for s in stats}),
                                rssi_non_integer_pixels=sum(s['rssi_non_integer_pixels'] for s in stats),
                                maps_with_nonstandard_dense_min=sum(s['dense_min_dbm_nonstandard'] for s in stats),
                                observed_pixels_index_pairs=int(sum(sum(s['n_observed_per_traj'][traj_ids.index(tr)]
                                                                       for _, tr in pairs) for s in stats)),
                                observed_floor_index_pairs=int(sum(sum(s['observed_floor_per_pair']) for s in stats))),
                    per_scene=stats, build_seconds=round(time.time() - t0, 1))
        if not args.skip_hash:
            meta['array_sha256'] = {suffix: sha256_file(out / f'{split}_{suffix}.npy') for suffix in ('height', 'rssi', 'mask')}
        write_json(out / f'{split}_meta.json', meta)
        print(split, json.dumps(meta['totals']), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True, help='cache directory (node-local /tmp recommended)')
    ap.add_argument('--dataset-root', default=str(DATASET_ROOT))
    ap.add_argument('--split-file', default=str(SPLIT_FILE))
    ap.add_argument('--index-file', default=str(INDEX_FILE))
    ap.add_argument('--splits', nargs='*', choices=SPLIT_NAMES, help='default: all five prospective splits')
    ap.add_argument('--extra-tx', nargs='*', type=int, default=[1], help='TX ids stored besides the index TX set')
    ap.add_argument('--extra-traj', nargs='*', type=int, default=[0])
    ap.add_argument('--tx-ids', default='index', help="'index' (TX ids used by the index files) or 'all' (1..100)")
    ap.add_argument('--densities', nargs='*', default=['1.0'], help='nested sub-trajectory fractions, ascending, last 1.0')
    ap.add_argument('--multi-index-file', help='e.g. a multi-TX index of dataset_v1: multi-TX entries stored in meta')
    ap.add_argument('--workers', type=int, default=min(64, os.cpu_count() or 1))
    ap.add_argument('--limit', type=int, default=0, help='debug: only the first N scenes of each split')
    ap.add_argument('--skip-hash', action='store_true')
    build(ap.parse_args())
