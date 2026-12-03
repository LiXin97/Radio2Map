"""Task F (forward) data from the frozen v2 index: the training cache (build_fwd_cache.py format) and the taskf_eval
packs (the files of taskf_eval.py pack), so forward_v1resim.py and taskf_eval.py score --pack run unchanged on v2.

Index: --index = the merged freeze index data/v2_freeze/FREEZE_INDEX.jsonl (each row names its heights npz
and drive-route zip in 'files', relative to the data root R2M_DATA_ROOT), or glob(s) of per-city <stem>_index.jsonl with
<stem>_heights_v2.npz and <stem>_trajectories_v2_drive.zip next to them (never the corridor zips). Rows with a
non-empty drop list are skipped. Splits train / val / test / holdout -> train / model_selection / id_test / ood_test
(as build_cache_v2). Scene key '<city>/<tile_id>'. Maps: the S5x chunk of each tile over every S5x plan under sim_v2
made from the same heights file (traced_s5x), int8 dBm already clipped to [-120, -70] (checked).
TX rule (as the inverse cache build_cache_v2.py): train on TX k = 1..20 of the 100 traced (--tx-max; v1
forward trained on all 100, the forward v2 count is confirmed); model_selection
entry = (tile, TX 1); id_test / ood_test entry = (tile, test_tx_k of the index).

  cache  <split>_height.npy uint8 [N,256,256] (metres 0-255), <split>_fwd_rssi.npy int8 [N,T,256,256] (TX 1..tx_max),
         <split>_fwd_meta.json (scene_keys, tx_ids, tx_rc, tx_z, macro, roof, tx_valid, index sha256). A TX missing
         from the chunk keeps -120 and tx_valid = false (counted). Fork pool over chunks, workers write disjoint memmap
         rows; the meta is written last (a cache without meta is incomplete).
  pack   <split>_inputs.npz (scene_key, tx, heights uint8, tx_rc, tx_z, macro, roof, stratum, city_role, complete,
         n_split) and <split>_ref.npz (P int8; route_main / route_given packbits, the masks of the taskf_eval route
         columns). Route rule by index revision: r2 = route_main routes 1-9 minus route 0, route_given = route 0 (the
         fc_eval.route_sets rule with build_cache.observation_mask); r3 (rows whose 'files' name a *drives*.zip and a
         *heldout*.npz; TASKF amendment 5) = route_given drives 0-3 (observation_mask, OR),
         route_main heldout_street_g4 of the held-out npz. Written to --stage (node /tmp), then published
         to --out with tmp + rename, retried on EDQUOT; --out/PACKS_v2.json records the index and pack sha256.

usage (R2M_DATA_VERSION=v2 is required; the cache wants many CPU cores, the packs need few):
  fwd_v2_data.py cache --index GLOB --out /tmp/r2m_fwd/v2 [--split train] [--workers 16] [--tx-max 20] [--limit n]
  fwd_v2_data.py pack  --index GLOB --out ../fwd_data/v2 --split model_selection|id_test|ood_test [--limit n]
"""
import argparse
import errno
import glob
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'physics'))
import taskf_eval as TE                                   # noqa: E402
from build_cache import observation_mask                  # noqa: E402
from common import sha256_file, sha256_json, write_json   # noqa: E402

N, FLOOR, CEIL = 256, -120, -70
SIM = HERE.parents[1] / 'sim_v2'
SPLIT_OF = {'train': 'train', 'val': 'model_selection', 'test': 'id_test', 'holdout': 'ood_test'}
DATA_ROOT = Path(os.environ.get('R2M_DATA_ROOT', str(HERE.parents[2])))                                   # paths in the freeze index 'files' are relative to it
SEL_TX = 1
SCHEMA = 'radio2map-taskf-fwd-cache-v2'
TX_RULE = 'train TX k = 1..tx_max of 100 (default 20); model_selection (tile, TX 1); id_test / ood_test (tile, test_tx_k)'
_G = {}


def read_index(patterns, cities=None):
    files = sorted({f for p in patterns for f in glob.glob(p, recursive=True)})
    if not files:
        raise SystemExit(f'no index file matches {patterns}')
    rows = []
    for f in files:
        d, stem = Path(f).parent, Path(f).name[:-len('_index.jsonl')]
        for r in map(json.loads, open(f)):
            if r['drop'] or (cities and r['city'] not in cities):
                continue
            fl = r.get('files', {})
            if fl:                  # merged freeze index (data/v2_freeze/FREEZE_INDEX.jsonl): per-row source files
                h, t = str(DATA_ROOT / fl['heights']), fl.get('trajectories') and str(DATA_ROOT / fl['trajectories'])
                r.update(_drives=next((str(DATA_ROOT / v) for v in fl.values() if 'drives' in Path(v).name
                                       and v.endswith('.zip')), None),
                         _heldout=next((str(DATA_ROOT / v) for v in fl.values() if 'heldout' in Path(v).name
                                        and v.endswith('.npz')), None))
            else:                   # per-city <stem>_index.jsonl with its files next to it
                h, t = str(d / f'{stem}_heights_v2.npz'), str(d / f'{stem}_trajectories_v2_drive.zip')
            r.update(_heights=h, _routes=t, _split=SPLIT_OF[r['split']], _key=f"{r['city']}/{r['tile_id']}")
            rows.append(r)
    keys = [r['_key'] for r in rows]
    if len(set(keys)) != len(keys):
        raise SystemExit('duplicate scene keys across the index files')
    return files, rows


def traced_s5x():
    """(real path of the heights file, tile) -> chunk file over every S5x plan under sim_v2. The rule of
    build_cache_v2.traced_s5x (copied, not imported: that module changes with the inverse cache): a trace counts
    for an index row only if its plan was made from the same heights file."""
    out = {}
    for pd in sorted(glob.glob(str(SIM / 'v2plus_*'))):
        pj = Path(pd) / 'plan.json'
        if not pj.exists() or 'smoke' in pd:
            continue
        plan = json.loads(pj.read_text())
        if plan['setting'] == 'S5x':
            for c, v in plan['cities'].items():
                hp = v['files'][f'{c}_heights_v2.npz']
                hp = os.path.realpath(hp if os.path.isabs(hp) else os.path.join(HERE.parent, hp))
                for i, t in enumerate(v['tiles']):
                    out[hp, t] = Path(pd) / 'chunks' / c / f'chunk_{i // plan["tiles_per_chunk"]:04d}.npz'
    return out


def select(rows, split, allow_missing, limit):
    """-> (rows of the split with a trace, sorted by scene key; untraced keys; size of the split in the index)."""
    where = traced_s5x()
    rs = sorted((r for r in rows if r['_split'] == split), key=lambda r: r['_key'])
    for r in rs:
        r['_chunk'] = where.get((os.path.realpath(r['_heights']), r['tile_id']))
    missing = [r['_key'] for r in rs if r['_chunk'] is None]
    if missing and not allow_missing:
        raise SystemExit(f'{len(missing)} of {len(rs)} kept {split} tiles have no S5x trace, e.g. {missing[:5]}')
    n_split = len(rs)
    rs = [dict(r, _chunk=str(r['_chunk'])) for r in rs if r['_chunk'] is not None][:limit or None]
    return rs, missing, n_split


def heights_of(path, tile):
    if _G.get('hpath') != path:
        z = np.load(path)
        _G.update(hpath=path, hpos={str(t): i for i, t in enumerate(z['tile_ids'])},
                  harr=TE.npz_member(path, 'heights'))
    h = np.asarray(_G['harr'][_G['hpos'][tile]])
    if h.dtype != np.uint8 or h.shape != (N, N):
        raise ValueError(f'{path} {tile}: heights {h.dtype} {h.shape}, expected uint8 metres [{N},{N}]')
    return h


def checked_maps(maps, rows, what):
    m = np.asarray(maps[rows])
    if m.dtype != np.int8 or (m.size and (m.min() < FLOOR or m.max() > CEIL)):
        raise ValueError(f'{what}: maps {m.dtype} [{m.min()}, {m.max()}], expected int8 dBm in [{FLOOR}, {CEIL}]')
    return m


def index_info(files):
    return {f: sha256_file(f) for f in files}


# ----------------------------------------------------------------------------- cache
def _cache_chunk(job):
    cf, todo = job
    z = np.load(cf)
    tiles, tx = z['tile'].astype(str), z['tx'].astype(np.int64)
    small = {f: z[f] for f in ('tx_rc', 'tx_z', 'macro', 'roof')}
    maps = TE.npz_member(cf, 'maps')
    rssi = np.load(_G['out'] / f"{_G['split']}_fwd_rssi.npy", mmap_mode='r+')
    height = np.load(_G['out'] / f"{_G['split']}_height.npy", mmap_mode='r+')
    res = []
    for i, tile, hfile in todo:
        rows = np.nonzero((tiles == tile) & np.isin(tx, _G['tx_ids']))[0]
        rows = rows[np.argsort(tx[rows], kind='stable')]
        js = [t - 1 for t in tx[rows].tolist()]                # tx_ids = 1..tx_max
        if len(set(js)) != len(js):
            raise ValueError(f'{tile}: duplicate TX rows in {cf}')
        block = np.full((len(_G['tx_ids']), N, N), FLOOR, np.int8)
        block[js] = checked_maps(maps, rows, f'{cf} {tile}')
        rssi[i] = block
        height[i] = heights_of(hfile, tile)
        res.append((i, js, {f: small[f][rows].tolist() for f in small}))
    rssi.flush()
    height.flush()
    return res


def cmd_cache(a):
    files, rows = read_index(a.index, a.cities)
    rs, missing, n_split = select(rows, a.split, a.allow_missing, a.limit)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta_p = out / f'{a.split}_fwd_meta.json'
    if meta_p.exists() and not a.force:
        raise SystemExit(f'{meta_p} exists (complete cache); use --force to rebuild')
    meta_p.unlink(missing_ok=True)
    tx_ids = list(range(1, a.tx_max + 1))
    n, T = len(rs), len(tx_ids)
    print(f'{a.split}: {n} tiles x {T} TX = {n * T * N * N / 2 ** 30:.1f} GiB int8 -> {out} '
          f'({len(missing)} untraced skipped)', flush=True)
    for name, shape, dt in ((f'{a.split}_height.npy', (n, N, N), np.uint8),
                            (f'{a.split}_fwd_rssi.npy', (n, T, N, N), np.int8)):
        np.lib.format.open_memmap(out / name, mode='w+', dtype=dt, shape=shape).flush()
    jobs = defaultdict(list)
    for i, r in enumerate(rs):
        jobs[r['_chunk']].append((i, r['tile_id'], r['_heights']))
    jobs = sorted(jobs.items())
    side = dict(tx_rc=[[None] * T for _ in range(n)], tx_z=[[None] * T for _ in range(n)],
                macro=[[False] * T for _ in range(n)], roof=[[False] * T for _ in range(n)],
                valid=[[False] * T for _ in range(n)])
    _G.update(out=out, split=a.split, tx_ids=tx_ids)
    t0, done = time.time(), 0
    with mp.get_context('fork').Pool(a.workers) as pool:
        for ci, res in enumerate(pool.imap_unordered(_cache_chunk, jobs)):
            for i, js, sm in res:
                for p, j in enumerate(js):
                    side['tx_rc'][i][j] = [round(float(v), 3) for v in sm['tx_rc'][p]]
                    side['tx_z'][i][j] = float(sm['tx_z'][p])
                    side['macro'][i][j], side['roof'][i][j] = bool(sm['macro'][p]), bool(sm['roof'][p])
                    side['valid'][i][j] = True
            done += len(res)
            if (ci + 1) % 20 == 0 or ci + 1 == len(jobs):
                print(f'{ci + 1}/{len(jobs)} chunks, {done}/{n} tiles, {done / (time.time() - t0):.1f} tiles/s', flush=True)
    n_valid = sum(map(sum, side['valid']))
    keys = [r['_key'] for r in rs]
    meta = dict(schema=SCHEMA, split=a.split, source='v2 frozen index + sim_v2 S5x chunks', index_glob=a.index,
                index_files=index_info(files), scene_keys=keys, scene_keys_sha256=sha256_json(keys), tx_ids=tx_ids,
                tx_rule=TX_RULE, n_scenes=n, n_tx=T, chunk_of=[r['_chunk'] for r in rs], tx_rc=side['tx_rc'],
                tx_z=side['tx_z'], macro=side['macro'], roof=side['roof'], tx_valid=side['valid'],
                n_valid_pairs=n_valid, n_missing_pairs=n * T - n_valid, untraced_tiles=len(missing), n_split=n_split,
                limit=a.limit, complete_split=not missing and not a.limit,
                data_version=os.environ.get('R2M_DATA_VERSION'),
                encoding=dict(height='uint8 metres from <stem>_heights_v2.npz (0-255; use height_max_m 255)',
                              rssi='int8 dBm as in the S5x chunks (clip [-120,-70], 1 dB); absent TX = -120',
                              tx_rc='(row, col) as in the chunks', tx_z='antenna height (m)'),
                build_seconds=round(time.time() - t0, 1), written=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    write_json(meta_p, meta)
    print(json.dumps(dict(split=a.split, n_scenes=n, n_valid_pairs=n_valid, n_missing_pairs=n * T - n_valid,
                          untraced=len(missing), out=str(out), sec=meta['build_seconds'])))


# ----------------------------------------------------------------------------- pack
def publish(src, dst, tries=60):
    """Copy to dst as tmp + rename; on EDQUOT wait 60 s and retry (the file stays in the stage dir)."""
    dst = Path(dst)
    tmp = dst.with_name(dst.name + '.tmp')
    for t in range(tries):
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, tmp)
            os.replace(tmp, dst)
            return
        except OSError as e:
            if e.errno != errno.EDQUOT or t == tries - 1:
                raise
            print(f'EDQUOT writing {dst}; retry {t + 1}/{tries} in 60 s (copy kept in {src})', flush=True)
            time.sleep(60)


R3_GIVEN, R3_MAIN = (0, 1, 2, 3), 'heldout_street_g4'
ROUTE_RULE = dict(r2='route_main = routes 1-9 minus route 0, route_given = route 0 (fc_eval.route_sets)',
                  r3=' / TASKF amendment 5: route_given = drives 0-3 (observation_mask, OR), '
                     'route_main = heldout_street_g4')


def heldout_of(path, tile):
    hs = _G.setdefault('heldout', {})
    if path not in hs:
        z = np.load(path)
        hs[path] = z[R3_MAIN], {t: i for i, t in enumerate(z['tile_ids'])}
    masks, row = hs[path]
    m = np.unpackbits(masks[row[tile]], axis=-1)[:, :N].astype(bool)
    assert m.shape == (N, N), m.shape
    return m


def route_masks(zips, r):
    if r.get('_drives'):
        zf = zips.get(r['_drives']) or zips.setdefault(r['_drives'], zipfile.ZipFile(r['_drives']))
        given = np.logical_or.reduce([observation_mask(json.loads(zf.read(f"{r['tile_id']}/drive_{j}.json"))['trajs'],
                                                       (N, N)).astype(bool) for j in R3_GIVEN])
        return heldout_of(r['_heldout'], r['tile_id']), given
    zf = zips.get(r['_routes']) or zips.setdefault(r['_routes'], zipfile.ZipFile(r['_routes']))
    m = [observation_mask(json.loads(zf.read(f"{r['tile_id']}/trajectories_{j}.json"))['trajs'], (N, N))
         for j in range(10)]
    return np.logical_or.reduce(m[1:]) & ~m[0], m[0]


def cmd_pack(a):
    files, rows = read_index(a.index, a.cities)
    out, stage = Path(a.out), Path(a.stage)
    final = TE.pack_paths(a.split, out)
    if any(p.exists() for p in final) and not a.force:
        raise SystemExit(f'{final[0]} or {final[1]} exists; use --force to rebuild')
    rs, missing, n_split = select(rows, a.split, a.allow_missing, a.limit)
    want = {r['_key']: SEL_TX if a.split == 'model_selection' else int(r['test_tx_k']) for r in rs}
    by_chunk = defaultdict(list)
    for r in rs:
        by_chunk[r['_chunk']].append(r)
    got, t0 = {}, time.time()
    for cf in sorted(by_chunk):
        z = np.load(cf)
        tiles, tx = z['tile'].astype(str), z['tx'].astype(np.int64)
        maps = TE.npz_member(cf, 'maps')
        for r in by_chunk[cf]:
            i = np.nonzero((tiles == r['tile_id']) & (tx == want[r['_key']]))[0]
            if len(i) != 1:
                raise KeyError(f"{r['_key']} tx {want[r['_key']]}: {len(i)} rows in {cf}")
            i = int(i[0])
            got[r['_key']] = dict(P=checked_maps(maps, [i], f"{cf} {r['_key']}")[0], tx_rc=z['tx_rc'][i],
                                  tx_z=z['tx_z'][i], macro=z['macro'][i], roof=z['roof'][i])
    ks = [r['_key'] for r in rs]
    rev = {'r3' if r.get('_drives') else 'r2' for r in rs}
    if len(rev) != 1 or (rev == {'r3'} and not all(r.get('_heldout') for r in rs)):
        raise SystemExit(f'mixed or incomplete route sources in the index: {rev}')
    rev = rev.pop()
    zips, rm, rg = {}, [], []
    for r in rs:
        m, gv = route_masks(zips, r)
        rm.append(m)
        rg.append(gv)
    complete = not missing and not a.limit
    common = dict(scene_key=np.array(ks), tx=np.array([want[k] for k in ks], np.int16))
    stage.mkdir(parents=True, exist_ok=True)
    pi, pr = TE.pack_paths(a.split, stage)
    np.savez(pi, **common, heights=np.stack([heights_of(r['_heights'], r['tile_id']) for r in rs]),
             tx_rc=np.stack([got[k]['tx_rc'] for k in ks]).astype(np.float32),
             tx_z=np.array([got[k]['tx_z'] for k in ks], np.float32),
             macro=np.array([got[k]['macro'] for k in ks], bool), roof=np.array([got[k]['roof'] for k in ks], bool),
             stratum=np.array([str(r.get('stratum')) for r in rs]),
             city_role=np.array([r.get('role') or ('heldout' if a.split == 'ood_test' else 'train') for r in rs]),
             complete=np.array(complete), n_split=np.array(n_split))
    np.savez(pr, **common, P=np.stack([got[k]['P'] for k in ks]).astype(np.int8),
             route_main=np.packbits(np.stack(rm), axis=-1), route_given=np.packbits(np.stack(rg), axis=-1),
             complete=np.array(complete), n_split=np.array(n_split))
    rec = dict(n=len(ks), n_split=n_split, untraced=len(missing), limit=a.limit, complete=complete,
               tx='TX 1' if a.split == 'model_selection' else 'test_tx_k', routes=rev, route_rule=ROUTE_RULE[rev],
               index_glob=a.index,
               index_files=index_info(files), inputs_sha256=sha256_file(pi), ref_sha256=sha256_file(pr),
               scene_keys_sha256=sha256_json(ks), data_version=os.environ.get('R2M_DATA_VERSION'),
               sec=round(time.time() - t0, 1), written=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    for p, f in zip((pi, pr), final):
        publish(p, f)
    log = out / 'PACKS_v2.json'
    d = json.loads(log.read_text()) if log.exists() else dict(tx_rule=TX_RULE, splits={})
    d['splits'][a.split] = rec
    (stage / 'PACKS_v2.json').write_text(json.dumps(d, indent=1) + '\n')
    publish(stage / 'PACKS_v2.json', log)
    print(json.dumps(dict(split=a.split, **{k: rec[k] for k in ('n', 'n_split', 'untraced', 'complete', 'sec')},
                          inputs=str(final[0]), ref=str(final[1]))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['cache', 'pack'])
    ap.add_argument('--index', required=True, nargs='+', help='glob(s) of the frozen <stem>_index.jsonl files (quote them)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--split', default='train')
    ap.add_argument('--cities', nargs='*')
    ap.add_argument('--limit', type=int, default=0, help='development / smoke: first n tiles of the split')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--tx-max', type=int, default=20, help='cache: train TX ids 1..tx_max (TX rule: 20)')
    ap.add_argument('--stage', default='/tmp/r2m_fwd/v2_packs', help='pack: local dir written before the shared copy')
    ap.add_argument('--allow-missing', action='store_true', help='skip kept tiles without an S5x trace (counted)')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    if os.environ.get('R2M_DATA_VERSION') != 'v2':
        raise SystemExit('set R2M_DATA_VERSION=v2 (v2 data; training/common.py)')
    if a.cmd == 'pack' and a.split not in ('model_selection', 'id_test', 'ood_test'):
        raise SystemExit('pack: --split model_selection | id_test | ood_test')
    dict(cache=cmd_cache, pack=cmd_pack)[a.cmd](a)


if __name__ == '__main__':
    main()
