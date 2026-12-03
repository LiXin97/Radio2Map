"""v1 re-simulation with the v2 propagation setting S5x.

Every v1 block (dataset_v1/<city>/<block>, all blocks) x every TX in its data/ (100): the stored v1
heights, the welded voxel scene of gate 2 (physics/gate2_sim.py, unchanged) and setting S5x
(specular only, max depth 5, no diffuse, no diffraction, no transmission; 5e7 rays per TX; Monte Carlo seed 42).
TX horizontal position = centroid of the positionMap marker (as gate 2). TX height (v2 rule):
  type   macro (3GPP TR 38.901 UMa, 25 m) or micro (UMi street canyon, 10 m), 50 % each, fixed per-(block, TX) seed
         (numpy default_rng([crc32('<city>/<block>'), tx]).random() < 0.5 -> macro)
  height street: the type's reference height; roof (any building pixel under the marker):
         max(max height under the marker + 3 m pole, the type's reference height)
  EIRP 0 dBm, receiver plane 1.5 m (gate 2).
Output: dBm clipped to [-120, -70] and rounded to 1 dB (the precision of the v1 maps), int8, in chunks of 20 blocks:
  <out>/chunks/chunk_<c>.npz  block [m] str, tx [m] int16, tx_rc [m,2] f32, tx_z [m] f32, roof [m] bool, macro [m] bool, maps [m,256,256] i8
  <out>/logs/w<i>.jsonl       one line per block (scene load, render seconds, skipped TX)
A chunk is written with tmp + os.replace and skipped if present, so a restarted worker resumes. With --dynamic, workers
claim chunks first-come (O_EXCL file <out>/claims/chunk_<c>), so workers can be added at any time; after a crash,
delete the claims that have no chunk file and relaunch.

usage (GPU: LD_LIBRARY_PATH=<OptiX lib dir> MI_VARIANT=cuda_ad_mono_polarized
CUDA_VISIBLE_DEVICES=g; CPU: DRJIT_LIBLLVM_PATH=... MI_VARIANT=llvm_ad_mono_polarized):
  python3.12 -s physics/v1_resim.py run --worker i --nworkers n --out DIR [--threads 8] [--max-chunks k] [--blocks-per-chunk 20]
  python3.12 -s physics/v1_resim.py check --out DIR          # coverage + summary (any machine)
  quick check before the full run: run ... --blocks-json reports/gate2/sample.json --blocks-per-chunk 1, then
  python3.12 -s physics/v1_resim.py floorcheck --out DIR      # floor fraction (non-building pixels) by TX type
"""
import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / 'gate2_tools'))
import gate2_sim as g  # noqa: E402
import explore as X    # noqa: E402  (adds S5x to g.SETTINGS; XSim honours REFRACTION['S5x'] = False)

SETTING = 'S5x'
SPT = X.SPT[SETTING]
RT_SEED = 42
MACRO_M, MICRO_M, ROOF_POLE_M, P_MACRO = 25.0, 10.0, 3.0, 0.5
BPC = 20


class Sim(X.XSim):
    """XSim that also handles a height map with no building (gate-2 write_scene would emit an empty mesh, which
    Mitsuba rejects): such a scene is the ground plane only, written with the same template and materials."""

    def load(self, height, setting, welded=True, edge=False, tag='s'):
        if np.asarray(height).max() > 0:
            return super().load(height, setting, welded, edge, tag)
        import rt_common as rc
        from sionna.rt import PlanarArray, Transmitter, load_scene
        d = self.workdir / tag
        d.mkdir(parents=True, exist_ok=True)
        gv, gf = rc.build_ground_mesh(0.0)
        rc.write_ply(str(d / 'ground.ply'), gv, gf)
        m = g.MATERIAL
        (d / 'scene.xml').write_text(rc.SCENE_XML.format(bldg_mat=m['bldg_mat'], ground_mat=m['ground_mat'],
                                                         bldg_thick=m['bldg_thick'], ground_thick=m['ground_thick'],
                                                         scat=g.SETTINGS[setting]['scat'], building_shape=''))
        scene = load_scene(str(d / 'scene.xml'), merge_shapes=True)
        scene.frequency = 2.4e9
        scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern='iso', polarization='V')
        scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern='iso', polarization='V')
        scene.add(Transmitter(name='tx', position=[0.0, 0.0, 10.0], power_dbm=g.EIRP_DBM))
        self.scene, self.setting, self.edge, self.stats = scene, setting, edge, dict(n_faces=0, ground_only=True)
        return self.stats


def all_blocks(blocks_json=None):
    if blocks_json:
        return sorted(f"{b['city']}/{b['block']}" for b in json.loads(Path(blocks_json).read_text())['blocks'])
    return sorted(f'{c.name}/{b.name}' for c in g.DATASET.iterdir() if c.is_dir()
                  for b in c.iterdir() if (b / 'heightMap.npy').exists())


def tx_ids(key):
    return sorted(int(p.name[:5]) for p in (g.DATASET / key / 'data').glob('*_positionMap.npy'))


def tx_place(key, tx, height):
    """-> (row, col) float, z (m), roof bool, macro bool; None if the marker is empty."""
    ys, xs = np.nonzero(np.load(g.DATASET / key / 'data' / f'{tx:05d}_positionMap.npy'))
    if len(ys) == 0:
        return None
    macro = bool(np.random.default_rng([zlib.crc32(key.encode()), tx]).random() < P_MACRO)
    ref = MACRO_M if macro else MICRO_M
    hm = height[ys, xs]
    roof = bool((hm > 0).any())
    z = max(float(hm.max()) + ROOF_POLE_M, ref) if roof else ref
    return (float(ys.mean()), float(xs.mean())), z, roof, macro


def to_i8(db):
    return np.round(np.clip(db, g.FLOOR, g.CEIL)).astype(np.int8)


def cmd_run(a):
    blocks = all_blocks(a.blocks_json)
    chunks = [blocks[i:i + a.blocks_per_chunk] for i in range(0, len(blocks), a.blocks_per_chunk)]
    if a.dynamic:
        mine = list(range(a.worker % len(chunks), len(chunks))) + list(range(a.worker % len(chunks)))
    else:
        mine = [c for c in range(len(chunks)) if c % a.nworkers == a.worker]
    if a.max_chunks:
        mine = mine[:a.max_chunks]
    out = Path(a.out)
    (out / 'chunks').mkdir(parents=True, exist_ok=True)
    (out / 'logs').mkdir(parents=True, exist_ok=True)
    (out / 'claims').mkdir(parents=True, exist_ok=True)
    log = open(out / 'logs' / f'w{a.worker:03d}.jsonl', 'a')
    sim = Sim(a.threads, f'/tmp/v1_resim_{os.getpid()}')
    for c in mine:
        dst = out / 'chunks' / f'chunk_{c:04d}.npz'
        if dst.exists():
            continue
        if a.dynamic:
            try:
                fd = os.open(out / 'claims' / f'chunk_{c:04d}', os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            os.write(fd, f'{os.uname().nodename} {os.getpid()} w{a.worker} {time.time():.0f}'.encode())
            os.close(fd)
        acc = dict(block=[], tx=[], tx_rc=[], tx_z=[], roof=[], macro=[], maps=[])
        for key in chunks[c]:
            h = g.load_block(*key.split('/'))
            t0 = time.time()
            sim.load(h, SETTING, tag='s')
            load_s, rsec, skipped = time.time() - t0, 0.0, []
            for tx in tx_ids(key):
                p = tx_place(key, tx, h)
                if p is None:
                    skipped.append(tx)
                    continue
                rc, z, roof, macro = p
                db, sec = sim.render(rc, z, SPT, RT_SEED)
                rsec += sec
                for k, v in zip(('block', 'tx', 'tx_rc', 'tx_z', 'roof', 'macro', 'maps'), (key, tx, rc, z, roof, macro, to_i8(db))):
                    acc[k].append(v)
            log.write(json.dumps(dict(chunk=c, block=key, scene_load_s=round(load_s, 2), render_s=round(rsec, 2),
                                      n_tx=len(tx_ids(key)) - len(skipped), skipped=skipped, end=time.time())) + '\n')
            log.flush()
        tmp = dst.with_suffix('.tmp.npz')
        np.savez(tmp, block=np.array(acc['block']), tx=np.array(acc['tx'], np.int16),
                 tx_rc=np.array(acc['tx_rc'], np.float32), tx_z=np.array(acc['tx_z'], np.float32),
                 roof=np.array(acc['roof'], bool), macro=np.array(acc['macro'], bool), maps=np.stack(acc['maps']))
        os.replace(tmp, dst)
        print(f'chunk {c} done {time.strftime("%H:%M:%S")}', flush=True)


def cmd_check(a):
    blocks = all_blocks(a.blocks_json)
    n_chunks = -(-len(blocks) // a.blocks_per_chunk)
    out = Path(a.out)
    have = sorted(out.glob('chunks/chunk_*.npz'))
    rows = [json.loads(l) for f in sorted(out.glob('logs/w*.jsonl')) for l in open(f)]
    rs = np.array([r['render_s'] / max(r['n_tx'], 1) for r in rows]) if rows else np.zeros(0)
    print(json.dumps(dict(blocks=len(blocks), chunks_total=n_chunks, chunks_done=len(have),
                          blocks_logged=len(rows), skipped_tx=sum(len(r['skipped']) for r in rows),
                          sec_per_render_median=float(np.median(rs)) if len(rs) else None,
                          scene_load_s_median=float(np.median([r['scene_load_s'] for r in rows])) if rows else None)))


def cmd_floorcheck(a):
    out = Path(a.out)
    fr = {True: [], False: []}
    roof = {True: 0, False: 0}
    for f in sorted(out.glob('chunks/chunk_*.npz')):
        d = np.load(f)
        for i in range(len(d['tx'])):
            nb = g.load_block(*str(d['block'][i]).split('/')) == 0
            fr[bool(d['macro'][i])].append(float((d['maps'][i][nb] <= g.FLOOR).mean()))
            roof[bool(d['macro'][i])] += int(d['roof'][i])
    res = {}
    for k, name in ((False, 'micro'), (True, 'macro')):
        v = np.array(fr[k])
        res[name] = dict(n=len(v), roof_tx=roof[k], floor_frac_median=float(np.median(v)), mean=float(v.mean()),
                         q10_q25_q75_q90=[float(x) for x in np.quantile(v, [0.1, 0.25, 0.75, 0.9])],
                         frac_maps_floor_gt_0p9=float((v > 0.9).mean()))
    res['rule'] = 'micro median <= 0.6 -> start the full runs; > 0.6 -> check before the full runs'
    res['go'] = res['micro']['floor_frac_median'] <= 0.6
    print(json.dumps(res, indent=1))
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['run', 'check', 'floorcheck'])
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--nworkers', type=int, default=1)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-chunks', type=int)
    ap.add_argument('--blocks-per-chunk', type=int, default=BPC)
    ap.add_argument('--blocks-json')
    ap.add_argument('--dynamic', action='store_true')
    ap.add_argument('--json-out')
    a = ap.parse_args()
    dict(run=cmd_run, check=cmd_check, floorcheck=cmd_floorcheck)[a.cmd](a)


if __name__ == '__main__':
    main()
