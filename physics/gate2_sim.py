"""Gate 2 (benchmark v2): re-simulate v1 radio maps from the stored (old) heights and measure ray-tracing throughput.

Protocol: the gate-2 protocol and its re-simulation specification.
Scene: welded voxel extrusion of the decoded height raster (roofs = 1 m squares, walls only where the neighbour is
lower, split at every integer metre so there are no T-junctions; vertices welded on integer coordinates, so Sionna's
edge topology sees building corners as wedges and coplanar seams as interior edges).

Run on CPU (LLVM), e.g.
  export DRJIT_LIBLLVM_PATH=/usr/lib/x86_64-linux-gnu/libLLVM-17.so.1
  $PY physics/gate2_sim.py sample
  $PY physics/gate2_sim.py noise  --worker i --nworkers n --out /tmp/gate2/noise
  $PY physics/gate2_sim.py run    --worker i --nworkers n --out /tmp/gate2/main --spt A3=.. A7=.. B=..
  $PY physics/gate2_sim.py threads --out /tmp/gate2/threads
  $PY physics/gate2_sim.py controls --out /tmp/gate2/controls --main /tmp/gate2/main --spt B=..
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get('R2M_ROOT', '.'))   # project root holding the data dirs
CODE = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'dataset_v1'
SPLITS = ROOT / 'benchmark_v1/splits.json'
SAMPLE = CODE / 'reports/gate2/sample.json'
sys.path.insert(0, str(ROOT / 'sim_scripts'))   # rt_common (unwelded control)

N = 256
FLOOR, CEIL = -120.0, -70.0
EIRP_DBM = 0.0
TX5 = [61, 24, 94, 75, 39]
ROOF_OFFSETS = [1, 2, 3]
STREET_HEIGHTS = [5, 10, 15, 20, 25, 30]
MIN_PIX = 500
SETTINGS = {
    'A3': dict(max_depth=5, specular_reflection=True, diffuse_reflection=True, diffraction=False, scat=0.3),
    'A7': dict(max_depth=5, specular_reflection=True, diffuse_reflection=True, diffraction=False, scat=0.7),
    'B': dict(max_depth=4, specular_reflection=True, diffuse_reflection=False, diffraction=True, scat=0.0),
}
MATERIAL = dict(bldg_mat='concrete', bldg_thick=0.3, ground_mat='medium_dry_ground', ground_thick=0.1)


# ----------------------------------------------------------------------------- data
def decode_height(h):
    h = np.asarray(h).astype(np.int16)
    return (h + 256 * (h < 0)).astype(np.int32)


def load_block(city, block):
    d = DATASET / city / block
    return decode_height(np.load(d / 'heightMap.npy'))


def load_tx(city, block, tx):
    d = DATASET / city / block / 'data'
    ref = np.clip(np.round(np.load(d / f'{tx:05d}_radioMap.npy').astype(np.float64)), FLOOR, CEIL)
    ys, xs = np.nonzero(np.load(d / f'{tx:05d}_positionMap.npy'))
    return ref, (float(ys.mean()), float(xs.mean())), (ys, xs)


def tx_candidates(height, marker):
    hm = height[marker]
    if (hm > 0).any():
        base = int(hm.max())
        return 'roof', base, [base + o for o in ROOF_OFFSETS]
    return 'street', 0, list(STREET_HEIGHTS)


def cmd_sample(a):
    sp = json.loads(SPLITS.read_text())
    rng = np.random.default_rng(0)
    out = []

    def ok(city, b):
        d = DATASET / city / b / 'data'
        return all((d / f'{t:05d}_radioMap.npy').exists() and (d / f'{t:05d}_positionMap.npy').exists() for t in TX5)

    for city in sorted(sp['id_cities']):
        blocks = sorted(b for b in sp['splits_by_city'][city]['train'] if ok(city, b))
        rate = np.array([(load_block(city, b) > 0).mean() for b in blocks])
        order = np.argsort(rate, kind='stable')
        for k, stratum in enumerate(np.array_split(order, 6)):
            i = int(rng.choice(stratum))
            out.append(dict(city=city, block=blocks[i], split='train', stratum=k, built_rate=float(rate[i])))
    for city in ('paris', 'tokyo'):
        blocks = sorted(b for b in sp['ood_test'][city] if ok(city, b))
        i = int(rng.choice(len(blocks)))
        out.append(dict(city=city, block=blocks[i], split='ood_test', stratum=None,
                        built_rate=float((load_block(city, blocks[i]) > 0).mean())))
    SAMPLE.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE.write_text(json.dumps(dict(protocol='reports/GATE2_PROTOCOL_2026-10-10.md', seed=0, tx=TX5, blocks=out),
                                 indent=1) + '\n')
    print(f'wrote {SAMPLE}: {len(out)} blocks')


# ----------------------------------------------------------------------------- mesh
def welded_mesh(height):
    """Decoded integer height raster -> (verts float32 [V,3], faces int32 [F,3], stats). See module docstring."""
    h = np.asarray(height, np.int64)
    rr, cc = np.nonzero(h > 0)
    z = h[rr, cc]
    x0, x1, y0, y1 = cc - 128, cc - 127, 127 - rr, 128 - rr
    quads = [np.stack([np.stack([x0, y0, z], 1), np.stack([x1, y0, z], 1),
                       np.stack([x1, y1, z], 1), np.stack([x0, y1, z], 1)], 1)]
    hp = np.zeros((N + 2, N + 2), np.int64)
    hp[1:-1, 1:-1] = h
    nb = dict(xp=hp[rr + 1, cc + 2], xm=hp[rr + 1, cc], yp=hp[rr, cc + 1], ym=hp[rr + 2, cc + 1])
    for side, hn in nb.items():
        m = hn < z
        k = (z - hn)[m]                                   # number of 1 m slabs
        rep = np.repeat(np.arange(m.sum()), k)
        zb = np.repeat(hn[m], k) + (np.arange(rep.size) - np.repeat(np.cumsum(k) - k, k))
        zt = zb + 1
        a0, a1, b0, b1 = x0[m][rep], x1[m][rep], y0[m][rep], y1[m][rep]
        P = lambda px, py, pz: np.stack([px, py, pz], 1)  # noqa: E731
        if side == 'xp':
            q = [P(a1, b0, zb), P(a1, b1, zb), P(a1, b1, zt), P(a1, b0, zt)]
        elif side == 'xm':
            q = [P(a0, b1, zb), P(a0, b0, zb), P(a0, b0, zt), P(a0, b1, zt)]
        elif side == 'yp':
            q = [P(a1, b1, zb), P(a0, b1, zb), P(a0, b1, zt), P(a1, b1, zt)]
        else:
            q = [P(a0, b0, zb), P(a1, b0, zb), P(a1, b0, zt), P(a0, b0, zt)]
        quads.append(np.stack(q, 1))
    q = np.concatenate(quads)                             # [M,4,3] integers
    verts, inv = np.unique(q.reshape(-1, 3), axis=0, return_inverse=True)
    inv = inv.reshape(-1, 4)
    faces = np.concatenate([inv[:, [0, 1, 2]], inv[:, [0, 2, 3]]]).astype(np.int64)
    # topology check: every directed edge must have its reverse, except wall bottoms at z = 0
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = e[:, 0] * len(verts) + e[:, 1]
    rkey = e[:, 1] * len(verts) + e[:, 0]
    has_rev = np.isin(key, rkey)
    ground = (verts[e[:, 0], 2] == 0) & (verts[e[:, 1], 2] == 0)
    bad = int((~has_rev & ~ground).sum())
    _, cnt = np.unique(np.minimum(key, rkey), return_counts=True)
    stats = dict(n_faces=int(len(faces)), n_verts=int(len(verts)), boundary_nonground=bad,
                 boundary_ground=int((~has_rev & ground).sum()), nonmanifold_edges=int((cnt > 2).sum()))
    if bad:
        raise RuntimeError(f'mesh has {bad} non-ground boundary half-edges')
    return verts.astype(np.float32), faces.astype(np.int32), stats


def write_scene(d, height, scat, welded=True):
    import rt_common as rc
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    if welded:
        v, f, stats = welded_mesh(height)
    else:
        v, f = rc.build_building_mesh(height.astype(np.float64))
        stats = dict(n_faces=int(len(f)), n_verts=int(len(v)), unwelded=True)
    rc.write_ply(str(d / 'buildings.ply'), v, f)
    gv, gf = rc.build_ground_mesh(0.0)
    rc.write_ply(str(d / 'ground.ply'), gv, gf)
    m = MATERIAL
    (d / 'scene.xml').write_text(rc.SCENE_XML.format(bldg_mat=m['bldg_mat'], ground_mat=m['ground_mat'],
                                                     bldg_thick=m['bldg_thick'], ground_thick=m['ground_thick'],
                                                     scat=scat, building_shape=rc.BUILDING_SHAPE))
    return d / 'scene.xml', stats


# ----------------------------------------------------------------------------- rendering
class Sim:
    def __init__(self, threads, workdir):
        import drjit as dr
        import mitsuba as mi
        mi.set_variant(os.environ.get('MI_VARIANT', 'llvm_ad_mono_polarized'))
        dr.set_thread_count(threads)
        from sionna.rt import RadioMapSolver
        self.mi, self.dr, self.threads = mi, dr, threads
        self.solver = RadioMapSolver()
        self.workdir = Path(workdir)
        self.remap = None

    def load(self, height, setting, welded=True, edge=False, tag='s'):
        from sionna.rt import PlanarArray, Transmitter, load_scene
        xml, stats = write_scene(self.workdir / tag, height, SETTINGS[setting]['scat'], welded)
        scene = load_scene(str(xml), merge_shapes=True)
        scene.frequency = 2.4e9
        scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern='iso', polarization='V')
        scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern='iso', polarization='V')
        scene.add(Transmitter(name='tx', position=[0.0, 0.0, 10.0], power_dbm=EIRP_DBM))
        stats['mitsuba_boundary_dedges'] = self.boundary_dedges(scene)
        self.scene, self.setting, self.edge, self.stats = scene, setting, edge, stats
        return stats

    def boundary_dedges(self, scene):
        """Mitsuba's own edge topology per shape (must match the numpy check for the welded building mesh)."""
        mi, dr = self.mi, self.dr
        out = {}
        for sh in scene.mi_scene.shapes():
            try:
                opp = np.asarray(sh.opposite_dedge(dr.arange(mi.UInt32, 3 * sh.face_count())))
                out[str(sh.id())] = int((opp == 0xFFFFFFFF).sum())
            except Exception as ex:   # noqa: BLE001
                out[str(sh.id())] = f'n/a ({type(ex).__name__}: {ex})'[:200]
        return out

    def render(self, tx_rc, tx_z, spt, seed):
        """-> received power (dBm, unclipped; -inf -> -300) on the 256x256 grid in array coordinates, seconds."""
        x, y = tx_rc[1] - 127.5, 127.5 - tx_rc[0]
        self.scene.get('tx').position = self.mi.Point3f(float(x), float(y), float(tx_z))
        s = SETTINGS[self.setting]
        t0 = time.time()
        rm = self.solver(self.scene, center=[0.0, 0.0, 1.5], orientation=[0.0, 0.0, 0.0], size=[256.0, 256.0],
                         cell_size=[1.0, 1.0], samples_per_tx=int(spt), max_depth=s['max_depth'], los=True,
                         specular_reflection=s['specular_reflection'], diffuse_reflection=s['diffuse_reflection'],
                         refraction=True, diffraction=s['diffraction'], edge_diffraction=self.edge, seed=int(seed))
        pg = np.asarray(rm.path_gain.numpy())[0]
        sec = time.time() - t0
        if self.remap is None:
            cc = np.asarray(rm.cell_centers.numpy())
            ri = np.clip(np.floor(127.5 - cc[..., 1] + 0.5 + 1e-6).astype(int), 0, N - 1)
            ci = np.clip(np.floor(cc[..., 0] + 127.5 + 0.5 + 1e-6).astype(int), 0, N - 1)
            assert len(np.unique(ri * N + ci)) == N * N
            self.remap = (ri, ci)
        out = np.zeros((N, N))
        out[self.remap] = pg
        with np.errstate(divide='ignore'):
            db = 10 * np.log10(np.maximum(out, 1e-30)) + EIRP_DBM
        return db, sec


# ----------------------------------------------------------------------------- metrics
def los_mask(height, tx_rc, tx_z):
    sys.path.insert(0, str(CODE / 'physics'))
    from box_city import los_blocked
    return ~los_blocked(height, tx_rc, tx_z)


def metrics(sim_db, ref, height, los=None):
    s = np.clip(sim_db, FLOOR, CEIL)
    nb = height == 0
    P = nb & (ref > FLOOR) & (s > FLOOR)
    n = int(P.sum())
    err = np.abs(s - ref)
    fr, fs = nb & (ref <= FLOOR), nb & (s <= FLOOR)
    union = int((fr | fs).sum())
    out = dict(n_pix=n, med_err=float(np.median(err[P])) if n >= MIN_PIX else None,
               mean_err=float(err[P].mean()) if n >= MIN_PIX else None,
               iou_floor=float((fr & fs).sum() / union) if union else None,
               floor_frac_ref=float(fr.sum() / nb.sum()), floor_frac_sim=float(fs.sum() / nb.sum()),
               offset_med=float(np.median((ref - s)[P])) if n >= MIN_PIX else None,
               mae_all=float(err.mean()))
    if los is not None:
        for name, msk in (('los', los), ('nlos', ~los)):
            q = P & msk
            out[f'med_err_{name}'] = float(np.median(err[q])) if q.sum() >= 100 else None
            out[f'n_{name}'] = int(q.sum())
    return out


# ----------------------------------------------------------------------------- jobs
def sample_blocks():
    return json.loads(SAMPLE.read_text())['blocks']


def shard(groups, worker, nworkers):
    """Longest-processing-time assignment of (cost, item) groups; deterministic."""
    load = [0.0] * nworkers
    mine = []
    for cost, g in sorted(groups, key=lambda t: -t[0]):
        w = int(np.argmin(load))
        load[w] += cost
        if w == worker:
            mine.append(g)
    return mine


def run_groups(a, groups, label):
    """Each group = one scene (block, setting, mesh variant, optional relative flip of the height raster) and its
    renders. flip: the height raster is flipped up-down while the reference map and TX marker stay as stored."""
    out = Path(a.out)
    (out / 'maps').mkdir(parents=True, exist_ok=True)
    sim = Sim(a.threads, f'/tmp/gate2_work_{os.getpid()}')
    log = open(out / f'{label}_w{a.worker:02d}.jsonl', 'a')
    t_start = time.time()
    for g in groups:
        blk = g['blk']
        height = load_block(blk['city'], blk['block'])
        if g.get('flip'):
            height = height[::-1].copy()
        welded, edge = g.get('welded', True), g.get('edge', False)
        t0 = time.time()
        st = sim.load(height, g['setting'], welded=welded, edge=edge,
                      tag=f"{blk['block']}_{g['setting']}{g.get('suffix', '')}")
        load_s = time.time() - t0
        maps = {}
        for job in g['jobs']:
            ref, tx_rc, _ = load_tx(blk['city'], blk['block'], job['tx'])
            db, sec = sim.render(tx_rc, job['h'], job['spt'], job['seed'])
            row = dict(city=blk['city'], block=blk['block'], tx=job['tx'], setting=g['setting'], group=job['group'],
                       base=job['base'], h=job['h'], spt=job['spt'], seed=job['seed'], seconds=round(sec, 2),
                       threads=a.threads, welded=welded, edge=edge, flip=bool(g.get('flip')),
                       scene_load_s=round(load_s, 2), mesh=st, time=time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime()))
            row.update(metrics(db, ref, height, los_mask(height, tx_rc, job['h']) if job.get('los') else None))
            log.write(json.dumps(row) + '\n')
            log.flush()
            maps[f"{job['tx']}_{job['h']}_{job['spt']}_{job['seed']}"] = db.astype(np.float16)
            load_s = 0.0
        np.savez(out / 'maps' / f"{label}_{blk['block']}_{g['setting']}{g.get('suffix', '')}.npz", **maps)
    log.write(json.dumps(dict(done=True, worker=a.worker, seconds=round(time.time() - t_start, 1))) + '\n')
    log.close()


def cmd_noise(a):
    blocks = sample_blocks()
    groups = []
    for bi in (0, 20, 40):
        blk = blocks[bi]
        height = load_block(blk['city'], blk['block'])
        _, _, marker = load_tx(blk['city'], blk['block'], 61)
        grp, base, _ = tx_candidates(height, marker)
        h = base + 2 if grp == 'roof' else 15
        for setting in SETTINGS:
            jobs = [dict(tx=61, group=grp, base=base, h=h, spt=int(s), seed=sd) for s in a.spts for sd in (42, 1001, 7)]
            groups.append((sum(j['spt'] for j in jobs), dict(blk=blk, setting=setting, jobs=jobs)))
    run_groups(a, shard(groups, a.worker, a.nworkers), 'noise')


def cmd_run(a):
    spt = dict(kv.split('=') for kv in a.spt)
    groups = []
    for blk in sample_blocks():
        height = load_block(blk['city'], blk['block'])
        for setting in SETTINGS:
            jobs = []
            for tx in TX5:
                _, _, marker = load_tx(blk['city'], blk['block'], tx)
                grp, base, hs = tx_candidates(height, marker)
                jobs += [dict(tx=tx, group=grp, base=base, h=h, spt=int(float(spt[setting])), seed=42, los=True) for h in hs]
            groups.append((len(jobs) * float(spt[setting]), dict(blk=blk, setting=setting, jobs=jobs)))
    run_groups(a, shard(groups, a.worker, a.nworkers), 'main')


def cmd_threads(a):
    blk = sample_blocks()[0]
    height = load_block(blk['city'], blk['block'])
    _, tx_rc, marker = load_tx(blk['city'], blk['block'], 61)
    grp, base, _ = tx_candidates(height, marker)
    h = base + 2 if grp == 'roof' else 15
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for th in (4, 8, 16):
        a.threads = th
        sim = Sim(th, f'/tmp/gate2_work_{os.getpid()}_{th}')
        sim.load(height, 'B')
        for rep in range(2):
            _, sec = sim.render(tx_rc, h, int(float(a.spt_one)), 42)
            rows.append(dict(threads=th, rep=rep, seconds=round(sec, 2), block=blk['block'], spt=a.spt_one))
            print(rows[-1], flush=True)
    (out / 'threads.json').write_text(json.dumps(rows, indent=1))


def best_rows(main_dir, setting):
    rows = [json.loads(l) for f in sorted(Path(main_dir).glob('main_w*.jsonl')) for l in open(f)]
    rows = [r for r in rows if 'block' in r and r['setting'] == setting and r['med_err'] is not None]
    best = {}
    for r in sorted(rows, key=lambda r: (r['med_err'], r['h'])):
        best.setdefault((r['block'], r['tx']), r)
    return best


def cmd_controls(a):
    """Protocol section 7: relative flip (blocks 1-2, best setting, full height search) and welded vs unwelded mesh
    (block 1, TX 61, setting B, its best height, two seeds)."""
    spt = {k: int(float(v)) for k, v in (kv.split('=') for kv in a.spt)}
    blocks = sample_blocks()
    groups = []
    for bi in (0, 1):
        blk = blocks[bi]
        hf = load_block(blk['city'], blk['block'])[::-1]
        jobs = []
        for tx in TX5:
            _, _, marker = load_tx(blk['city'], blk['block'], tx)
            grp, base, hs = tx_candidates(hf, marker)
            jobs += [dict(tx=tx, group=grp, base=base, h=h, spt=spt[a.flip_setting], seed=42) for h in hs]
        groups.append((len(jobs), dict(blk=blk, setting=a.flip_setting, jobs=jobs, flip=True, suffix='_flip')))
    blk = blocks[0]
    r0 = best_rows(a.main, 'B')[(blk['block'], 61)]
    for welded, edge in ((True, False), (False, False), (False, True)):
        jobs = [dict(tx=61, group=r0['group'], base=r0['base'], h=r0['h'], spt=spt['B'], seed=sd) for sd in (42, 1001)]
        groups.append((2, dict(blk=blk, setting='B', jobs=jobs, welded=welded, edge=edge,
                               suffix=f'_w{int(welded)}e{int(edge)}')))
    run_groups(a, shard(groups, a.worker, a.nworkers), 'controls')


def cmd_load(a):
    """Throughput / co-location load (protocol section 8): render sample tasks (mid TX height, setting --setting,
    seed = 42 + i) in a loop until --until (unix time). Only seconds per render are logged; no maps are kept."""
    blocks = sample_blocks()
    rng = np.random.default_rng(1000 + a.worker)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sim = Sim(a.threads, f'/tmp/gate2_work_{os.getpid()}')
    log = open(out / f'load_w{a.worker:02d}.jsonl', 'a')
    spt = int(float(a.spt_one))
    i = 0
    while time.time() < a.until:
        blk = blocks[int(rng.integers(len(blocks)))]
        height = load_block(blk['city'], blk['block'])
        t0 = time.time()
        sim.load(height, a.setting, tag=f"{blk['block']}_{a.setting}")
        load_s = time.time() - t0
        for tx in TX5:
            if time.time() >= a.until:
                break
            _, tx_rc, marker = load_tx(blk['city'], blk['block'], tx)
            grp, base, hs = tx_candidates(height, marker)
            _, sec = sim.render(tx_rc, hs[len(hs) // 2], spt, 42 + i)
            i += 1
            log.write(json.dumps(dict(block=blk['block'], tx=tx, setting=a.setting, spt=spt, threads=a.threads,
                                      variant=os.environ.get('MI_VARIANT'), seconds=round(sec, 3),
                                      scene_load_s=round(load_s, 3), end=round(time.time(), 1))) + '\n')
            log.flush()
            load_s = 0.0
    log.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['sample', 'noise', 'run', 'threads', 'controls', 'load'])
    ap.add_argument('--out')
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--nworkers', type=int, default=1)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--spts', type=float, nargs='+', default=[5e7, 1e8, 2e8])
    ap.add_argument('--spt', nargs='+', default=[])
    ap.add_argument('--spt-one', default='1e8')
    ap.add_argument('--main')
    ap.add_argument('--flip-setting', default='B')
    ap.add_argument('--setting', default='B')
    ap.add_argument('--until', type=float, default=0.0)
    a = ap.parse_args()
    a.spts = [int(s) for s in a.spts]
    dict(sample=cmd_sample, noise=cmd_noise, run=cmd_run, threads=cmd_threads, controls=cmd_controls,
         load=cmd_load)[a.cmd](a)


if __name__ == '__main__':
    main()
