"""Gate 2 amendment 1: exploratory settings / TX heights / height
scenarios. Imports gate2_sim (unchanged); adds settings S5 / S5x and a refraction switch here.
usage (with the environment of gate2_sim.py), then
  explore.py run --half tune|confirm [--configs B/stored ...] --worker i --nworkers n --out DIR [--threads 8]
  explore.py summarize --out DIR [--half tune]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gate2_sim as g  # noqa: E402

g.SETTINGS.update({
    'S5': dict(max_depth=5, specular_reflection=True, diffuse_reflection=False, diffraction=False, scat=0.0),
    'S5x': dict(max_depth=5, specular_reflection=True, diffuse_reflection=False, diffraction=False, scat=0.0),
})
REFRACTION = {'S5x': False}
SPT = {'A3': int(4e8), 'B': int(5e7), 'S5': int(5e7), 'S5x': int(5e7)}
CONFIGS = ['A3/stored', 'B/stored', 'B/half', 'B/flat10', 'S5/stored', 'S5/half', 'S5/flat10', 'S5x/stored']
STREET = [20, 25, 30, 35, 40, 50]
ROOF = [1, 2, 3, 5, 10]
SEED2_CONFIGS = ('A3/stored', 'B/stored')     # IoU noise ceiling: seed 1001 on the first 5 tuning blocks


def scenario(h, name):
    if name == 'stored':
        return h
    if name == 'half':
        return np.where(h > 0, np.maximum(np.round(h * 0.5), 1), 0).astype(h.dtype)
    if name == 'flat10':
        return np.where(h > 0, 10, 0).astype(h.dtype)
    raise ValueError(name)


class XSim(g.Sim):
    def render(self, tx_rc, tx_z, spt, seed):
        x, y = tx_rc[1] - 127.5, 127.5 - tx_rc[0]
        self.scene.get('tx').position = self.mi.Point3f(float(x), float(y), float(tx_z))
        s = g.SETTINGS[self.setting]
        t0 = time.time()
        rm = self.solver(self.scene, center=[0.0, 0.0, 1.5], orientation=[0.0, 0.0, 0.0], size=[256.0, 256.0],
                         cell_size=[1.0, 1.0], samples_per_tx=int(spt), max_depth=s['max_depth'], los=True,
                         specular_reflection=s['specular_reflection'], diffuse_reflection=s['diffuse_reflection'],
                         refraction=REFRACTION.get(self.setting, True), diffraction=s['diffraction'],
                         edge_diffraction=False, seed=int(seed))
        pg = np.asarray(rm.path_gain.numpy())[0]
        sec = time.time() - t0
        if self.remap is None:
            cc = np.asarray(rm.cell_centers.numpy())
            ri = np.clip(np.floor(127.5 - cc[..., 1] + 0.5 + 1e-6).astype(int), 0, g.N - 1)
            ci = np.clip(np.floor(cc[..., 0] + 127.5 + 0.5 + 1e-6).astype(int), 0, g.N - 1)
            self.remap = (ri, ci)
        out = np.zeros((g.N, g.N))
        out[self.remap] = pg
        with np.errstate(divide='ignore'):
            return 10 * np.log10(np.maximum(out, 1e-30)) + g.EIRP_DBM, sec


def half_blocks(half):
    b = g.sample_blocks()
    return [x for i, x in enumerate(b) if (i % 2 == 0) == (half == 'tune')]


def cmd_run(a):
    groups = []
    blocks = half_blocks(a.half)
    for bi, blk in enumerate(blocks):
        for cfg in a.configs:
            seeds = (42, 1001) if (a.half == 'tune' and bi < 5 and cfg in SEED2_CONFIGS) else (42,)
            groups.append((SPT[cfg.split('/')[0]] * len(seeds), dict(blk=blk, cfg=cfg, seeds=seeds)))
    mine = g.shard(groups, a.worker, a.nworkers)
    out = Path(a.out)
    (out / 'maps').mkdir(parents=True, exist_ok=True)
    sim = XSim(a.threads, f'/tmp/gate2_x_{os.getpid()}')
    log = open(out / f'explore_{a.half}_w{a.worker:02d}.jsonl', 'a')
    for gr in mine:
        blk, cfg = gr['blk'], gr['cfg']
        setting, scn = cfg.split('/')
        stored = g.load_block(blk['city'], blk['block'])
        h = scenario(stored, scn)
        sim.load(h, setting, tag=f"{blk['block']}_{setting}_{scn}")
        maps = {}
        for tx in g.TX5:
            ref, tx_rc, marker = g.load_tx(blk['city'], blk['block'], tx)
            hm = h[marker]
            if (hm > 0).any():
                grp, base = 'roof', int(hm.max())
                hs = [base + o for o in ROOF]
            else:
                grp, base, hs = 'street', 0, STREET
            for hz in hs:
                for sd in gr['seeds']:
                    db, sec = sim.render(tx_rc, hz, SPT[setting], sd)
                    row = dict(city=blk['city'], block=blk['block'], tx=tx, cfg=cfg, setting=setting, scenario=scn,
                               group=grp, base=base, h=hz, seed=sd, spt=SPT[setting], seconds=round(sec, 3),
                               variant=os.environ.get('MI_VARIANT'))
                    row.update(g.metrics(db, ref, stored))
                    log.write(json.dumps(row) + '\n')
                    log.flush()
                    maps[f'{tx}_{hz}_{sd}'] = db.astype(np.float16)
        np.savez(out / 'maps' / f"x_{a.half}_{blk['block']}_{setting}_{scn}.npz", **maps)
    log.write(json.dumps(dict(done=True, worker=a.worker)) + '\n')
    log.close()


def cmd_summarize(a):
    out = Path(a.out)
    rows = [json.loads(l) for f in sorted(out.glob(f'explore_{a.half}_w*.jsonl')) for l in open(f)]
    rows = [r for r in rows if 'block' in r]
    res = {}
    for cfg in sorted({r['cfg'] for r in rows}):
        rs = [r for r in rows if r['cfg'] == cfg and r['seed'] == 42]
        best = {}
        for r in sorted(rs, key=lambda r: (r['med_err'] if r['med_err'] is not None else 1e9, r['h'])):
            best.setdefault((r['block'], r['tx']), r)
        bv = list(best.values())
        med = [r['med_err'] for r in bv if r['med_err'] is not None]
        iou = [r['iou_floor'] for r in bv if r['iou_floor'] is not None]
        street = {}
        for r in bv:
            if r['group'] == 'street':
                street[r['h']] = street.get(r['h'], 0) + 1
        roof = {}
        for r in bv:
            if r['group'] == 'roof':
                roof[r['h'] - r['base']] = roof.get(r['h'] - r['base'], 0) + 1
        res[cfg] = dict(n_maps=len(bv), med_err_median=float(np.median(med)), iou_median=float(np.median(iou)),
                        iou_mean=float(np.mean(iou)), floor_frac_sim=float(np.median([r['floor_frac_sim'] for r in bv])),
                        floor_frac_ref=float(np.median([r['floor_frac_ref'] for r in bv])),
                        mae_all=float(np.median([r['mae_all'] for r in bv])),
                        street_best=dict(sorted(street.items())), roof_best_offset=dict(sorted(roof.items())),
                        sec_median=float(np.median([r['seconds'] for r in rs])))
        # IoU noise ceiling: seed 42 vs seed 1001 renders at the same (block, tx, h), best height
        if cfg in SEED2_CONFIGS and a.half == 'tune':
            ious = []
            for (b, t), r in best.items():
                f = out / 'maps' / f"x_tune_{b}_{r['setting']}_{r['scenario']}.npz"
                z = np.load(f)
                k1, k2 = f"{t}_{r['h']}_42", f"{t}_{r['h']}_1001"
                if k2 not in z.files:
                    continue
                nb = g.load_block(r['city'], b) == 0
                f1 = nb & (np.clip(z[k1].astype(float), g.FLOOR, g.CEIL) <= g.FLOOR)
                f2 = nb & (np.clip(z[k2].astype(float), g.FLOOR, g.CEIL) <= g.FLOOR)
                u = (f1 | f2).sum()
                if u:
                    ious.append(float((f1 & f2).sum() / u))
            res[cfg]['iou_seed_vs_seed'] = dict(n=len(ious), median=float(np.median(ious)) if ious else None)
    ok = {c: v for c, v in res.items() if v['med_err_median'] <= 3}
    pick = max(ok, key=lambda c: (ok[c]['iou_median'], -ok[c]['med_err_median'])) if ok else None
    summary = dict(half=a.half, configs=res, selected=pick if a.half == 'tune' else None)
    (out / f'explore_{a.half}_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    for c, v in res.items():
        print(f"{c:12s} med {v['med_err_median']:.2f}  IoU med {v['iou_median']:.3f}  floor sim/ref {v['floor_frac_sim']:.3f}/"
              f"{v['floor_frac_ref']:.3f}  maeall {v['mae_all']:.2f}  street {v['street_best']}  roof {v['roof_best_offset']}"
              + (f"  seedIoU {v['iou_seed_vs_seed']}" if 'iou_seed_vs_seed' in v else ''))
    print('selected', pick)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'summarize'])
    ap.add_argument('--half', default='tune', choices=['tune', 'confirm'])
    ap.add_argument('--configs', nargs='+', default=CONFIGS)
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--nworkers', type=int, default=1)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    dict(run=cmd_run, summarize=cmd_summarize)[a.cmd](a)


if __name__ == '__main__':
    main()
