"""Frozen-model evaluation: occupancy threshold (selection) -> calibration (calibration split) -> test.

For one run (its selected EMA checkpoint; factorized = stage-1 run + stage-2 run):
  1. model_selection, K=16, selection seeds: choose the height->occupancy threshold tau (metres) from
     {0.5, 1, 2, 3, 5} maximising pooled F1 of (P(h > tau) > 0.5) vs GT B.  Models that sample B
     directly (joint / factorized) use their own B draws instead (tau unused).
  2. calibration, K=16, eval seeds: fit one spread factor s in {0.5, 0.6, ..., 2.0} for
     x' = clip(m + s (x - m), 0, 1) (m = draw mean) minimising block CRPS@16. Only calibration scenes.
  3. each test split: raw and calibrated metrics for nested prefixes k in {1,4,5,16,64} (<= K),
     occupancy metrics, finite-K block interval coverage/width and a tie-randomised block PIT histogram.
Outputs <run>/evaluation/final/{thresholds.json, calibration.json, <split>/per_scene.jsonl, <split>/summary.json}.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HEIGHT_SCALE_M, sha256_file, write_json  # noqa: E402
from datasets import GPUSplit, cfg_condition_channels, cfg_items  # noqa: E402
from diffusion import Diffusion, sample_noise  # noqa: E402
from evaluation import EVAL_SEED_BASE, SELECTION_SEED_BASE, aggregate, draw_seed  # noqa: E402
from metrics_torch import block_means, scene_metrics  # noqa: E402
from train import build_objective  # noqa: E402

TAUS = (0.5, 1.0, 2.0, 3.0, 5.0)
SCALES = tuple(np.round(np.arange(0.5, 2.01, 0.1), 2).tolist())


def load(run_dir, dev, compile_net=True):
    cfg = json.loads((run_dir / 'config_resolved.json').read_text())
    obj = build_objective(cfg).to(dev)
    fam = cfg.get('family', 'direct_height_diffusion')
    out_ch = cfg['model'].get('out_channels', 1) if fam == 'direct_height_diffusion' else obj.out_channels
    in_ch = out_ch if fam == 'direct_height_diffusion' else obj.in_channels
    net = build_model(cfg['model'], cfg_condition_channels(cfg) + extra_condition_channels(cfg), out_ch,
                      in_channels=in_ch).to(dev)
    best = json.loads((run_dir / 'best_selection.json').read_text())
    path = run_dir / best['ema_checkpoint']
    ck = torch.load(path, map_location=dev, weights_only=False)
    net.load_state_dict(ck['ema'])
    net.eval()
    info = dict(run=str(run_dir), recipe=cfg['recipe'], train_seed=cfg['train_seed'], checkpoint=str(path),
                checkpoint_sha256=sha256_file(path), checkpoint_step=ck['step'], selection_kind=best.get('kind'))
    return cfg, obj, (torch.compile(net) if compile_net else net), info


class Source:
    """Yields (chunk_items, height draws [n,K,1,H,W] in [0,1], occupancy draws or None) and the NFE per draw."""

    def __init__(self, run_dir, dev, stage1=None, compile_net=True):
        self.cfg, self.obj, self.net, self.info = load(run_dir, dev, compile_net)
        self.stage1 = load(stage1, dev, compile_net) if stage1 else None
        self.target = self.cfg.get('target', 'height')
        self.extra = self.cfg['data'].get('condition_extra')
        self.dev = dev
        if self.extra == 'gt_occupancy' and not self.stage1:
            raise ValueError('stage-2 model needs --stage1-run (sampled B)')
        s = self.cfg['selection']['sampler']
        self.sampler = s
        self.nfe = None

    def _sample(self, obj, net, cond, seeds, sampler, channels=1):
        noise = sample_noise((len(seeds), channels, *cond.shape[-2:]), seeds, cond.device)
        # eta > 0: the per-step noise comes from a generator keyed by the batch's first draw
        # seed, so stochastic samplers are reproducible; eta = 0 never draws from it (default path unchanged)
        gen = torch.Generator(device=cond.device).manual_seed(int(seeds[0])) if sampler.get('eta', 0) > 0 else None
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cond.is_cuda):
            if isinstance(obj, Diffusion):
                return obj.ddim_sample(net, cond, noise, steps=sampler['steps'], eta=sampler['eta'],
                                       convention=sampler['convention'], generator=gen)
            return obj.sample(net, cond, noise, sampler)

    @torch.no_grad()
    def draws(self, g, items, K, seed_base, per=8):
        for st in range(0, len(items), per):
            ch = torch.as_tensor(items[st:st + per])
            batch = g.batch(ch)
            n = len(ch)
            seeds = [draw_seed(seed_base, s, k) for s in ch[:, 0].tolist() for k in range(K)]
            occ = None
            if self.stage1:                                   # factorized: B_k then A_k | B_k
                c1, o1, n1, _ = self.stage1
                cond = batch['condition'].repeat_interleave(K, 0)
                b, i1 = self._sample(o1, n1, cond, seeds, c1['selection']['sampler'])
                b = (b > 0.5).float()
                seeds2 = [draw_seed(seed_base + STAGE2_SEED_OFFSET, s, k) for s in ch[:, 0].tolist() for k in range(K)]
                a, i2 = self._sample(self.obj, self.net, torch.cat([cond, b], 1), seeds2, self.sampler)
                h, occ = b * a, b
                self.nfe = i1['nfe'] + i2['nfe']
            else:
                cond = compose(batch, self.target, None)[1].repeat_interleave(K, 0)
                ch_out = self.cfg['model'].get('out_channels', 1) if isinstance(self.obj, Diffusion) else 1
                x, info = self._sample(self.obj, self.net, cond, seeds, self.sampler, ch_out)
                self.nfe = info['nfe']
                if self.target == 'occupancy_height':
                    occ, h = (x[:, :1] > 0.5).float(), x[:, 1:2]
                else:
                    h = x[:, :1]
            shape = (n, K, 1, 256, 256)
            yield ch, h.reshape(shape), (None if occ is None else occ.reshape(shape))


def pit_and_interval(h, raw, rng):
    """h [K,1,H,W] draws, raw [H,W] metres -> tie-randomised block PIT histogram (10 bins), q05-q95 coverage/width."""
    b = block_means(h[:, 0].double() * HEIGHT_SCALE_M)                  # [K,256]
    y = block_means(raw.double().clamp(0, HEIGHT_SCALE_M))
    lo, hi = (b < y).sum(0).float(), (b <= y).sum(0).float()
    u = torch.from_numpy(rng.random(y.shape[-1])).to(b.device)
    pit = (lo + u * (hi - lo + 1)) / (b.shape[0] + 1)
    hist = torch.histc(pit.float(), bins=10, min=0, max=1).tolist()
    q = torch.quantile(b, torch.tensor([0.05, 0.95], dtype=b.dtype, device=b.device), dim=0)
    cov = (y >= q[0]) & (y <= q[1])
    out = dict(pit_hist=hist, block_q05_q95_coverage=float(cov.double().mean()),
               block_q05_q95_width_m=float((q[1] - q[0]).mean()))
    out.update(split_interval(b, y, q, pit))
    return out


EMPTY_TOL_M = 0.5


def split_interval(b, y, q, pit):
    """Coverage split by ground-truth block type (because the pooled coverage
    is an artefact: 45% of ID blocks have truth block mean exactly 0, sampled block means are almost never exactly 0,
    so the truth falls just below q05 and those blocks count as missed).
      empty block : truth block mean == 0 (no building pixel in the 16x16 block)
      bldg block  : truth block mean  > 0
    block_q05_q95_coverage_bldg   inclusive [q05,q95] coverage on bldg blocks (nominal ~0.8 for K=16 empirical quantiles)
    block_q05_q95_width_bldg_m    mean interval width on bldg blocks
    block_cov_empty_tol05         empty blocks whose q05 <= 0.5 m (interval reaches 0 within the 0.5 m tolerance)
    block_empty_draw_frac         empty blocks: mean fraction of draws whose block mean < 0.5 m
    block_cov_tol05               all blocks: bldg blocks by the inclusive rule, empty blocks by the tolerance rule
    block_frac_empty              fraction of empty blocks in the scene
    pit_hist_bldg                 tie-randomised PIT histogram on bldg blocks only (empty-block PIT is degenerate)
    Fields are None when the scene has no block of that type; evaluation.aggregate skips None."""
    empty, bldg = y <= 0, y > 0
    cov_b = (y >= q[0]) & (y <= q[1])
    cov_e = q[0] <= EMPTY_TOL_M
    ne, nb = int(empty.sum()), int(bldg.sum())

    def frac(x, m, n):
        return float(x[m].double().mean()) if n else None
    return dict(block_q05_q95_coverage_bldg=frac(cov_b, bldg, nb),
                block_q05_q95_width_bldg_m=frac(q[1] - q[0], bldg, nb),
                block_cov_empty_tol05=frac(cov_e, empty, ne),
                block_empty_draw_frac=frac((b < EMPTY_TOL_M).double().mean(0), empty, ne),
                block_cov_tol05=float(torch.where(empty, cov_e, cov_b).double().mean()),
                block_frac_empty=ne / y.shape[-1],
                pit_hist_bldg=torch.histc(pit[bldg].float(), bins=10, min=0, max=1).tolist())


def spread(h, s):
    m = h.mean(0, keepdim=True)
    return (m + s * (h - m)).clamp(0, 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--stage1-run', help='factorized: the stage-1 (B) run; --run-dir is stage 2')
    ap.add_argument('--K', type=int, default=64)
    ap.add_argument('--splits', nargs='+', default=['id_test', 'ood_test'])
    ap.add_argument('--save-samples', nargs='*', default=[], help='splits whose draws are stored (float16)')
    ap.add_argument('--max-scenes', type=int)
    ap.add_argument('--scene-keys', nargs='+', help='test splits only: evaluate just these scenes (same per-scene sample '
                                                    'seeds as a full run, since seeds are keyed by scene index)')
    ap.add_argument('--reuse-from-tag', help='copy thresholds.json / calibration.json from evaluation/<tag> instead of '
                                             'recomputing them (they depend only on the checkpoint)')
    ap.add_argument('--no-compile', action='store_true')
    ap.add_argument('--tag', default='final')
    ap.add_argument('--sampler-steps', type=int, help='override the DDIM step count (tree T5(b)); default: config')
    ap.add_argument('--sampler-eta', type=float, help='override the DDIM eta (tree T5(b)); default: config')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    run = Path(a.run_dir)
    src = Source(run, dev, Path(a.stage1_run) if a.stage1_run else None, compile_net=not a.no_compile)
    cfg = src.cfg
    if a.sampler_steps is not None or a.sampler_eta is not None:
        if src.stage1:
            raise ValueError('sampler override is for single-stage models only')
        src.sampler = dict(src.sampler, **({'steps': a.sampler_steps} if a.sampler_steps is not None else {}),
                           **({'eta': a.sampler_eta} if a.sampler_eta is not None else {}))
        print('sampler override', src.sampler, flush=True)
    out = run / 'evaluation' / a.tag
    out.mkdir(parents=True, exist_ok=True)
    if a.reuse_from_tag:
        for fn in ('thresholds.json', 'calibration.json'):
            src_f = run / 'evaluation' / a.reuse_from_tag / fn
            if not (out / fn).exists():
                (out / fn).write_text(src_f.read_text())
    samples_B = src.target == 'occupancy_height' or src.stage1 is not None

    def split(name):
        g = GPUSplit(cfg['data']['cache_dir'], name, dev, cfg['condition_mode'], height_decode=cfg['data']['height_decode'],
                     density=cfg['data'].get('density'))
        n = len(g.data) if not a.max_scenes else min(a.max_scenes, len(g.data))
        items = cfg_items(cfg, n)
        if a.scene_keys and name in a.splits:
            want = set(a.scene_keys)
            items = items[[g.scene_keys[int(r[0])] in want for r in items]]
            if len(items) != len(want):
                raise KeyError(f'{name}: found {len(items)} of {len(want)} requested scenes')
        return g, items

    t0 = time.time()
    # 1. occupancy threshold on selection
    thr_path = out / 'thresholds.json'
    if not thr_path.exists():
        g, items = split('model_selection')
        counts = {t: [0, 0, 0] for t in TAUS}
        for ch, h, occ in src.draws(g, items, 16, SELECTION_SEED_BASE):
            for j, s in enumerate(ch[:, 0].tolist()):
                y = g.height_raw[s] > 0
                for t in TAUS:
                    pred = (h[j, :, 0] * HEIGHT_SCALE_M > t).float().mean(0) > 0.5
                    counts[t][0] += int((pred & y).sum()); counts[t][1] += int((pred & ~y).sum()); counts[t][2] += int((~pred & y).sum())
        f1 = {str(t): 2 * c[0] / max(2 * c[0] + c[1] + c[2], 1) for t, c in counts.items()}
        tau = float(max(TAUS, key=lambda t: (f1[str(t)], -t)))
        write_json(thr_path, dict(model=src.info, rule='max pooled F1 of P(h>tau)>0.5 on model_selection, K=16',
                                  f1_by_tau=f1, tau_m=tau, applies_to='height-only models; B-sampling models use their B draws'))
        print('tau', tau, f1, f'{time.time() - t0:.0f}s', flush=True)
    tau = json.loads(thr_path.read_text())['tau_m']
    # 2. calibration spread factor
    cal_path = out / 'calibration.json'
    if not cal_path.exists():
        g, items = split('calibration')
        tot = {s_: [] for s_ in SCALES}
        for ch, h, occ in src.draws(g, items, 16, EVAL_SEED_BASE):
            for j, s in enumerate(ch[:, 0].tolist()):
                for s_ in SCALES:
                    tot[s_].append(scene_metrics(spread(h[j], s_), g.height_raw[s], ks=(16,))[16]['crps_block_mean_m'])
        crps = {str(s_): float(np.mean(v)) for s_, v in tot.items()}
        s_best = float(min(SCALES, key=lambda s_: (crps[str(s_)], abs(s_ - 1))))
        write_json(cal_path, dict(model=src.info, rule='spread factor s minimising block CRPS@16 on calibration (314 scenes)',
                                  crps_by_scale=crps, scale=s_best, calibration_id=f'spread_s{s_best}'))
        print('calibration s', s_best, crps[str(s_best)], 'raw', crps['1.0'], f'{time.time() - t0:.0f}s', flush=True)
    cal = json.loads(cal_path.read_text())
    # 3. test splits
    ks = sorted(set(k for k in (1, 4, 5, 16, 64) if k <= a.K) | {a.K})
    for name in a.splits:
        g, items = split(name)
        rows, rng = [], np.random.default_rng(20260920)
        sdir = out / name
        sdir.mkdir(exist_ok=True)
        shards = []
        for ch, h, occ in src.draws(g, items, a.K, EVAL_SEED_BASE):
            if name in a.save_samples:
                (sdir / 'samples').mkdir(exist_ok=True)
                fn = f'samples/shard_{len(shards):05d}.npy'
                np.save(sdir / fn, h.half().cpu().numpy())
                shards.append(dict(file=fn, items=ch.tolist(), sha256=sha256_file(sdir / fn)))
            for j, s in enumerate(ch[:, 0].tolist()):
                raw = g.height_raw[s]
                rec = dict(scene_key=g.scene_keys[s], tx_ids=[int(ch[j, 1])], trajectory_ids=[int(ch[j, 2])], by_k={})
                for k in ks:
                    hk = h[j, :k]
                    m = scene_metrics(hk, raw, ks=(k,))[k]
                    mc = scene_metrics(spread(hk, cal['scale']), raw, ks=(k,))[k]
                    m.update({f'cal_{kk}': v for kk, v in mc.items() if kk in ('crps_block_mean_m', 'energy_block_m', 'pixel_mean_mae_m')})
                    ob = occ[j, :k] if occ is not None else (hk * HEIGHT_SCALE_M > tau).float()
                    m.update({f'occ_{kk}': v for kk, v in occupancy_metrics(ob, (raw > 0).float()).items()})
                    if k >= 16:
                        m.update(pit_and_interval(hk, raw, rng))
                    rec['by_k'][str(k)] = m
                rows.append(rec)
        with open(sdir / 'per_scene.jsonl', 'w') as f:
            for r in rows:
                for k in ks:
                    f.write(json.dumps(dict(schema_version='radio2map-eval-v1', recipe=src.info['recipe'],
                                            train_seed=src.info['train_seed'], checkpoint_sha256=src.info['checkpoint_sha256'],
                                            stage1=src.stage1[3] if src.stage1 else None, split=name, scene_key=r['scene_key'],
                                            tx_ids=r['tx_ids'], trajectory_ids=r['trajectory_ids'],
                                            condition_mode=cfg['condition_mode'],
                                            sample_seeds=f'{EVAL_SEED_BASE}+1000*scene_idx+k, k<{k}', K=k,
                                            sampler=src.sampler, total_nfe=src.nfe, use_ema=True, height_scale_m=HEIGHT_SCALE_M,
                                            height_decode=cfg['data']['height_decode'], calibration_id=cal['calibration_id'],
                                            occupancy_source='sampled B' if samples_B else f'P(h>{tau} m)',
                                            **r['by_k'][str(k)])) + '\n')
        per_k = {}
        for k in ks:
            rr = [dict(scene_key=r['scene_key'], metrics={str(k): {kk: v for kk, v in r['by_k'][str(k)].items()
                                                                  if not isinstance(v, list)}}) for r in rows]
            per_k[str(k)] = aggregate(rr, k)
            if k >= 16:
                per_k[str(k)]['pit_hist_total'] = np.sum([r['by_k'][str(k)]['pit_hist'] for r in rows], 0).tolist()
                per_k[str(k)]['pit_hist_bldg_total'] = np.sum([r['by_k'][str(k)]['pit_hist_bldg'] for r in rows], 0).tolist()
        write_json(sdir / 'summary.json', dict(model=src.info, stage1=src.stage1[3] if src.stage1 else None, split=name,
                                               K=a.K, nfe_per_draw=src.nfe, tau_m=tau, calibration=cal['calibration_id'],
                                               seconds=round(time.time() - t0, 1), by_k=per_k,
                                               samples=dict(saved=name in a.save_samples, dtype='float16',
                                                            axis_order='[n, K, 1, H, W]', shards=shards)))
        kk = str(a.K)
        print(name, json.dumps({f: round(per_k[kk][f], 4) for f in ('crps_block_mean_m', 'cal_crps_block_mean_m',
                                                                    'energy_block_m', 'pixel_mean_mae_m', 'occ_f1')}),
              f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
