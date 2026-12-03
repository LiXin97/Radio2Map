"""Draw generation and per-scene scoring shared by selection (train.py) and evaluate.py.

Draw seeds are a pure function of (base, scene index in split, draw index k):
    seed = base + 1000 * scene_idx + k          (k < 1000)
so every model, checkpoint and selection event sees identical initial noise, and
draw prefixes (first k of K) are nested by construction.
"""
import time

import torch

from datasets import POWER_RANGE, item_tx_ids
from diffusion import Diffusion, sample_noise
from metrics_torch import field_metrics, scene_metrics

SELECTION_SEED_BASE = 100_000_000
EVAL_SEED_BASE = 200_000_000


def draw_seed(base, scene_idx, k):
    if k >= 1000:
        raise ValueError('k must be < 1000')
    return int(base) + 1000 * int(scene_idx) + int(k)


@torch.no_grad()
def generate_draws(net, diffusion, gsplit, items, K, seed_base, sampler, rows_per_batch=512,
                   precision='bf16', out_channels=1, on_chunk=None, compose_fn=None):
    """Yield (row_items [n,3] cpu, draws [n,K,C,H,W] float32 on device, sampler info) per chunk.

    items: int64 [n,3] (scene, tx, traj). One chunk holds rows_per_batch // K conditions.
    """
    per = max(1, rows_per_batch // K)
    dtype = torch.bfloat16 if precision == 'bf16' else torch.float32
    net.eval()
    for start in range(0, len(items), per):
        chunk = torch.as_tensor(items[start:start + per])
        batch = gsplit.batch(chunk)
        cond = (batch['condition'] if compose_fn is None else compose_fn(batch)).repeat_interleave(K, dim=0)
        seeds = [draw_seed(seed_base, int(s), k) for s in chunk[:, 0].tolist() for k in range(K)]
        noise = sample_noise((len(seeds), out_channels, *cond.shape[-2:]), seeds, cond.device)
        with torch.autocast('cuda', dtype=dtype, enabled=(precision == 'bf16' and cond.is_cuda)):
            if isinstance(diffusion, Diffusion):
                x0, info = diffusion.ddim_sample(net, cond, noise, steps=sampler['steps'], eta=sampler['eta'],
                                                 convention=sampler['convention'])
            else:   # other families (families.py) share the draw/seed machinery
                x0, info = diffusion.sample(net, cond, noise, sampler)
        draws = x0.view(len(chunk), K, *x0.shape[1:])
        info['draw_seed_rule'] = f'{seed_base} + 1000*scene_idx + k'
        yield chunk, draws, info


@torch.no_grad()
def score_items(net, diffusion, gsplit, items, K, seed_base, sampler, ks=None, rows_per_batch=512,
                precision='bf16', keep_draws=None, out_channels=1, compose_fn=None, score_channel=0,
                score_kind='height'):
    """Score every item; returns (per-item rows, sampler info, seconds).

    keep_draws: optional callable(chunk_items, draws) for saving samples.
    """
    ks = tuple(ks or (K,))
    rows, info, t0 = [], None, time.time()
    raw_all = getattr(gsplit, 'height_raw', None)       # NYUSplit (S3b) has none; its 'depth' path does not use it
    for chunk, draws, info in generate_draws(net, diffusion, gsplit, items, K, seed_base, sampler,
                                             rows_per_batch=rows_per_batch, precision=precision,
                                             out_channels=out_channels, compose_fn=compose_fn):
        if keep_draws is not None:
            keep_draws(chunk, draws)
        # S3a: target = dense RSSI of the item's TX; S3b: NYU depth (same fixed per-frame points as the draws)
        tb = gsplit.batch(chunk) if score_kind in ('rssi', 'depth') else None
        for j, (s, tx, tr) in enumerate(chunk[:, :3].tolist()):
            if score_kind == 'height':
                m = scene_metrics(draws[j, :, score_channel:score_channel + 1], raw_all[s], ks=ks)
            elif score_kind == 'rssi':
                m = field_metrics(draws[j, :, score_channel:score_channel + 1], tb['power'][j, 0],
                                  tb['observation_mask'][j, 0], ks=ks, scale=POWER_RANGE, unit='db')
            elif score_kind == 'depth':
                m = field_metrics(draws[j, :, score_channel:score_channel + 1], tb['height'][j, 0],
                                  tb['observation_mask'][j, 0], ks=ks, scale=gsplit.scale, unit='m',
                                  block=gsplit.metric_block)
            else:   # occupancy target: threshold draws at 0.5 (declared), score vs GT B
                from structured import occupancy_metrics
                occ = (draws[j, :, score_channel:score_channel + 1] > 0.5).float()
                m = {k: occupancy_metrics(occ[:k], (raw_all[s] > 0).float()) for k in ks}
            rows.append(dict(scene_idx=s, scene_key=gsplit.scene_keys[s], tx_ids=item_tx_ids(chunk[j]), trajectory_ids=[tr],
                             metrics={str(k): v for k, v in m.items()}))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return rows, info, time.time() - t0


def aggregate(rows, k):
    """Condition rows -> scene means (within-scene aggregation) -> equal-weight scene mean, per city too."""
    by_scene = {}
    for r in rows:
        by_scene.setdefault(r['scene_key'], []).append(r['metrics'][str(k)])
    fields = list(next(iter(by_scene.values()))[0].keys())

    def mean(xs):
        xs = [x for x in xs if x is not None]      # stratified fields are None when a stratum is empty
        return sum(xs) / len(xs) if xs else None
    scene_vals = {s: {f: mean([v[f] for v in vs]) for f in fields} for s, vs in by_scene.items()}
    out = {f: mean([v[f] for v in scene_vals.values()]) for f in fields}
    cities = {}
    for s, v in scene_vals.items():
        cities.setdefault(s.split('/')[0], []).append(v)
    out['per_city'] = {c: {f: mean([x[f] for x in vs]) for f in fields} | {'n_scenes': len(vs)}
                       for c, vs in sorted(cities.items())}
    out['n_scenes'] = len(scene_vals)
    out['n_conditions'] = len(rows)
    return out
