"""Torch versions of scripts/metrics.py (same conventions, tested equal).

Inputs are samples [K,1,256,256] and target [1,256,256] in normalised height
units; outputs are in metres (x HEIGHT_SCALE_M, applied exactly once).
"""
import torch
import torch.nn.functional as F

from common import HEIGHT_SCALE_M

BLOCK = 16


def block_means(x, block=BLOCK):
    """[...,H,W] -> [..., (H/b)*(W/b)] means over the fixed non-overlapping grid (row-major)."""
    lead = x.shape[:-2]
    y = F.avg_pool2d(x.reshape(-1, 1, *x.shape[-2:]).double(), block)
    return y.reshape(*lead, -1)


def empirical_crps(samples, target, fair=False):
    """samples [K,...], target [...]; K^2 denominator unless fair=True (K(K-1))."""
    x = samples.double()
    k = x.shape[0]
    first = (x - target.double()).abs().mean(0)
    coeff = (2 * torch.arange(1, k + 1, device=x.device, dtype=torch.float64) - k - 1).view(k, *([1] * (x.ndim - 1)))
    half_pairs = (torch.sort(x, dim=0).values * coeff).sum(0)
    return first - half_pairs / (k * (k - 1) if fair else k * k)


def energy_score(samples, target):
    """samples [K,D], target [D]; normalised by sqrt(D)."""
    x = samples.double()
    norm = x.shape[1] ** 0.5
    first = torch.linalg.vector_norm(x - target.double(), dim=1).mean() / norm
    pair = torch.cdist(x, x, compute_mode='donot_use_mm_for_euclid_dist').mean() / norm
    return first - pair / 2


def field_metrics(samples, target, observed, ks=(16,), scale=1.0, unit='db', block=BLOCK):
    """Metrics for a dense-field target (S3a radio maps).

    samples: [K,1,H,W] normalised draws (sampler output, clipped); target: [H,W] normalised, 0 = floor;
    observed: [H,W] observation mask M. Values are reported x scale (dB for RSSI/50 with scale=50).
    Main: block CRPS over the whole map. Leak check: every block re-averaged over its unobserved pixels only
    (blocks without unobserved pixels dropped). Floor pixels (target == 0) are reported separately.
    With scale=100, unit='m' and a height target the first four fields equal scene_metrics.
    block: block side in pixels (16 on 256x256 maps; S3b uses 8 on 128x128, the same 256 blocks per image).
    """
    y = target.double().reshape(samples.shape[-2:]) * scale
    obs = observed.reshape(y.shape) > 0
    unobs = (~obs).double()
    floor = y <= 0
    y_block = block_means(y, block)
    w = block_means(unobs, block)                               # unobserved share per block
    keep = w > 0
    y_ub = block_means(y * unobs, block)[keep] / w[keep]
    out = {}
    for k in ks:
        s = samples[:k, 0].double() * scale
        b = block_means(s, block)
        ub = block_means(s * unobs, block)[:, keep] / w[keep]
        err = (s.mean(0) - y).abs()

        def mae(sel):
            return float(err[sel].mean()) if bool(sel.any()) else None
        out[k] = {f'crps_block_mean_{unit}': float(empirical_crps(b, y_block).mean()),
                  f'energy_block_{unit}': float(energy_score(b, y_block)),
                  f'pixel_mean_mae_{unit}': float(err.mean()),
                  f'block_mean_mae_{unit}': float((b.mean(0) - y_block).abs().mean()),
                  f'crps_block_unobs_{unit}': float(empirical_crps(ub, y_ub).mean()) if bool(keep.any()) else None,
                  f'pixel_mean_mae_unobs_{unit}': mae(~obs),
                  f'pixel_mean_mae_obs_{unit}': mae(obs),
                  f'pixel_mean_mae_floor_{unit}': mae(floor),
                  f'pixel_mean_mae_above_{unit}': mae(~floor),
                  'floor_fraction': float(floor.double().mean()),
                  'observed_fraction': float(obs.double().mean()),
                  'unobserved_blocks': int(keep.sum())}
    return out


def scene_metrics(samples, target_raw_height_m, ks=(16,)):
    """Metrics for one scene/condition.

    samples: [K,1,H,W] normalised heights (model output after clipping)
    target_raw_height_m: [H,W] raw heights in metres; the target is clip(raw,0,100)
    For each k in ks the first k draws (pre-declared nested prefix) are scored.
    """
    target_m = target_raw_height_m.double().clamp(0, HEIGHT_SCALE_M)
    y_block = block_means(target_m)
    building = target_raw_height_m > 0
    n_b = int(building.sum())
    n_g = building.numel() - n_b
    out = {}
    for k in ks:
        s = samples[:k, 0].double() * HEIGHT_SCALE_M          # [k,H,W] metres
        b = block_means(s)                                   # [k,256]
        err = (s.mean(0) - target_m).abs()
        out[k] = dict(crps_block_mean_m=float(empirical_crps(b, y_block).mean()),
                      energy_block_m=float(energy_score(b, y_block)),
                      pixel_mean_mae_m=float(err.mean()),
                      block_mean_mae_m=float((b.mean(0) - y_block).abs().mean()),
                      # GT-stratified diagnostics (never used for rank/calibration claims)
                      pixel_mean_mae_ground_m=float(err[~building].mean()) if n_g else None,
                      pixel_mean_mae_building_m=float(err[building].mean()) if n_b else None,
                      error_share_ground=float(err[~building].sum() / err.sum().clamp(min=1e-12)),
                      building_fraction=n_b / building.numel())
    return out
