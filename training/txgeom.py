"""Transmitter-aware condition features, computed on the device per batch (method specification, sec. 1).

Inputs are only the observation (Y, M) and the TX positions: never the dense RSSI off the mask, never the heights.
Per TX t (pixel = 1 m; positions in (row, col) pixel coordinates, TX = centre of its 2x2 block, x.5 values):
  D_t(x)  = log10(1 + |x - p_t|) / log10(1 + 256*sqrt(2))                       dense distance map in [0, 1]
  P_r     = observed RSSI in dBm after the protocol clip [-120, -70]
  d_r     = max(|r - p_t|, 1)
  P0_t    = 95% quantile (linear interpolation, torch.quantile) of P_r + 20 log10 d_r over the observed pixels r
  e_r     = max(0, P0_t - 20 log10 d_r - P_r) / 50                              excess loss (lower bound if censored)
  c_r     = 1[P_r <= -120]                                                       censored: at the receiver floor
  rays    : segment p_t -> r sampled at n = ceil(|r - p_t| / 0.5) + 1 equally spaced points, each rounded to the pixel
            floor(z + 0.5) (clamped to the grid), consecutive duplicates removed (a rounded straight line never
            re-enters a pixel it left, so this equals per-ray de-duplication)
  N_t(x)  = number of rays through x;  input channel log(1 + N_t) / log(1 + N_REF), N_REF a fixed global constant
  BP_t(x) = sum of e_r over rays through x / max(1, N_t(x))
  BPc_t(x)= sum of c_r over rays through x / max(1, N_t(x))
backproject_ref is a plain NumPy loop implementation of the same definition; tests/test_txgeom.py checks the two agree.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch

from common import CODE_DIR, POWER_HIGH_DBM, POWER_LOW_DBM, sha256_json

POWER_RANGE = float(POWER_HIGH_DBM - POWER_LOW_DBM)          # 50 dB
LOG_DMAX = math.log10(1 + 256 * math.sqrt(2))
STEP = 0.5
# Ray-coverage normaliser, a fixed global constant (per-map max normalisation would erase the
# absolute amount of evidence, which differs with trajectory length and TX count): N_REF = 99% quantile of N over all
# pixels of training-tile maps (main-table index, density 1.0), computed once by `python3 txgeom.py --n-ref`.
N_REF = 123.0    # 2048 items, 99% quantile 123 (50%: 2, 90%: 29, 99.9%: 397; 39% of pixels 0; per-map max ~6600)
Q = 0.95
FLOOR_EPS = 0.5 / POWER_RANGE                                 # stored value 0 (= -120 dBm) after /50


def distance_maps(txpos, H=256, W=256):
    """txpos [B,T,2] (row, col) -> [B,T,H,W]."""
    yy = torch.arange(H, device=txpos.device, dtype=torch.float32).view(1, 1, H, 1)
    xx = torch.arange(W, device=txpos.device, dtype=torch.float32).view(1, 1, 1, W)
    d = torch.sqrt((yy - txpos[..., 0, None, None]) ** 2 + (xx - txpos[..., 1, None, None]) ** 2)
    return torch.log10(1 + d) / LOG_DMAX


def backproject(power, mask, txpos, chunk=16, raw_counts=False):
    """power [B,T,H,W] normalised RSSI ([0,1], read only where mask==1), mask [B,H,W] {0,1}, txpos [B,T,2]
    -> (BP, BPc, Nn), each [B,T,H,W] float32; Nn = log(1 + N) / log(1 + N_REF) (raw N if raw_counts)."""
    B, T, H, W = power.shape
    dev = power.device
    out = torch.zeros(3, B, T, H * W, device=dev)
    for b0 in range(0, B, chunk):
        b1 = min(B, b0 + chunk)
        nz = torch.nonzero(mask[b0:b1] > 0.5)                      # [R0, 3] (b, y, x)
        if len(nz) == 0:
            continue
        bb, ry, rx = nz[:, 0], nz[:, 1], nz[:, 2]
        # one ray per (observed pixel, TX)
        R0 = len(nz)
        t = torch.arange(T, device=dev).repeat_interleave(R0)
        bb, ry, rx = bb.repeat(T), ry.repeat(T), rx.repeat(T)
        g = bb * T + t                                              # group id within the chunk
        pos = txpos[b0:b1][bb, t]                                   # [R,2]
        dy, dx = ry.float() - pos[:, 0], rx.float() - pos[:, 1]
        dist = torch.sqrt(dy * dy + dx * dx)
        pw = power[b0:b1][bb, t, ry, rx]
        p_dbm = pw * POWER_RANGE + POWER_LOW_DBM
        fs = 20 * torch.log10(dist.clamp_min(1.0))
        v = p_dbm + fs
        # segmented 95% quantile with torch.quantile's linear interpolation
        G = (b1 - b0) * T
        order = torch.argsort(g.double() * 1e4 + (v.double() + 1000.0))
        vs, gs = v[order], g[order]
        cnt = torch.bincount(gs, minlength=G)
        start = torch.cumsum(cnt, 0) - cnt
        posq = Q * (cnt - 1).clamp_min(0).double()
        lo = posq.floor().long()
        hi = posq.ceil().long()
        frac = (posq - lo.double()).float()
        has = cnt > 0
        idx_lo = (start + lo).clamp(max=len(vs) - 1)
        idx_hi = (start + hi).clamp(max=len(vs) - 1)
        p0 = torch.where(has, vs[idx_lo] + frac * (vs[idx_hi] - vs[idx_lo]), torch.zeros_like(frac))
        e = (p0[g] - fs - p_dbm).clamp_min(0) / POWER_RANGE
        c = (pw <= FLOOR_EPS).float()
        # rasterise rays
        n = torch.ceil(dist / STEP).long() + 1
        ray = torch.repeat_interleave(torch.arange(len(n), device=dev), n)
        first = torch.cumsum(n, 0) - n
        k = torch.arange(len(ray), device=dev) - first[ray]
        s = k.float() / (n[ray] - 1).clamp_min(1).float()
        py = torch.floor(pos[ray, 0] + s * dy[ray] + 0.5).long().clamp(0, H - 1)
        px = torch.floor(pos[ray, 1] + s * dx[ray] + 0.5).long().clamp(0, W - 1)
        pix = py * W + px
        keep = torch.ones_like(pix, dtype=torch.bool)
        keep[1:] = (pix[1:] != pix[:-1]) | (ray[1:] != ray[:-1])
        ray, pix = ray[keep], pix[keep]
        flat = (g[ray] + b0 * T) * (H * W) + pix
        o = out.view(3, -1)
        o[0].index_add_(0, flat, torch.ones_like(pix, dtype=torch.float32))
        o[1].index_add_(0, flat, e[ray])
        o[2].index_add_(0, flat, c[ray])
    N, Se, Sc = out[0], out[1], out[2]
    den = N.clamp_min(1.0)
    Nn = N if raw_counts else torch.log1p(N) / math.log1p(N_REF)
    return (Se / den).view(B, T, H, W), (Sc / den).view(B, T, H, W), Nn.view(B, T, H, W)


def backproject_ref(power, mask, txpos):
    """NumPy reference for one sample: power [T,H,W], mask [H,W], txpos [T,2] -> (BP, BPc, Nn) [T,H,W].
    Ray geometry is evaluated in float32 in the same operation order as backproject (CPU torch agrees exactly on N;
    on CUDA, fused multiply-add can move a point that lies exactly on a pixel boundary)."""
    f32 = np.float32
    T, H, W = power.shape
    obs = np.argwhere(mask > 0.5)
    BP, BPc, Nn = (np.zeros((T, H, W)) for _ in range(3))
    for t in range(T):
        N, Se, Sc = np.zeros((H, W)), np.zeros((H, W)), np.zeros((H, W))
        if len(obs):
            py0, px0 = f32(txpos[t, 0]), f32(txpos[t, 1])
            dy = obs[:, 0].astype(f32) - py0
            dx = obs[:, 1].astype(f32) - px0
            d = np.sqrt(dy * dy + dx * dx)
            pw = power[t, obs[:, 0], obs[:, 1]].astype(np.float64)
            p = pw * POWER_RANGE + POWER_LOW_DBM
            fs = 20 * np.log10(np.maximum(d.astype(np.float64), 1.0))
            p0 = np.quantile(p + fs, Q)
            e = np.maximum(0, p0 - fs - p) / POWER_RANGE
            c = (pw <= FLOOR_EPS).astype(np.float64)
            for j in range(len(obs)):
                n = int(np.ceil(d[j] / f32(STEP))) + 1
                seen = set()
                for kk in range(n):
                    s = f32(kk) / f32(max(n - 1, 1))
                    yy = min(max(int(np.floor(py0 + s * dy[j] + f32(0.5))), 0), H - 1)
                    xx = min(max(int(np.floor(px0 + s * dx[j] + f32(0.5))), 0), W - 1)
                    seen.add((yy, xx))
                for yy, xx in seen:
                    N[yy, xx] += 1
                    Se[yy, xx] += e[j]
                    Sc[yy, xx] += c[j]
        BP[t], BPc[t] = Se / np.maximum(N, 1), Sc / np.maximum(N, 1)
        Nn[t] = np.log1p(N) / np.log1p(N_REF)
    return BP, BPc, Nn


def tx_features(power, mask, txpos, mode):
    """Condition for the P4 modes. power [B,T,H,W] normalised, mask [B,H,W], txpos [B,T,2].
    tx_a0      : [Y_t, D_t]_t, M
    tx_a1      : [Y_t, D_t, BP_t, BPc_t, N_t]_t, M
    tx_a0_mask : [0, D_t, N_t]_t, M          (no RSSI: power must be all zeros and is not read)"""
    m = mask.unsqueeze(1)                                            # [B,1,H,W]
    D = distance_maps(txpos, *mask.shape[-2:])
    if mode == 'tx_a0':
        groups = [power * m, D]
    elif mode == 'tx_a1':
        BP, BPc, Nn = backproject(power, mask, txpos)
        groups = [power * m, D, BP, BPc, Nn]
    elif mode == 'tx_a0_mask':
        _, _, Nn = backproject(torch.zeros_like(D), mask, txpos)
        groups = [torch.zeros_like(D), D, Nn]
    else:
        raise ValueError(mode)
    B, T = D.shape[:2]
    per_tx = torch.stack(groups, 2).reshape(B, T * len(groups), *D.shape[-2:])   # t-major: [Y_1, D_1, ..., Y_2, ...]
    return torch.cat([per_tx, m], 1)


TX_MODES = dict(tx_a0=2, tx_a1=5, tx_a0_mask=3)                       # channels per TX (+1 shared mask)


def d4_apply(x, k):
    """x [...,H,W]; k in 0..7: rotate by 90*(k%4) degrees, then transpose-free flip of the last axis if k >= 4."""
    x = torch.rot90(x, k % 4, dims=(-2, -1))
    return torch.flip(x, dims=(-1,)) if k >= 4 else x


def d4_batch(batch, ks):
    """P4 recipe C: per-sample dihedral transform of every spatial tensor in the batch (condition incl. the TX feature
    maps, height, occupancy, observation mask). Distance and ray maps are equivariant, so transforming the computed
    maps equals recomputing them from transformed inputs up to the rounding of points that lie exactly on a pixel
    boundary. ks: int tensor [B] of transform ids."""
    out = dict(batch)
    for key, v in batch.items():
        if isinstance(v, torch.Tensor) and v.ndim == 4 and v.shape[-1] == v.shape[-2]:
            y = v.clone()
            for k in range(1, 8):
                sel = (ks == k).nonzero().flatten()
                if len(sel):
                    y[sel] = d4_apply(v[sel], k)
            out[key] = y
    return out


def load_txpos(split, scene_keys, txpos_dir=None):
    """[N, max_tx_id + 1, 2] float32 table (NaN for absent ids) from artifacts/txpos_v1 (build_txpos.py), checked
    against the caller's scene order by hash so that row i is scene_keys[i]."""
    tdir = Path(txpos_dir) if txpos_dir else CODE_DIR / 'artifacts' / 'txpos_v1'
    tm = json.loads((tdir / 'meta.json').read_text())['splits'][split]
    if tm['scene_keys_sha256'] != sha256_json(list(scene_keys)):
        raise ValueError(f'txpos table {tdir} does not match the scene order of split {split}')
    arr = np.load(tdir / f'{split}_txpos.npy')
    table = np.full((len(arr), max(tm['tx_ids']) + 1, 2), np.nan, dtype=np.float32)
    table[:, tm['tx_ids']] = arr
    return torch.from_numpy(table)


def _n_ref_main():
    """Compute N_REF: 2048 random training items of the main-table index (cache v1, density 1.0), TX of the item."""
    import sys
    from datasets import GPUSplit, expand_items  # noqa: F401
    g = GPUSplit('/tmp/r2m_cache/v1', 'train', 'cuda', 'tx_a0_mask')
    n = len(g.data)
    pairs = np.asarray(g.data.index_pairs)
    rng = np.random.default_rng(20261006)
    sc = rng.integers(0, n, 2048)
    pr = pairs[rng.integers(0, len(pairs), 2048)]
    items = torch.as_tensor(np.stack([sc, pr[:, 0], pr[:, 1]], 1)).cuda()
    vals, mx = [], []
    for i in range(0, len(items), 64):
        it = items[i:i + 64]
        b = g.batch(it)
        txp = g.txpos[it[:, 0:1], it[:, 1:2]]
        _, _, N = backproject(torch.zeros(len(it), 1, 256, 256, device='cuda'), b['observation_mask'][:, 0], txp,
                              raw_counts=True)
        vals.append(N.flatten().float().cpu())
        mx.append(N.flatten(1).amax(1).cpu())
    v = torch.cat(vals)
    q = {str(x): float(torch.quantile(v[torch.randperm(len(v))[:16_000_000]], x)) for x in (0.5, 0.9, 0.95, 0.99, 0.999)}
    print(json.dumps(dict(items=len(items), frac_zero=float((v == 0).float().mean()), quantiles_all_pixels=q,
                          per_map_max_median=float(torch.cat(mx).median()))), file=sys.stdout, flush=True)


if __name__ == '__main__':
    import sys
    if '--n-ref' in sys.argv:
        _n_ref_main()
