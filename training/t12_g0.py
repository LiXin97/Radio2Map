"""T12 G0: VAE round-trip pre-gate (protocol: the T12 G0 protocol).

Stages:
  luts       (CPU, needs matplotlib)        -> reports/t12/g0_luts.npz (turbo/viridis LUTs, floor palette)
  run        (GPU node or CPU smoke)         -> <out>/g0_raw.json + <out>/g0_examples_<base>.npz
  summarize  (CPU)                           -> reports/T12_G0.{json,md} + figures

No training; encoders/decoders are frozen, fp32, posterior mean.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
ROOT = CODE.parent
sys.path.insert(0, str(CODE / 'scripts'))

PROTOCOL = CODE / 'reports' / 'T12_G0_PROTOCOL_2026-10-10.md'
LUTS = CODE / 'reports' / 't12' / 'g0_luts.npz'
SPLITS = CODE / 'artifacts' / 'prospective_splits.json'
DATASET = ROOT / 'dataset_v1'
SEED = 20261010
N_FLOORS = 31                                   # n = 0..30
FLOOR_M = np.floor(3.5 * np.arange(N_FLOORS))   # storage convention floor(3.5 n) (v1 and v2)
BLOCK = 16
GATE = dict(block_mae_m=0.10, iou=0.95, cond_median_db=1.0, cond_recall=0.9)

# key -> (local dir under --hf-root, diffusers class, input kind)
BASES = {
    'qwen_image': ('Qwen_Qwen-Image', 'AutoencoderKLQwenImage', 'video3'),
    'qwen_image_21': ('Qwen_Qwen-Image-2.1', 'AutoencoderKLQwenImage21', 'video4'),
    'flux2_klein': ('black-forest-labs_FLUX.2-klein-base-4B', 'AutoencoderKLFlux2', 'image'),
    'z_image': ('Tongyi-MAI_Z-Image', 'AutoencoderKL', 'image'),
}
ELIGIBLE_RES = {'qwen_image': (256, 512), 'qwen_image_21': (256, 512), 'flux2_klein': (256, 512), 'z_image': (512,)}
HEIGHT_ENCODINGS = ('H1', 'H2_turbo', 'H2_viridis', 'H3', 'H4', 'H5')
COND_WIDTHS = (1, 3, 5)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- luts
def make_luts():
    import matplotlib
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap
    v = np.linspace(0, 1, 1024)

    def lut1024(name):   # 256 anchors linearly interpolated -> 1024 distinct levels (protocol amendment 1)
        cm = colormaps[name]
        lin = LinearSegmentedColormap.from_list(name + '_1024', cm(np.linspace(0, 1, cm.N))[:, :3], N=1024)
        out = lin(v)[:, :3]
        assert len(np.unique(out.round(7), axis=0)) == 1024, name
        return out
    turbo, viridis = lut1024('turbo'), lut1024('viridis')
    grid = np.stack(np.meshgrid(*[np.arange(17) / 16] * 3, indexing='ij'), -1).reshape(-1, 3)
    chosen = [0]                                 # black first (index 0 of the lattice) -> n = 0
    dmin = np.linalg.norm(grid - grid[0], axis=1)
    for _ in range(N_FLOORS - 1):
        i = int(np.argmax(dmin))                 # ties -> lowest lattice index
        chosen.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(grid - grid[i], axis=1))
    palette = grid[chosen]
    pd = np.linalg.norm(palette[:, None] - palette[None], axis=-1)
    min_sep = float(pd[~np.eye(N_FLOORS, dtype=bool)].min())
    LUTS.parent.mkdir(parents=True, exist_ok=True)
    np.savez(LUTS, turbo=turbo.astype(np.float32), viridis=viridis.astype(np.float32),
             palette=palette.astype(np.float32), floor_m=FLOOR_M.astype(np.float32))
    print(json.dumps(dict(luts=str(LUTS), matplotlib=matplotlib.__version__, palette_min_sep=min_sep,
                          sha256=sha256(LUTS))))


# ----------------------------------------------------------------------------- data
def select_scenes(n):
    sel = json.loads(SPLITS.read_text())['model_selection']
    assert len(sel) == 637
    idx = np.random.default_rng(SEED).choice(len(sel), size=500, replace=False)
    return [sel[i] for i in idx][:n]


def load_tiles(scenes):
    from data import load_example
    h_raw, Y, M = [], [], []
    for s in scenes:
        raw = np.load(DATASET / s / 'heightMap.npy', allow_pickle=False).astype(np.float64)
        raw = raw + 256 * (raw < 0)              # int8 storage read as uint8
        x = load_example(str(DATASET), s, tx=1, trajectory=0, condition='power_mask', height_decode='int8_as_uint8')
        assert np.allclose(x['height'][0], np.clip(raw, 0, 100) / 100)
        h_raw.append(raw.astype(np.float32))
        Y.append(x['condition'][0].astype(np.float32))
        M.append(x['condition'][1] > 0.5)
    return np.stack(h_raw), np.stack(Y), np.stack(M)


# ----------------------------------------------------------------------------- colour codes (torch)
def nearest(rgb, table, chunk=1 << 18):
    """rgb [B,3,H,W], table [L,3] -> (index [B,H,W], distance [B,H,W]); exact fp32 argmin, first index on ties."""
    import torch
    b, _, h, w = rgb.shape
    flat = rgb.permute(0, 2, 3, 1).reshape(-1, 3)
    idx = torch.empty(flat.shape[0], dtype=torch.long, device=rgb.device)
    dist = torch.empty(flat.shape[0], dtype=rgb.dtype, device=rgb.device)
    for s in range(0, flat.shape[0], chunk):
        d = ((flat[s:s + chunk, None, :] - table[None]) ** 2).sum(-1)
        dist[s:s + chunk], idx[s:s + chunk] = d.min(1)
    return idx.view(b, h, w), dist.sqrt().view(b, h, w)


def edge_map(h):
    """h [B,1,H,W] metres -> occupied pixels with a 4-neighbour of different height."""
    import torch.nn.functional as F
    p = F.pad(h, (1, 1, 1, 1), mode='replicate')
    c = p[..., 1:-1, 1:-1]
    diff = ((p[..., :-2, 1:-1] != c) | (p[..., 2:, 1:-1] != c) | (p[..., 1:-1, :-2] != c) | (p[..., 1:-1, 2:] != c))
    return (diff & (h > 0.5)).float()


def floor_index(h_raw, floor_m):
    """h_raw [B,1,H,W] -> nearest n in floor(3.5 n), ties -> smaller n."""
    d = (h_raw - floor_m.view(1, -1, 1, 1)).abs()
    return d.argmin(1, keepdim=True)


def encode_height(code, h_raw, L):
    import torch
    hc = h_raw.clamp(0, 100)
    v = hc / 100
    if code == 'H1':
        return v.expand(-1, 3, -1, -1).clone()
    if code in ('H2_turbo', 'H2_viridis'):
        lut = L['turbo' if code == 'H2_turbo' else 'viridis']
        i = (v[:, 0] * (lut.shape[0] - 1)).round().long()
        return lut[i].permute(0, 3, 1, 2).contiguous()
    if code == 'H3':
        return torch.cat([v, torch.remainder(hc, 10) / 10, (hc > 0.5).float()], 1)
    if code == 'H4':
        return torch.cat([v, v, edge_map(hc)], 1)
    if code == 'H5':
        n = floor_index(h_raw, L['floor_m'])
        return L['palette'][n[:, 0]].permute(0, 3, 1, 2).contiguous()
    raise ValueError(code)


def decode_height(code, rgb, L):
    """rgb [B,3,H,W] in [0,1] -> (metres [B,1,H,W], floor index or None)."""
    import torch
    if code == 'H1':
        return (rgb.mean(1, keepdim=True) * 100).clamp(0, 100), None
    if code in ('H2_turbo', 'H2_viridis'):
        lut = L['turbo' if code == 'H2_turbo' else 'viridis']
        i, _ = nearest(rgb, lut)
        return (i.float() / (lut.shape[0] - 1) * 100)[:, None], None
    if code == 'H3':
        c, f = rgb[:, :1] * 100, rgb[:, 1:2] * 10
        h = (10 * torch.round((c - f) / 10) + f).clamp(0, 100)
        return torch.where(rgb[:, 2:3] < 0.5, torch.zeros_like(h), h), None
    if code == 'H4':
        return (rgb[:, :2].mean(1, keepdim=True) * 100).clamp(0, 100), None
    if code == 'H5':
        n, _ = nearest(rgb, L['palette'])
        return L['floor_m'][n][:, None].clamp(0, 100), n[:, None]
    raise ValueError(code)


def disk_offsets(r):
    offs = [(dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1) if 0 < dy * dy + dx * dx <= r * r]
    return sorted(offs, key=lambda o: (o[0] ** 2 + o[1] ** 2, o[0], o[1]))


def shift(x, dy, dx):
    """value at p+(dy,dx), zero outside. x [B,H,W]."""
    import torch
    out = torch.zeros_like(x)
    h, w = x.shape[-2:]
    ys, yd = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
    xs, xd = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
    out[..., yd, xd] = x[..., ys, xs]
    return out


def encode_condition(Y, M, width, L):
    """Y [B,H,W] in [0,1], M bool -> (rgb [B,3,H,W], drawn bool [B,H,W])."""
    import torch
    val, drawn = Y * M, M.clone()
    for dy, dx in disk_offsets((width - 1) // 2):
        cand = ~drawn & shift(M, dy, dx)
        val = torch.where(cand, shift(Y, dy, dx), val)
        drawn |= cand
    lut = L['turbo']
    i = (val * (lut.shape[0] - 1)).round().long()
    rgb = torch.where(drawn[..., None], lut[i], torch.ones(3, device=Y.device))
    return rgb.permute(0, 3, 1, 2).contiguous(), drawn


def decode_condition(rgb, L):
    import torch
    lut = L['turbo']
    i, d_lut = nearest(rgb, lut)
    d_bg = (rgb - 1).pow(2).sum(1).sqrt()
    return i.float() / (lut.shape[0] - 1), d_lut < d_bg


# ----------------------------------------------------------------------------- VAE
def load_vae(key, hf_root, device):
    import diffusers
    import torch
    d, cls, kind = BASES[key]
    vae = getattr(diffusers, cls).from_pretrained(str(Path(hf_root) / d), subfolder='vae', torch_dtype=torch.float32)
    return vae.to(device).eval(), kind


def roundtrip(vae, kind, x01):
    import torch
    x = x01 * 2 - 1
    if kind == 'video4':
        x = torch.cat([x, torch.ones_like(x[:, :1])], 1)    # opaque alpha
    if kind.startswith('video'):
        x = x.unsqueeze(2)
    z = vae.encode(x).latent_dist.mode()
    y = vae.decode(z).sample
    if kind.startswith('video'):
        y = y[:, :, 0]
    return ((y[:, :3].clamp(-1, 1) + 1) / 2).float()


# ----------------------------------------------------------------------------- run
def run(args):
    import torch
    import torch.nn.functional as F
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    z = np.load(LUTS)
    L = {k: torch.from_numpy(z[k]).to(dev) for k in z.files}
    scenes = select_scenes(args.n_tiles)
    t0 = time.time()
    h_raw_np, Y_np, M_np = load_tiles(scenes)
    print(f'loaded {len(scenes)} tiles in {time.time() - t0:.1f}s', flush=True)
    h_raw = torch.from_numpy(h_raw_np)[:, None]
    Y, M = torch.from_numpy(Y_np), torch.from_numpy(M_np)
    occ_frac = (h_raw_np > 0.5).mean((1, 2))
    order = np.argsort(occ_frac, kind='stable')
    ex = [int(order[0]), int(order[len(order) // 2]), int(order[-1])]   # ranks 0, 250, 499 for n=500

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = dict(meta=dict(protocol=str(PROTOCOL), protocol_sha256=sha256(PROTOCOL), script_sha256=sha256(__file__),
                         luts_sha256=sha256(LUTS), scenes=scenes, example_tiles=ex, device=str(dev),
                         torch=torch.__version__, started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())),
               results={})
    try:
        import diffusers
        raw['meta']['diffusers'] = diffusers.__version__
    except ImportError:
        pass
    if dev.type == 'cuda':
        raw['meta']['gpu'] = torch.cuda.get_device_name(dev)

    for base in args.bases:
        vae, kind = (None, None) if base == 'identity' else load_vae(base, args.hf_root, dev)
        if dev.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(dev)
        res_list = (256,) if base == 'identity' else [r for r in args.res if r in (256, 512)]
        examples = {}
        for res in res_list:
            for code in HEIGHT_ENCODINGS + tuple(f'C{w}' for w in COND_WIDTHS):
                t1 = time.time()
                rec = dict(block_mae=[], iou=[], pixel_mae=[], floor_exact=[], floor_exact_bldg=[],
                           err_db=[], recall_num=0, recall_den=0, fp_num=0, fp_den=0)
                for s in range(0, len(scenes), args.batch):
                    sl = slice(s, s + args.batch)
                    hr = h_raw[sl].to(dev)
                    if code.startswith('H'):
                        img = encode_height(code, hr, L)
                    else:
                        img, drawn = encode_condition(Y[sl].to(dev), M[sl].to(dev), int(code[1:]), L)
                    with torch.no_grad():
                        if vae is None:
                            outimg = img
                        else:
                            xin = F.interpolate(img, scale_factor=2, mode='nearest') if res == 512 else img
                            outimg = roundtrip(vae, kind, xin)
                            if res == 512:
                                outimg = F.avg_pool2d(outimg, 2)
                    if code.startswith('H'):
                        hc = hr.clamp(0, 100)
                        hp, n_dec = decode_height(code, outimg, L)
                        bm = (F.avg_pool2d(hp.double(), BLOCK) - F.avg_pool2d(hc.double(), BLOCK)).abs().mean((1, 2, 3))
                        pt, gt = hp > 0.5, hc > 0.5
                        inter = (pt & gt).sum((1, 2, 3)).double()
                        union = (pt | gt).sum((1, 2, 3)).double()
                        iou = torch.where(union > 0, inter / union.clamp(min=1), torch.ones_like(union))
                        rec['block_mae'] += bm.tolist()
                        rec['iou'] += iou.tolist()
                        rec['pixel_mae'] += (hp.double() - hc.double()).abs().mean((1, 2, 3)).tolist()
                        if n_dec is not None:
                            n_true = floor_index(hr, L['floor_m'])
                            rec['floor_exact'] += (n_dec == n_true).double().mean((1, 2, 3)).tolist()
                            b = (n_true > 0)
                            rec['floor_exact_bldg'] += (((n_dec == n_true) & b).sum((1, 2, 3)).double()
                                                        / b.sum((1, 2, 3)).clamp(min=1).double()).tolist()
                        dec_show = hp
                    else:
                        yd, is_route = decode_condition(outimg, L)
                        m, yt = M[sl].to(dev), Y[sl].to(dev)
                        hit = m & is_route
                        rec['err_db'] += ((yd - yt).abs()[hit] * 50).tolist()
                        rec['recall_num'] += int(hit.sum())
                        rec['recall_den'] += int(m.sum())
                        rec['fp_num'] += int((~drawn & is_route).sum())
                        rec['fp_den'] += int((~drawn).sum())
                        dec_show = torch.where(is_route, yd, torch.full_like(yd, -1))[:, None]
                    for j in ex:
                        if s <= j < s + args.batch:
                            k = j - s
                            examples[f'{res}/{code}/{j}'] = np.concatenate(
                                [img[k].cpu().numpy(), outimg[k].cpu().numpy(), dec_show[k].float().cpu().numpy()]
                            ).astype(np.float16)
                e = np.asarray(rec.pop('err_db'))
                if code.startswith('C'):
                    rec['err_db_median'] = float(np.median(e)) if e.size else None
                    rec['err_db_p90'] = float(np.percentile(e, 90)) if e.size else None
                    rec['err_db_mean'] = float(e.mean()) if e.size else None
                    rec['err_db_hist'] = np.histogram(np.clip(e, 0, 50), bins=50, range=(0, 50))[0].tolist()
                rec['seconds'] = time.time() - t1
                if dev.type == 'cuda':
                    rec['peak_mem_gb'] = torch.cuda.max_memory_allocated(dev) / 1e9
                raw['results'].setdefault(base, {}).setdefault(str(res), {})[code] = rec
                msg = (f"block_mae={np.mean(rec['block_mae']):.4f} iou={np.mean(rec['iou']):.4f}" if code.startswith('H')
                       else f"med={rec['err_db_median']} rec={rec['recall_num'] / max(rec['recall_den'], 1):.3f}")
                print(f'{base} {res} {code} {msg} ({rec["seconds"]:.1f}s)', flush=True)
                (out / 'g0_raw.json').write_text(json.dumps(raw))
        np.savez_compressed(out / f'g0_examples_{base}.npz', **examples)
        del vae
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
    raw['meta']['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    (out / 'g0_raw.json').write_text(json.dumps(raw))
    print('done', out / 'g0_raw.json', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=['luts', 'run'])
    ap.add_argument('--bases', nargs='+', default=['identity'] + list(BASES))
    ap.add_argument('--res', nargs='+', type=int, default=[256, 512])
    ap.add_argument('--n-tiles', type=int, default=500)
    ap.add_argument('--batch', type=int, default=20)
    ap.add_argument('--hf-root', default=os.environ.get('T12_HF_ROOT', ''))
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    if args.stage == 'luts':
        make_luts()
    else:
        run(args)


if __name__ == '__main__':
    main()
