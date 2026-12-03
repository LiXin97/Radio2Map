"""T12 ablations on the edit path (sections B and C of the T12 ablation amendment).

Imports the locked t12_edit.py and only adds options; t12_edit.py itself is never changed, so the main runs keep
resuming from the locked code. With the default options every code path is t12_edit's own (`selftest` checks it).

  render.height_code   how a height map becomes an image (inverse target, forward input, decoding of inverse samples):
                         turbo    main runs (t12_edit.height_rgb / rgb_height, untouched)
                         gray     G0 H1: RGB = (v, v, v); decoding: channel mean
                         viridis  G0 H2_viridis: the 1024-level viridis LUT, nearest entry
                         h3       G0 H3 on 0-h_max: R = v, G = (h mod 10) / 10, B = 1[h > 0.5]
                       v = clip(h, 0, h_max) / h_max ('linear') or its square root ('sqrt'), as in the main runs.  -> R1
  ablation.train_fraction, ablation.subset_seed
                       per direction: scene keys sorted, numpy default_rng(subset_seed).permutation(n), first
                       ceil(fraction * n) scenes kept (so 1 % is a subset of 10 %); selection / test sets unchanged. -> R5, R6
  lora rank / alpha, directions, total: plain config values.                                                    -> R2, R3, R7

  t12_edit_abl.py config --arm R1 --height-code gray --h-map sqrt            # writes configs/t12_edit/v2abl/R1.json
  t12_edit_abl.py config --arm R5 --train-fraction 0.1 --h-map sqrt
  t12_edit_abl.py config --arm R2 --rank 16 --h-map sqrt
  t12_edit_abl.py config --arm R7_inv --directions inverse --h-map sqrt      # total defaults: joint 160000, one direction 80000
  t12_edit_abl.py latents | loadcheck | train ...                             # same arguments as t12_edit.py
  t12_edit_abl.py selftest                                                    # CPU, no data
Every v2 process needs R2M_DATA_VERSION=v2 in the environment before start (t12_edit.check_data_env).
"""
import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t12_edit as E  # noqa: E402  (locked; imported only)

AMENDMENT = E.T.CODE / 'reports' / 't12' / 'T12_ABLATION_AMENDMENT_2026-10-12.md'
CODES = ('turbo', 'gray', 'viridis', 'h3')
SUBSET_SEED = 20261012
_ORIG_ENC, _ORIG_DEC = E.height_rgb, E.rgb_height
_CODE = 'turbo'


def set_code(code):
    global _CODE
    if code not in CODES:
        raise ValueError(f'height_code {code!r} not in {CODES}')
    _CODE = code


def _v(h_m, h_max, h_map):
    v = h_m.clamp(0, h_max) / h_max
    return v.sqrt() if h_map == 'sqrt' else v


def _h(v, h_max, h_map):
    return v * h_max if h_map == 'linear' else v * v * h_max


def height_rgb(h_m, h_max, h_map, L):
    """heights [B,1,H,W] m -> RGB [B,3,H,W] in [0, 1] with the active height code."""
    if _CODE == 'turbo':
        return _ORIG_ENC(h_m, h_max, h_map, L)
    v = _v(h_m.float(), h_max, h_map)
    if _CODE == 'gray':
        return v.expand(-1, 3, -1, -1).contiguous()
    if _CODE == 'viridis':
        lut = L['viridis']
        return lut[(v[:, 0] * (lut.shape[0] - 1)).round().long()].permute(0, 3, 1, 2).contiguous()
    hc = h_m.float().clamp(0, h_max)                                             # h3
    return torch.cat([v, torch.remainder(hc, 10.0) / 10.0, (hc > 0.5).to(v.dtype)], 1)


def rgb_height(rgb, h_max, h_map, L):
    """RGB [B,3,H,W] -> metres [B,1,H,W] with the active height code."""
    if _CODE == 'turbo':
        return _ORIG_DEC(rgb, h_max, h_map, L)
    if _CODE == 'gray':
        return _h(rgb.float().mean(1, keepdim=True).clamp(0, 1), h_max, h_map)
    if _CODE == 'viridis':
        i, _ = E.nearest(rgb, L['viridis'])
        return _h(i.float() / (L['viridis'].shape[0] - 1), h_max, h_map)[:, None]
    r = rgb.float()                                                               # h3
    c, f = _h(r[:, 0].clamp(0, 1), h_max, h_map), 10.0 * r[:, 1].clamp(0, 1)
    h = (10.0 * torch.round((c - f) / 10.0) + f).clamp(0, h_max)
    return torch.where(r[:, 2] < 0.5, torch.zeros_like(h), h)[:, None]


E.height_rgb, E.rgb_height = height_rgb, rgb_height      # t12_edit looks both up as module globals at call time


def code_of(cfg):
    return cfg.get('render', {}).get('height_code', 'turbo')


def subset_indices(scene_keys, fraction, seed=SUBSET_SEED):
    """Indices (into scene_keys) of the pre-registered nested subset: keys sorted, permutation, first ceil(f n)."""
    n = len(scene_keys)
    order = sorted(range(n), key=lambda i: scene_keys[i])
    perm = np.random.default_rng(seed).permutation(n)
    return np.sort(np.asarray([order[p] for p in perm[:math.ceil(fraction * n)]], dtype=np.int64))


def keys_sha(keys):
    return hashlib.sha256(json.dumps(sorted(keys)).encode()).hexdigest()


class AblTrainer(E.EditTrainer):
    def __init__(self, cfg, run_dir, max_scenes=None):
        super().__init__(cfg, run_dir, max_scenes=max_scenes)
        ab = cfg.get('ablation') or {}
        if 'inverse' in self.dirs:
            lmeta = json.loads(Path(cfg['data']['inverse']['latents']).with_suffix('.json').read_text())
            want = 'H2_turbo' if code_of(cfg) == 'turbo' else code_of(cfg)
            if lmeta.get('height_code') != want:
                raise ValueError(f"latents height_code {lmeta.get('height_code')!r} != config {want!r}")
        frac = ab.get('train_fraction')
        self.subset = None
        if frac is not None and float(frac) < 1.0:
            off, self.subset = {'forward': 1, 'inverse': 0}, {}
            for d in self.dirs:
                keys = self.inv.scene_keys if d == 'inverse' else self.fwd.scene_keys
                keep = subset_indices(keys, float(frac), int(ab.get('subset_seed', SUBSET_SEED)))
                self.items[d] = self.items[d][np.isin(self.items[d][:, 0], keep)]
                self.samplers[d] = E.EpochSampler(len(self.items[d]), cfg['mix'][d],
                                                  cfg['train_seed'] + 1000003 * off[d])
                self.subset[d] = dict(scenes_total=len(keys), scenes_kept=int(len(keep)), items=int(len(self.items[d])),
                                      kept_keys_sha256=keys_sha([keys[i] for i in keep]))
            if self.node_main:
                Path(run_dir).mkdir(parents=True, exist_ok=True)
                E.write_json(Path(run_dir) / 'ablation_subset.json', dict(
                    train_fraction=float(frac), subset_seed=int(ab.get('subset_seed', SUBSET_SEED)), **self.subset))
            if self.is_main:
                print(f'[ablation] train_fraction={frac} ' + ' '.join(
                    f"{d}: {s['scenes_kept']}/{s['scenes_total']} scenes, {s['items']} items" for d, s in self.subset.items()),
                      flush=True)


def cmd_config(a):
    dirs = {'joint': ['inverse', 'forward'], 'inverse': ['inverse'], 'forward': ['forward']}[a.directions]
    total = a.total or (160000 if len(dirs) == 2 else 80000)
    cfg = E.default_config('qwen_image_21', 512, dirs, a.condition_mode, a.seed, total, 'v2bench', a.h_map)
    ab = dict(arm=a.arm, amendment=AMENDMENT.name)
    if a.height_code != 'turbo':
        cfg['render']['height_code'] = a.height_code
        lat = Path(cfg['data']['inverse']['latents'])
        cfg['data']['inverse']['latents'] = str(lat.with_name(lat.name.replace('_train.npy', f'_{a.height_code}_train.npy')))
    if a.train_fraction is not None:
        ab.update(train_fraction=a.train_fraction, subset_seed=SUBSET_SEED)
    if a.rank is not None:
        cfg['lora'].update(rank=a.rank, alpha=a.rank)
    cfg['ablation'] = ab
    cfg['run_dir'] = str(E.T.CODE / 'runs' / 't12_edit_abl' / f'{a.arm}__{E.run_name(cfg)}' / f'seed_{a.seed}')
    out = Path(a.out_dir) / f'{a.arm}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    E.write_json(out, cfg)
    print(out, E.config_sha256(cfg))


def cmd_latents(a):
    cfg = json.loads(Path(a.config).read_text())
    set_code(code_of(cfg))
    E.cmd_latents(a)
    if code_of(cfg) != 'turbo' and int(os.environ.get('LOCAL_RANK', 0)) == 0:     # the meta of t12_edit says H2_turbo
        out = Path(cfg['data']['inverse']['latents'])
        if a.limit:
            out = out.with_name(out.stem + f'_first{a.limit}.npy')
        meta = json.loads(out.with_suffix('.json').read_text())
        meta.update(height_code=code_of(cfg), written_by='t12_edit_abl.py')
        E.write_json(out.with_suffix('.json'), meta)


def cmd_loadcheck(a):
    set_code(code_of(json.loads(Path(a.config).read_text())))
    E.cmd_loadcheck(a)


def cmd_train(a):
    cfg = json.loads(Path(a.config).read_text())
    set_code(code_of(cfg))
    if a.log_every:
        cfg['log_every'] = a.log_every
    run_dir = Path(a.run_dir or cfg['run_dir'])
    tr = AblTrainer(cfg, run_dir, max_scenes=a.max_scenes)
    tr.no_save, tr.select_at_end = a.no_save, a.select_at_end
    if tr.node_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        E.write_json(run_dir / 'config.json', cfg)
    tr.fit(a.max_steps)


def cmd_selftest(a):
    """CPU, no data: default = t12_edit; code round trips on integer heights; subset sizes and nesting."""
    L = E.T.load_luts(torch.device('cpu'))
    g = torch.Generator().manual_seed(0)
    h = torch.randint(0, 256, (4, 1, 64, 64), generator=g).float()
    h[0] = 0
    hall = torch.arange(0, 256).float().view(1, 1, 16, 16)
    rep = {}
    set_code('turbo')
    for m in ('linear', 'sqrt'):
        assert torch.equal(E.height_rgb(h, 255.0, m, L), _ORIG_ENC(h, 255.0, m, L))
        assert torch.equal(E.rgb_height(_ORIG_ENC(h, 255.0, m, L), 255.0, m, L), _ORIG_DEC(_ORIG_ENC(h, 255.0, m, L), 255.0, m, L))
    c0 = E.default_config('qwen_image_21', 512, ['inverse', 'forward'], 'power_mask', 42, 160000, 'v2bench', 'sqrt')
    ns = argparse.Namespace(arm='R0', directions='joint', total=None, condition_mode='power_mask', seed=42, h_map='sqrt',
                            height_code='turbo', train_fraction=None, rank=None, out_dir=a.tmp)
    cmd_config(ns)
    c1 = json.loads((Path(a.tmp) / 'R0.json').read_text())
    c1.pop('ablation')
    c1['run_dir'] = c0.get('run_dir')
    c0.setdefault('run_dir', None)
    assert E.config_sha256(c1) == E.config_sha256(c0), 'default abl config differs from t12_edit.default_config'
    rep['default_config_sha256'] = E.config_sha256(c0)
    for code in CODES:
        set_code(code)
        for m in ('linear', 'sqrt'):
            for name, x in (('rand', h), ('all', hall)):
                rgb = E.height_rgb(x, 255.0, m, L)
                assert rgb.shape == (x.shape[0], 3, *x.shape[2:]) and float(rgb.min()) >= 0 and float(rgb.max()) <= 1
                err = float((E.rgb_height(rgb, 255.0, m, L) - x).abs().max())
                rep[f'{code}/{m}/{name}_max_abs_m'] = round(err, 4)
            h256 = torch.randint(0, 256, (2, 256, 256), generator=g).float()
            fi = E.render_forward_input(h256, torch.tensor([[40.0, 50.0], [200.0, 128.0]]), L, 255.0, m)
            assert fi.shape == (2, 3, 256, 256)
            far = E.rgb_height(fi, 255.0, m, L)[:, 0, 100:140, 100:120]          # away from both TX markers
            assert float((far - h256[:, 100:140, 100:120]).abs().max()) <= 0.26, code
    set_code('turbo')
    tol = dict(turbo=0.26, viridis=0.26, gray=1e-3, h3=1e-3)       # LUT codes: half a level at the top of the sqrt map
    for k, v in rep.items():
        if '/' in k:
            assert v <= tol[k.split('/')[0]], (k, v)
    keys = [f'city{i % 7}/tile_{(i * 7919) % 11137:05d}' for i in range(11137)]
    s10, s1 = subset_indices(keys, 0.1), subset_indices(keys, 0.01)
    assert len(s10) == 1114 and len(s1) == 112 and set(s1) <= set(s10)
    assert np.array_equal(s10, subset_indices(keys, 0.1)) and len(subset_indices(keys, 1.0)) == 11137
    sh = list(reversed(keys))
    assert keys_sha([keys[i] for i in s10]) == keys_sha([sh[i] for i in subset_indices(sh, 0.1)]), 'depends on order'
    rep.update(subset_10=len(s10), subset_1=len(s1), nested=True, order_independent=True)
    print(json.dumps(rep, indent=1))
    print('SELFTEST OK')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('config')
    p.add_argument('--arm', required=True)
    p.add_argument('--directions', default='joint', choices=['joint', 'inverse', 'forward'])
    p.add_argument('--condition-mode', default='power_mask', choices=['power_mask', 'mask_only'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--total', type=int)
    p.add_argument('--h-map', required=True, choices=['linear', 'sqrt'], help='the main runs\' G0 amendment 3 pick')
    p.add_argument('--height-code', default='turbo', choices=list(CODES))
    p.add_argument('--train-fraction', type=float)
    p.add_argument('--rank', type=int)
    p.add_argument('--out-dir', default=str(E.T.CODE / 'configs' / 't12_edit' / 'v2abl'))
    p = sub.add_parser('train')
    p.add_argument('--config', required=True)
    p.add_argument('--run-dir')
    p.add_argument('--max-steps', type=int)
    p.add_argument('--max-scenes', type=int)
    p.add_argument('--log-every', type=int)
    p.add_argument('--no-save', action='store_true')
    p.add_argument('--select-at-end', action='store_true')
    p = sub.add_parser('latents')
    p.add_argument('--config', required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--scenes-per-batch', type=int, default=1)
    p.add_argument('--vae-batch', type=int, default=8)
    p = sub.add_parser('loadcheck')
    p.add_argument('--config', required=True)
    p.add_argument('--n', type=int, default=8)
    p.add_argument('--out', required=True)
    p = sub.add_parser('selftest')
    p.add_argument('--tmp', required=True, help='scratch dir for the test config')
    a = ap.parse_args()
    {'config': cmd_config, 'train': cmd_train, 'latents': cmd_latents, 'loadcheck': cmd_loadcheck,
     'selftest': cmd_selftest}[a.cmd](a)


if __name__ == '__main__':
    main()
