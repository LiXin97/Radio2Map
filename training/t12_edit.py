"""T12 edit path (10/11): Qwen-Image-2.1 ('Radio2Map', the paper's model) fine-tuned with LoRA through its own
image-editing interface. Protocol: the edit amendment to the locked T12 LoRA
protocol; t12_lora.py (locked) is imported, never changed.

* Directions (config 'directions'): 'inverse' = drive-test route image -> height map; 'forward' = height map with a TX
  marker -> received-power map. Both in one LoRA = joint run: the shared-template instruction tells the direction
  (lora_inverse / lora_inverse_posonly / lora_forward); each direction has its own fixed share of every global batch.
* Images = the GPT Image 2 benchmark renderings at 256 px, nearest-upsampled to the training resolution:
    inverse input  t12_g0.encode_condition(Y, M, width 3) on white (position-only: Y = 0.5, one colour);
    inverse target G0 H2 turbo, 0-h_max m (latents file, same VAE path as t12_lora);
    forward input  turbo heights 0-h_max m + gptimg_bench.draw_marker (7 px magenta outline at floor(tx_rc));
  Heights (config 'data_version', render h_max_m / h_map): v1 = 0-100 m linear (t12_lora's latents file, G0 encoding);
  v2bench = 0-255 m, linear or sqrt as G0 amendment 3 picks (t12_g0_v2.py), latents from `t12_edit.py latents`.
    forward target turbo power, -120..-70 dBm.
  D4: one transform per sample on the rendered 256 images (input and target together), t12_lora's ks rule.
* Condition image -> (a) 2.1's VL encoder (Qwen3-VL), frozen, run online per token-length group without padding,
  prompt template and pre-norm last hidden state as QwenImage21Pipeline; (b) VAE posterior mode (= mean) as reference
  tokens. Targets -> VAE posterior mode.
* Layout (as QwenImage21Pipeline): [ref, target], img_mask = VL image slots + one slot per 2x2 target latents,
  causal_condition (ref and text from t = 0; prefix KV cache when sampling), prompts grouped by length, no padding.
* Objective, sigma shift, Euler sampler, lr/EMA/clip, checkpoints, D4 and noise seeds: as in t12_lora.
* Selection every 8000 updates, per direction (a joint run keeps one best checkpoint per direction):
    inverse model_selection scenes (TX 1, route 0), K 16, crps_block_mean_m@K16 (t12_lora rule); a split larger
      than 637 scenes (v2: about 2,000) is cut to 637 = sorted scene keys, default_rng(20261011).choice(n, 637);
    forward TASKF model_selection pack (637 entries), K 4, seeds entry_seed(SELECTION_SEED_BASE, scene_key, k),
    rmse_out_union, item = mean of its K draws, items with a null draw dropped (TASKF spec section 4).
  Metric values are written to disk only (blind rule), never printed.
  A forward selection pack that is not there yet (v2: it comes after the run starts) defers the forward half: the EMA
  of that step is kept (ema_step_*.pt on every node) and scored, in step order, at the first selection that finds the
  pack; the inverse half runs on time.

  python t12_edit.py config  --base qwen_image_21 --res 512 --directions inverse forward [--condition-mode power_mask]
  torchrun --nproc_per_node=8 t12_edit.py train --config CFG [--max-steps N] [--run-dir DIR] [--no-save]
  python t12_edit.py samples --run-dir DIR --direction inverse --scenes a,b --K 3 --out X.npz
  torchrun --nproc_per_node=8 t12_edit.py latents --config CFG     # v2bench inverse targets (node-local file)
  python t12_edit.py loadcheck --config CFG --out DIR                # v2 smoke: one batch per direction, no model
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'physics'))
import t12_lora as T  # noqa: E402  (locked; imported only)
import common  # noqa: E402
import datasets as DS  # noqa: E402
import metrics_torch  # noqa: E402
import prompt_template  # noqa: E402
import taskf_eval as TE  # noqa: E402
from common import append_jsonl, config_sha256, sha256_file, write_json  # noqa: E402
from datasets import EpochSampler, GPUSplit, cfg_items, expand_items  # noqa: E402
from diffusion import sample_noise  # noqa: E402
from evaluation import SELECTION_SEED_BASE, aggregate, draw_seed  # noqa: E402
from forward_v1resim import FwdCache, SEL_COLUMNS, SelectionPack, entry_seed  # noqa: E402
from metrics_torch import scene_metrics  # noqa: E402
from t12_g0 import LUTS, encode_condition, nearest  # noqa: E402
from train import atomic_save, ema_decay_at, lr_at, noise_seed, selection_steps  # noqa: E402
from txgeom import d4_apply, d4_batch  # noqa: E402

SCHEMA = 'r2m-t12-edit-v1'
N, N_D4, COND_WIDTH, MARK, MAGENTA = 256, 8, 3, 7, (1.0, 0.0, 1.0)     # gptimg_bench constants
H_MAX, P_LO, P_HI = 100.0, -120.0, -70.0
SPECS = {
    'qwen_image_21': dict(dir='Qwen-Image-2.1', pipe='QwenImage21Pipeline', transformer='QwenImage21Transformer2DModel',
                          vae_base='qwen_image_21', lora=T.BASES['qwen_image_21']['lora'], exclude=[]),
}
PROMPTS = {('inverse', 'power_mask'): 'lora_inverse', ('inverse', 'mask_only'): 'lora_inverse_posonly',
           ('forward', None): 'lora_forward'}
DATA = {        # data versions: node-local caches, height decoding, forward selection pack, height colour range
    'v1': dict(inv_cache='/tmp/r2m_cache/v1', height_decode='int8_as_uint8', fwd_cache='/tmp/r2m_fwd/v1',
               pack=str(TE.PACK), h_max=100.0, env='v1'),
    'v2bench': dict(inv_cache='/tmp/r2m_cache/v2bench', height_decode='raw', fwd_cache='/tmp/r2m_fwd/v2',
                    pack=str(TE.PACK.parent / 'v2'), h_max=255.0, env='v2'),
}
SEL_SUBSET = dict(n=637, seed=20261011)          # inverse selection scenes (v1 size); pre-registered 10/11


def check_data_env(cfg):
    """common.HEIGHT_SCALE_M follows R2M_DATA_VERSION (set before any training module is imported): v1 100, v2 255."""
    want = DATA[cfg.get('data_version', 'v1')]['env']
    if common.DATA_VERSION != want:
        raise SystemExit(f"config data_version {cfg.get('data_version', 'v1')!r} needs R2M_DATA_VERSION={want} in the "
                         f"environment before start (now {common.DATA_VERSION!r})")


def revision(base):
    p = T.MODELS / SPECS[base]['dir'] / 'HF_REVISION.txt'
    return p.read_text().strip() if p.exists() else None


# ----------------------------------------------------------------------------- renderings (256 px, [B,3,256,256])
def render_inverse(cond, condition_mode, L):
    """cond [B,2,256,256] = [Y, M] (t12_lora / GPUSplit) -> route image on white (gptimg_bench cond_png)."""
    m = cond[:, 1] > 0.5
    y = cond[:, 0] if condition_mode == 'power_mask' else torch.full_like(cond[:, 0], 0.5)
    return encode_condition(y, m, COND_WIDTH, L)[0]


def height_rgb(h_m, h_max, h_map, L):
    """heights [B,1,H,W] m -> H2 turbo RGB, v = clip(h, 0, h_max) / h_max ('linear') or its square root ('sqrt',
    G0 amendment 3 S255). h_max 100 / linear = t12_g0.encode_height('H2_turbo') bit for bit."""
    v = h_m.clamp(0, h_max) / h_max
    if h_map == 'sqrt':
        v = v.sqrt()
    lut = L['turbo']
    i = (v[:, 0] * (lut.shape[0] - 1)).round().long()
    return lut[i].permute(0, 3, 1, 2).contiguous()


def rgb_height(rgb, h_max, h_map, L):
    """turbo RGB -> metres [B,1,H,W] (nearest LUT entry); h_max 100 / linear = t12_g0.decode_height('H2_turbo')."""
    i, _ = nearest(rgb, L['turbo'])
    v = i.float() / (L['turbo'].shape[0] - 1)
    return (v * h_max if h_map == 'linear' else v * v * h_max)[:, None]


def render_forward_input(height_m, tx_rc, L, h_max=100.0, h_map='linear'):
    """heights [B,256,256] m, tx_rc [B,2] (row, col) -> turbo heights with the magenta TX outline (building_png)."""
    rgb = height_rgb(height_m[:, None].float(), h_max, h_map, L).clone()
    ar = torch.arange(N, device=rgb.device)
    rc = tx_rc.floor().long()
    dy = (ar[None, :, None] - rc[:, 0, None, None]).abs()
    dx = (ar[None, None, :] - rc[:, 1, None, None]).abs()
    outline = torch.maximum(dy, dx) == MARK // 2
    col = torch.tensor(MAGENTA, device=rgb.device).view(1, 3, 1, 1).expand_as(rgb)
    return torch.where(outline[:, None], col, rgb)


def render_power(x01, L):
    """power in units (P + 120) / 50 [B,1,256,256] -> turbo RGB (gptimg_bench power_rgb)."""
    lut = L['turbo']
    i = (x01[:, 0].clamp(0, 1) * (lut.shape[0] - 1)).round().long()
    return lut[i].permute(0, 3, 1, 2).contiguous()


def decode_power(rgb, L):
    i, _ = nearest(rgb, L['turbo'])
    return P_LO + i.float() / (L['turbo'].shape[0] - 1) * (P_HI - P_LO)        # dBm [B,256,256]


def d4_images(x, ks):
    y = x.clone()
    for k in range(1, N_D4):
        sel = (ks == k).nonzero().flatten()
        if len(sel):
            y[sel] = d4_apply(x[sel], k)
    return y


def upsample(rgb, res):
    return rgb if res == N else F.interpolate(rgb, scale_factor=res // N, mode='nearest')


# ----------------------------------------------------------------------------- VL encoder (frozen, online)
class VLText:
    """(instruction, condition image) -> per-sample embeddings exactly as the base's pipeline builds them, one
    unpadded encoder call per token-length group (batch-composition independent)."""

    def __init__(self, base, device):
        import diffusers
        spec = SPECS[base]
        self.base, self.device = base, device
        self.pipe = getattr(diffusers, spec['pipe']).from_pretrained(str(T.MODELS / spec['dir']), transformer=None,
                                                                     vae=None, torch_dtype=torch.bfloat16)
        self.pipe.text_encoder.to(device).eval().requires_grad_(False)

    def _inputs(self, prompt, img):
        """One (prompt, image) as QwenImage21Pipeline._get_qwen_prompt_embeds; the image is already at the training
        resolution (the pipeline's output_resolution), RGB (its RGBA path composites over white first)."""
        from PIL import Image
        p = self.pipe
        txt = p.prompt_template_ti2i.format(prompt or ' ')
        return p.processor(text=[txt], images=[Image.fromarray(img)], padding=True, padding_side='left',
                           return_tensors='pt')

    @torch.no_grad()
    def encode(self, prompts, rgb):
        """prompts [B] str, rgb [B,3,H,W] in [0,1] (the image the model is conditioned on) -> (embs, slots)."""
        p = self.pipe
        imgs = (rgb.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        ins = [self._inputs(t, im) for t, im in zip(prompts, imgs)]
        lens = [int(x['input_ids'].shape[1]) for x in ins]
        embs, slots = [None] * len(ins), [None] * len(ins)
        drop = p._drop_idx
        for n in sorted(set(lens)):
            idx = [i for i, m in enumerate(lens) if m == n]
            kw = dict(input_ids=torch.cat([ins[i]['input_ids'] for i in idx]),
                      attention_mask=torch.cat([ins[i]['attention_mask'] for i in idx]),
                      pixel_values=torch.cat([ins[i]['pixel_values'] for i in idx]),
                      image_grid_thw=torch.cat([ins[i]['image_grid_thw'] for i in idx]), output_hidden_states=True)
            if 'mm_token_type_ids' in ins[idx[0]]:
                kw['mm_token_type_ids'] = torch.cat([ins[i]['mm_token_type_ids'] for i in idx])
            kw = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in kw.items()}
            # pre-norm last hidden state, as the 2.1 pipeline does on transformers 5.x
            tm = getattr(p.text_encoder.model, 'language_model', p.text_encoder.model)
            handle = tm.norm.register_forward_hook(lambda m, a, o: a[0])
            try:
                hs = p.text_encoder(**kw).hidden_states[-1]
            finally:
                handle.remove()
            for j, i in enumerate(idx):
                embs[i] = hs[j, drop:].to(torch.bfloat16)
                slots[i] = (kw['input_ids'][j] == p._img_token_id)[drop:]
        return embs, slots


# ----------------------------------------------------------------------------- model
class EditNet(nn.Module):
    """transformer (+ LoRA) in 2.1's editing layout; returns the prediction for the target tokens only.
    One module call per step (DDP); one transformer call per prompt-length group (unpadded, as the pipeline)."""

    def __init__(self, transformer, base, grid):
        super().__init__()
        self.transformer, self.base, self.grid = transformer, base, grid
        self.last_groups = 1

    def forward(self, x, ref, sigma, embs, slots, kv=None):
        g, b = self.grid, x.shape[0]
        shapes = [(1, g, g), (1, g, g)]
        lens = torch.tensor([len(e) for e in embs])
        groups = torch.unique(lens).tolist()
        self.last_groups = len(groups)
        out = None
        for n in groups:
            idx = (lens == n).nonzero().flatten().tolist()
            sl = slots[idx[0]]
            if any(not torch.equal(slots[i], sl) for i in idx) or int(sl.sum()) * 4 != ref.shape[1]:
                raise RuntimeError('image slots differ within a length group or do not match the reference tokens')
            ii = torch.tensor(idx, device=x.device)
            img_mask = torch.cat([sl, torch.ones(g * g // 4, dtype=torch.bool, device=x.device)]).expand(len(idx), -1)
            kw = {} if kv is None else dict(kv_cache=kv[n][0], kv_cache_mode=kv[n][1])
            o = self.transformer(hidden_states=torch.cat([ref[ii], x[ii]], 1),
                                 encoder_hidden_states=torch.stack([embs[i] for i in idx]), timestep=sigma[ii],
                                 img_shapes=[shapes] * len(idx), img_mask=img_mask, return_dict=False, **kw)[0]
            o = o[:, -x.shape[1]:]
            if out is None:
                out = o.new_empty((b, *o.shape[1:]))
            out[ii] = o
        return out


def build_model(cfg, device):
    import diffusers
    from peft import LoraConfig
    spec = SPECS[cfg['base']]
    tr = getattr(diffusers, spec['transformer']).from_pretrained(str(T.MODELS / spec['dir']), subfolder='transformer',
                                                                 torch_dtype=torch.bfloat16)
    tr.requires_grad_(False)
    lc = cfg['lora']
    tr.add_adapter(LoraConfig(r=lc['rank'], lora_alpha=lc['alpha'], init_lora_weights='gaussian',
                              target_modules=list(lc['targets']), exclude_modules=lc['excluded'] or None))
    if cfg['grad_ckpt']:
        tr.enable_gradient_checkpointing()
    net = EditNet(tr, cfg['base'], cfg['res'] // 16).to(device)
    for p in net.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return net


# ----------------------------------------------------------------------------- config
def latents_file(vb, res, data_version, h_max, h_map):
    if data_version == 'v1' and h_max == 100 and h_map == 'linear':
        return T.latents_path(vb, res, 'train')                        # t12_lora's file (same encoding)
    return Path('/tmp/t12/latents') / f'latents_{vb}_{res}_{data_version}_h{int(h_max)}{h_map}_train.npy'


def selection_items(cfg, split, n_sel):
    """Inverse selection items (TX 1, route 0); more than SEL_SUBSET n scenes -> the pre-registered subset."""
    items = cfg_items({'data': cfg['data']['inverse']}, n_sel)
    sub = cfg['selection']['inverse'].get('subset')
    if sub and n_sel > sub['n']:
        keys = split.scene_keys[:n_sel]
        order = sorted(range(n_sel), key=lambda i: keys[i])
        keep = np.sort([order[j] for j in np.random.default_rng(sub['seed']).choice(n_sel, sub['n'], replace=False)])
        items = items[np.isin(items[:, 0], keep)]
    return items


def default_config(base, res, directions, condition_mode='power_mask', seed=42, total=None, data_version='v1',
                   h_map='linear'):
    directions = sorted(directions)        # ('forward', 'inverse') order fixed
    vb = SPECS[base]['vae_base']
    dv = DATA[data_version]
    if total is None:
        total = 80000
    mix = {d: 96 // len(directions) for d in directions}
    return {
        'schema': SCHEMA, 'base': base, 'revision': revision(base), 'res': res, 'directions': directions,
        'data_version': data_version,
        'condition_mode': condition_mode if 'inverse' in directions else None, 'train_seed': seed,
        'prompt_sections': {d: PROMPTS[(d, condition_mode if d == 'inverse' else None)] for d in directions},
        'render': {'size': N, 'cond_width': COND_WIDTH, 'marker_px': MARK, 'marker_rgb': MAGENTA, 'lut': 'turbo',
                   'luts_sha256': sha256_file(LUTS), 'h_max_m': dv['h_max'], 'h_map': h_map,
                   'p_range_dbm': [P_LO, P_HI],
                   'upsample': 'nearest', 'd4': 'on the rendered 256 images, input and target together'},
        'vl': {'online': True, 'frozen': True, 'grouping': 'token length, unpadded'},
        'vae': {'base': vb, 'latent': 'posterior mode, normalised (t12_lora.vae_encode)'},
        'grad_ckpt': True,
        'lora': {'rank': 64, 'alpha': 64, 'targets': list(SPECS[base]['lora']), 'excluded': list(SPECS[base]['exclude'])},
        'data': {'inverse': {'cache_dir': dv['inv_cache'], 'train_split': 'train', 'selection_split': 'model_selection',
                             'height_decode': dv['height_decode'], 'selection_tx': 1, 'selection_traj': 0,
                             'latents': str(latents_file(vb, res, data_version, dv['h_max'], h_map))},
                 'forward': {'cache_dir': dv['fwd_cache'], 'train_split': 'train', 'selection_pack': dv['pack'],
                             'selection_split': 'model_selection'}},
        'mix': mix,
        'optim': {'global_batch': 96, 'lr': 1e-4, 'min_lr': 1e-6, 'betas': [0.9, 0.999], 'weight_decay': 0.0,
                  'grad_clip': 1.0, 'warmup_updates': 0, 'schedule': 'cosine by update', 'precision': 'bf16',
                  'total_updates': total},
        'ema': {'decay': 0.9999, 'warmup': True, 'rule': 'decay_t = min(0.9999, (1+t)/(10+t))'},
        'selection': {'every': 8000, 'sampler': {'steps': 50, 'noise_scale': 1.0, 'kv_cache': True},
                      'seed_base': SELECTION_SEED_BASE,
                      'rows_per_batch': 64, 'vae_chunk': 8,
                      'inverse': {'K': 16, 'ks': [1, 4, 5, 16], 'primary': 'crps_block_mean_m@K16',
                                  'subset': dict(SEL_SUBSET)},
                      'forward': {'K': 4, 'primary': 'rmse_out_union'}},
        'checkpoint': {'every': 2000}, 'log_every': 100,
    }


def run_name(cfg):
    d = '+'.join(cfg['directions'])
    c = f"_{cfg['condition_mode']}" if cfg['condition_mode'] else ''
    return f"{cfg['base']}_{cfg['res']}_edit_{d}{c}"


# ----------------------------------------------------------------------------- trainer
class EditTrainer:
    def __init__(self, cfg, run_dir, max_scenes=None):
        check_data_env(cfg)
        self.cfg, self.run_dir = cfg, Path(run_dir)
        self.world, self.rank, self.device = T.dist_env()
        self.ddp, self.is_main = self.world > 1, self.rank == 0
        # multi-node: run dirs are node-local, so every node's local rank 0 keeps its own
        # latest.pt (params, EMA and optimizer state are identical on all ranks); selection files stay on rank 0
        self.node_main = int(os.environ.get('LOCAL_RANK', 0)) == 0
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.ckpt_dir = self.run_dir / 'checkpoints'
        o, base = cfg['optim'], cfg['base']
        if cfg['render']['luts_sha256'] != sha256_file(LUTS):
            raise ValueError('LUT file changed since the config was written')
        if sum(cfg['mix'].values()) != o['global_batch'] or any(v % self.world for v in cfg['mix'].values()):
            raise ValueError('mix must sum to the global batch and divide by the world size')
        self.base, self.res, self.dirs = base, cfg['res'], cfg['directions']
        self.vb = SPECS[base]['vae_base']
        self.lat_hw = self.res // T.BASES[self.vb]['down']
        self.L = T.load_luts(self.device)
        self.hmax, self.hmap = float(cfg['render']['h_max_m']), cfg['render'].get('h_map', 'linear')
        if 'inverse' in cfg['directions'] and metrics_torch.HEIGHT_SCALE_M != self.hmax:
            raise ValueError(f'metrics_torch.HEIGHT_SCALE_M = {metrics_torch.HEIGHT_SCALE_M} but h_max_m = {self.hmax}: '
                             'the selection metric would clip the target at a different height')
        self.vae = T.load_vae(self.vb, self.device)
        self.vl = VLText(base, self.device)
        self.sched = T.flow_scheduler(self.vb)
        self.mu = T.shift_mu(self.sched, (self.res // 16) ** 2)
        self.samplers, self.items = {}, {}
        self.fwd_sel = None                  # stays None in inverse-only runs (and while a v2 pack is missing)
        if 'inverse' in self.dirs:
            d = cfg['data']['inverse']
            self.inv = GPUSplit(d['cache_dir'], d['train_split'], self.device, cfg['condition_mode'],
                                height_decode=d['height_decode'], rssi_on_device=False)
            self.items['inverse'] = expand_items(len(self.inv.data), self.inv.data.index_pairs)
            lmeta = json.loads(Path(d['latents']).with_suffix('.json').read_text())
            if (lmeta['base'] != self.vb or lmeta['res'] != self.res or lmeta['luts_sha256'] != sha256_file(LUTS)
                    or float(lmeta['height_max_m']) != self.hmax or lmeta.get('height_map', 'linear') != self.hmap):
                raise ValueError(f'latents {d["latents"]} do not match the config')
            if lmeta['scene_keys_sha256'] != T.sha256_json(self.inv.scene_keys[:lmeta['n_scenes']]):
                raise ValueError('latents scene order differs from the cache')
            if lmeta['n_scenes'] < len(self.inv.data):
                if max_scenes is None:
                    raise ValueError('latents cover only part of the split; full runs need all scenes')
                self.items['inverse'] = self.items['inverse'][self.items['inverse'][:, 0] < lmeta['n_scenes']]
            self.lat = torch.from_numpy(np.array(np.load(d['latents'], mmap_mode='r'))).to(self.device)
            self.inv_sel = GPUSplit(d['cache_dir'], d['selection_split'], self.device, cfg['condition_mode'],
                                    height_decode=d['height_decode'])
            n_sel = len(self.inv_sel.data) if max_scenes is None else min(max_scenes, len(self.inv_sel.data))
            self.inv_sel_items = selection_items(cfg, self.inv_sel, n_sel)
        if 'forward' in self.dirs:
            d = cfg['data']['forward']
            self.fwd = FwdCache(d['cache_dir'], d['train_split'], self.device)
            self.items['forward'] = self.fwd.items
            if max_scenes is not None:
                self.items['forward'] = self.fwd.items[self.fwd.items[:, 0] < max_scenes]
            self.fwd_sel_args = (d['selection_pack'], d['selection_split'], max_scenes)
            self.fwd_sel = self.forward_pack()
        off = {'forward': 1, 'inverse': 0}        # per-direction epoch streams (seed offset fixed by name)
        for dname in self.dirs:
            self.samplers[dname] = EpochSampler(len(self.items[dname]), cfg['mix'][dname],
                                                cfg['train_seed'] + 1000003 * off[dname])

        torch.manual_seed(cfg['train_seed'])
        self.net = build_model(cfg, self.device)
        self.no_save, self.select_at_end = False, False
        self.params = [(n, p) for n, p in self.net.named_parameters() if p.requires_grad]
        self.ema = [p.detach().clone() for _, p in self.params]
        self.opt = torch.optim.AdamW([p for _, p in self.params], lr=o['lr'], betas=tuple(o['betas']),
                                     weight_decay=o['weight_decay'], fused=True)
        self.step, self.best, self.pending_fwd = 0, {}, []
        latest = self.ckpt_dir / 'latest.pt'
        found = torch.tensor([int(latest.exists())], device=self.device)
        if self.ddp:                     # every rank must agree (node-local run dirs): all resume or none
            dist.all_reduce(found, op=dist.ReduceOp.MIN)
            have = torch.tensor([int(latest.exists())], device=self.device)
            dist.all_reduce(have, op=dist.ReduceOp.MAX)
            if int(have) and not int(found):
                raise RuntimeError('latest.pt exists on some nodes only; refusing to resume inconsistently')
        if int(found):
            self.load(latest)
        self.model = (torch.nn.parallel.DistributedDataParallel(self.net, device_ids=[self.device.index],
                                                                gradient_as_bucket_view=True)
                      if self.ddp else self.net)
        self.n_trainable = sum(p.numel() for _, p in self.params)

    # ------------------------------------------------------------------ state
    def state(self):
        return dict(schema=SCHEMA, step=self.step, config_sha256=config_sha256(self.cfg), best=self.best,
                    pending_fwd=self.pending_fwd,
                    trainable={n: p.detach() for n, p in self.params},
                    ema={n: e for (n, _), e in zip(self.params, self.ema)}, optimizer=self.opt.state_dict())

    def load(self, path):
        ck = torch.load(path, map_location=self.device, weights_only=False)
        if ck.get('config_sha256') != config_sha256(self.cfg):
            raise RuntimeError(f'{path} was written by a different config; refusing to resume')
        with torch.no_grad():
            for (n, p), e in zip(self.params, self.ema):
                p.copy_(ck['trainable'][n])
                e.copy_(ck['ema'][n])
        if 'optimizer' in ck:
            self.opt.load_state_dict(ck['optimizer'])
        self.step, self.best = int(ck['step']), ck.get('best') or {}
        self.pending_fwd = list(ck.get('pending_fwd') or [])
        if self.is_main:
            print(f'resumed from {path} at step {self.step}', flush=True)

    def load_ema(self, path):
        """Selected EMA weights into the live parameters (sampling only)."""
        ck = torch.load(path, map_location=self.device, weights_only=False)
        with torch.no_grad():
            for n, p in self.params:
                p.copy_(ck['ema'][n])
        return int(ck['step'])

    def save(self):
        if self.no_save:
            return
        if self.node_main:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            atomic_save(self.state(), self.ckpt_dir / 'latest.pt')
        if self.ddp:
            dist.barrier()

    # ------------------------------------------------------------------ inputs
    def prompts(self, direction, info):
        sec = self.cfg['prompt_sections'][direction]
        if direction == 'inverse':
            return [prompt_template.render(sec, n_tx=1, coverage=c) for c in info]
        return [prompt_template.render(sec, tx_type='macro' if m else 'micro', tx_height=int(round(float(z))))
                for z, m in info]

    def encode_lat(self, rgb256):
        return T.vae_encode(self.vae, self.vb, rgb256, self.res)              # [B,C,h,w] normalised

    def inverse_inputs(self, batch, ks):
        """GPUSplit batch -> (input rgb at res, reference latents, prompts); D4 applied (t12_lora d4_batch)."""
        batch = d4_batch(batch, ks)
        rgb = render_inverse(batch['condition'], self.cfg['condition_mode'], self.L)
        return upsample(rgb, self.res), self.encode_lat(rgb), self.prompts('inverse', T.coverage_of(batch['observation_mask']))

    def forward_inputs(self, height_m, tx_rc, tx_z, macro, ks):
        rgb = d4_images(render_forward_input(height_m, tx_rc, self.L, self.hmax, self.hmap), ks)
        return upsample(rgb, self.res), self.encode_lat(rgb), self.prompts('forward', list(zip(tx_z.tolist(),
                                                                                                  macro.tolist())))

    # ------------------------------------------------------------------ one update
    def train_step(self):
        cfg, step = self.cfg, self.step
        gb, seed = cfg['optim']['global_batch'], cfg['train_seed']
        lr = lr_at(step, cfg)
        for g in self.opt.param_groups:
            g['lr'] = lr
        ag = torch.Generator().manual_seed(noise_seed(seed, step) + 7919)
        ks_all = torch.randint(0, N_D4, (gb,), generator=ag)
        x0s, refs, imgs, prompts, start = [], [], [], [], 0
        with torch.no_grad():
            for dname in self.dirs:                       # sorted: forward first, then inverse
                n = cfg['mix'][dname]
                ks = ks_all[start:start + n][self.rank::self.world].to(self.device)
                start += n
                it = self.items[dname][self.samplers[dname].indices(step, self.rank, self.world)]
                if dname == 'inverse':
                    b = self.inv.batch(torch.from_numpy(it))
                    img, ref, pr = self.inverse_inputs(b, ks)
                    x0 = self.lat[torch.from_numpy(it[:, 0]).to(self.device), ks].float()
                else:
                    b = self.fwd.batch(it)
                    img, ref, pr = self.forward_inputs(b['height_m'], b['tx_rc'], b['tx_z'], b['macro'], ks)
                    x0 = self.encode_lat(d4_images(render_power(b['target'], self.L), ks))
                x0s.append(x0)
                refs.append(ref)
                imgs.append(img)
                prompts += pr
            x0 = T.pack(torch.cat(x0s), self.vb)
            ref = T.pack(torch.cat(refs), self.vb)
            embs, slots = self.vl.encode(prompts, torch.cat(imgs))
        gen = torch.Generator(device=self.device).manual_seed(noise_seed(seed, step) * 64 + self.rank)
        u = torch.rand(len(x0), generator=gen, device=self.device)
        eps = torch.randn(x0.shape, generator=gen, device=self.device)
        sigma = T.train_sigma(u, self.mu)
        s = sigma.view(-1, 1, 1)
        xt = (1 - s) * x0 + s * eps
        self.net.train()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = self.model(xt, ref, sigma, embs, slots)
        loss = F.mse_loss(pred.float(), eps - x0)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([p for _, p in self.params], cfg['optim']['grad_clip'])
        self.opt.step()
        decay = ema_decay_at(step, cfg)
        with torch.no_grad():
            torch._foreach_lerp_(self.ema, [p.detach() for _, p in self.params], 1.0 - decay)
        self.step += 1
        return loss.detach(), gn.detach(), lr, decay

    # ------------------------------------------------------------------ sampling
    @torch.no_grad()
    def sample(self, img, ref, prompts, seeds, steps=None, noise_scale=None):
        """Euler on the base's inference sigmas from per-draw seeded noise -> rgb [n,3,256,256] in [0,1]."""
        s = self.cfg['selection']['sampler']
        steps, noise_scale = steps or s['steps'], noise_scale if noise_scale is not None else s['noise_scale']
        c = self.vae.config.z_dim
        x = T.pack(sample_noise((len(seeds), c, self.lat_hw, self.lat_hw), seeds, self.device), self.vb)
        if noise_scale != 1.0:
            x = x * noise_scale
        embs, slots = self.vl.encode(prompts, img)
        sig = T.sample_sigmas(self.sched, steps, self.mu, self.device)
        kv, cached = None, self.net.transformer.config.causal_condition and self.cfg['selection']['sampler']['kv_cache']
        if cached:              # pipeline default: text + reference K/V from the first step (step-independent at t = 0)
            from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21KVCache
            caches = {n: QwenImage21KVCache(len(self.net.transformer.transformer_blocks)) for n in {len(e) for e in embs}}
        self.net.eval()
        for i in range(len(sig) - 1):
            if cached:
                kv = {n: (cc, 'extract' if i == 0 else 'cached') for n, cc in caches.items()}
            with torch.autocast('cuda', dtype=torch.bfloat16):
                v = self.net(x, ref, sig[i].expand(len(x)), embs, slots, kv=kv)
            x = x + (sig[i + 1] - sig[i]) * v.float()
        return T.vae_decode(self.vae, T.unpack(x, self.vb, self.lat_hw, self.lat_hw), self.res,
                            self.cfg['selection']['vae_chunk'])

    def forward_pack(self):
        """The TASKF selection pack if every rank sees it complete, else None (collective when distributed)."""
        root, split, mx = self.fwd_sel_args
        try:
            sp = SelectionPack(root, split, max_items=mx)
            sp = sp if sp.complete else None
        except (FileNotFoundError, OSError):
            sp = None
        if self.ddp:
            ok = torch.tensor([int(sp is not None)], device=self.device)
            dist.all_reduce(ok, op=dist.ReduceOp.MIN)
            sp = sp if int(ok) else None
        return sp

    def gather(self, rows):
        if self.ddp:
            parts = [None] * self.world
            dist.all_gather_object(parts, rows)
            rows = [r for part in parts for r in part]
        return rows

    def deferred_forward(self):
        """Forward selection of the steps that ran before the pack existed, from their node-local EMA files."""
        live = [p.detach().clone() for _, p in self.params]
        try:
            for st in sorted(self.pending_fwd):
                t0 = time.time()
                path = self.ckpt_dir / f'ema_step_{st:07d}.pt'
                self.load_ema(path)
                rows = self.gather(self.selection_rows('forward', list(range(len(self.fwd_sel.keys)))[self.rank::self.world]))
                if self.is_main:
                    ck = dict(ema_checkpoint=str(path.relative_to(self.run_dir)), ema_checkpoint_sha256=sha256_file(path))
                    self.selection_files('forward', rows, st, ck, t0, deferred_to_step=self.step)
        finally:
            with torch.no_grad():
                for (_, p), v in zip(self.params, live):
                    p.copy_(v)
        if self.is_main:
            print(f'[selection] deferred forward steps {sorted(self.pending_fwd)} done', flush=True)
        self.pending_fwd = []

    def swap_ema(self):
        with torch.no_grad():
            for (_, p), e in zip(self.params, self.ema):
                tmp = p.detach().clone()
                p.copy_(e)
                e.copy_(tmp)

    @torch.no_grad()
    def inverse_draws(self, chunk, K):
        """chunk: selection items [n,3] -> heights / HEIGHT_SCALE_M [n,K,1,256,256] (t12_lora seeds)."""
        b = self.inv_sel.batch(torch.as_tensor(chunk))
        ks0 = torch.zeros(len(chunk), dtype=torch.long, device=self.device)
        img, ref, pr = self.inverse_inputs(b, ks0)
        rep = lambda t: t.repeat_interleave(K, 0)  # noqa: E731
        seeds = [draw_seed(self.cfg['selection']['seed_base'], int(sc), k) for sc in chunk[:, 0].tolist()
                 for k in range(K)]
        rgb = self.sample(rep(img), T.pack(rep(ref), self.vb), [p for p in pr for _ in range(K)], seeds)
        h = rgb_height(rgb, self.hmax, self.hmap, self.L)
        return (h / metrics_torch.HEIGHT_SCALE_M).view(len(chunk), K, 1, N, N)

    @torch.no_grad()
    def forward_draws(self, idx, K):
        """idx: selection-pack entry indices -> dBm maps [n,K,256,256] (seeds entry_seed(seed_base, scene_key, k))."""
        sp, dev = self.fwd_sel, self.device
        h = torch.as_tensor(sp.heights[idx].astype(np.float32), device=dev)
        rc = torch.as_tensor(sp.tx_rc[idx], dtype=torch.float32, device=dev)
        z = torch.as_tensor(sp.tx_z[idx], dtype=torch.float32)
        m = torch.as_tensor(sp.macro[idx])
        img, ref, pr = self.forward_inputs(h, rc, z, m, torch.zeros(len(idx), dtype=torch.long, device=dev))
        rep = lambda t: t.repeat_interleave(K, 0)  # noqa: E731
        seeds = [entry_seed(self.cfg['selection']['seed_base'], sp.keys[i], k) for i in idx for k in range(K)]
        rgb = self.sample(rep(img), T.pack(rep(ref), self.vb), [p for p in pr for _ in range(K)], seeds)
        return decode_power(rgb, self.L).view(len(idx), K, N, N)

    def selection_rows(self, direction, mine):
        s = self.cfg['selection']
        K = s[direction]['K']
        per = max(1, s['rows_per_batch'] // K)
        rows = []
        for a in range(0, len(mine), per):
            part = mine[a:a + per]
            if direction == 'inverse':
                chunk = np.asarray(part)
                draws = self.inverse_draws(chunk, K)
                for j, (sc, tx, trj) in enumerate(chunk[:, :3].tolist()):
                    mt = scene_metrics(draws[j], self.inv_sel.height_raw[sc], ks=tuple(s['inverse']['ks']))
                    rows.append(dict(scene_idx=sc, scene_key=self.inv_sel.scene_keys[sc], tx_ids=[tx],
                                     trajectory_ids=[trj], metrics={str(k): v for k, v in mt.items()}))
            else:
                sp = self.fwd_sel
                maps = self.forward_draws(list(part), K).cpu().numpy()
                for j, i in enumerate(part):
                    vals = [TE.taskf_values(maps[j, k], sp.P[i], sp.heights[i].astype(np.int64), sp.routes[i])
                            for k in range(K)]
                    item = dict(entry=int(i), scene_key=sp.keys[i], tx=int(sp.tx[i]), macro=bool(sp.macro[i]))
                    for c in SEL_COLUMNS:
                        v = [x[c] for x in vals]
                        item[c] = None if any(x is None for x in v) else float(np.mean(v))
                    rows.append(item)
        return rows

    def run_selection(self):
        t0 = time.time()
        if 'forward' in self.dirs and self.fwd_sel is None:
            self.fwd_sel = self.forward_pack()
        if self.fwd_sel is not None and self.pending_fwd:
            self.deferred_forward()
            t0 = time.time()
        dirs = [d for d in self.dirs if d != 'forward' or self.fwd_sel is not None]
        self.swap_ema()
        try:
            out = {}
            for dname in dirs:
                allx = self.inv_sel_items if dname == 'inverse' else list(range(len(self.fwd_sel.keys)))
                out[dname] = self.gather(self.selection_rows(dname, allx[self.rank::self.world]))
        finally:
            self.swap_ema()
        if 'forward' in self.dirs and self.fwd_sel is None:
            self.pending_fwd.append(self.step)
        ema_path = self.ckpt_dir / f'ema_step_{self.step:07d}.pt'
        if self.node_main:                  # every node keeps its own copy (deferred forward selection reads it)
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            atomic_save(dict(schema=SCHEMA, step=self.step, config_sha256=config_sha256(self.cfg),
                             ema={n: e for (n, _), e in zip(self.params, self.ema)}), ema_path)
        if not self.is_main:
            return None
        ck = dict(ema_checkpoint=str(ema_path.relative_to(self.run_dir)), ema_checkpoint_sha256=sha256_file(ema_path))
        for dname, rows in out.items():
            self.selection_files(dname, rows, self.step, ck, t0)
        if self.pending_fwd:
            print(f'[selection] forward pack missing; forward selection deferred for steps {self.pending_fwd}', flush=True)
        # blind rule: no metric values in stdout
        print(f'[selection] step {self.step} done ({", ".join(f"{d}: {len(r)}" for d, r in out.items())}), '
              f'{time.time() - t0:.0f}s', flush=True)

    def selection_files(self, dname, rows, step, ck, t0, **extra):
        s = self.cfg['selection']
        sel_dir = self.run_dir / f'selection_{dname}'
        sel_dir.mkdir(parents=True, exist_ok=True)
        with open(sel_dir / f'step_{step:07d}.jsonl', 'w') as f:
            for r in sorted(rows, key=lambda r: r.get('scene_idx', r.get('entry'))):
                f.write(json.dumps(dict(step=step, **r)) + '\n')
        if dname == 'inverse':
            summary = {str(k): aggregate(rows, k) for k in s['inverse']['ks']}
            primary = summary[str(s['inverse']['K'])]['crps_block_mean_m']
        else:
            summary = {}
            for c in SEL_COLUMNS:
                v = [r[c] for r in rows if r[c] is not None]
                summary[c] = float(np.mean(v)) if v else None
                summary[c + '_null_items'] = len(rows) - len(v)
            primary = summary['rmse_out_union']
        rec = dict(step=step, direction=dname, primary_metric=s[dname]['primary'], primary=primary,
                   K=s[dname]['K'], summary=summary, n=len(rows), seconds=round(time.time() - t0, 1),
                   time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **ck, **extra)
        b = self.best.get(dname)
        if primary is not None and (b is None or primary < b['primary']):
            self.best[dname] = dict(step=step, primary=primary, **ck)
            write_json(self.run_dir / f'best_selection_{dname}.json', self.best[dname])
        rec['best_so_far'] = self.best.get(dname)
        append_jsonl(self.run_dir / f'selection_{dname}.jsonl', rec)

    # ------------------------------------------------------------------ loop
    def status(self, state, **extra):
        if self.is_main:
            write_json(self.run_dir / 'STATUS.json', dict(state=state, step=self.step,
                       total_updates=self.cfg['optim']['total_updates'], best=self.best,
                       updated=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), host=os.uname().nodename, **extra))

    def fit(self, max_steps=None):
        cfg = self.cfg
        total = cfg['optim']['total_updates']
        stop_at = total if max_steps is None else min(total, self.step + max_steps)
        sel_steps = set(selection_steps(cfg))
        self.status('running')
        if self.is_main:
            print(f'trainable={self.n_trainable:,} world={self.world} directions={self.dirs} '
                  f'items={ {d: len(v) for d, v in self.items.items()} } start={self.step} stop={stop_at}', flush=True)
        acc, n_acc, t_last = torch.zeros(2, device=self.device), 0, time.time()
        while self.step < stop_at:
            loss, gn, lr, decay = self.train_step()
            acc += torch.stack([loss, gn])
            n_acc += 1
            if self.step % cfg['log_every'] == 0 or self.step == stop_at:
                torch.cuda.synchronize()
                vals = acc / n_acc
                if self.ddp:
                    dist.all_reduce(vals)
                    vals /= self.world
                dt = time.time() - t_last
                rec = dict(step=self.step, loss=float(vals[0]), grad_norm=float(vals[1]), lr=lr, ema_decay=decay,
                           step_seconds=dt / n_acc, imgs_per_s=n_acc * cfg['optim']['global_batch'] / dt,
                           groups=self.net.last_groups, max_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                           time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
                if not math.isfinite(rec['loss']):
                    raise FloatingPointError(f'non-finite loss at step {self.step}')
                if self.is_main:
                    append_jsonl(self.run_dir / 'train.jsonl', rec)
                    print(json.dumps(rec), flush=True)
                acc.zero_()
                n_acc, t_last = 0, time.time()
            if self.step in sel_steps:
                self.run_selection()
                t_last = time.time()
            if self.step % cfg['checkpoint']['every'] == 0 or self.step == stop_at or self.step in sel_steps:
                self.save()
                self.status('running')
                t_last = time.time()
        if self.select_at_end and self.step not in sel_steps:      # short pilots: one selection at the stop step
            self.run_selection()
            self.save()
        if self.pending_fwd and self.step >= total:            # last chance for deferred forward selections
            self.fwd_sel = self.forward_pack()
            if self.fwd_sel is not None:
                self.deferred_forward()
                self.save()
        self.status('done' if self.step >= total else 'stopped_early', pending_forward_selection=self.pending_fwd)
        if self.ddp:
            dist.barrier()


# ----------------------------------------------------------------------------- commands
def cmd_config(a):
    cfg = default_config(a.base, a.res, a.directions, a.condition_mode, a.seed, a.total, a.data_version, a.h_map)
    name = run_name(cfg)
    cfg['run_dir'] = str(T.CODE / 'runs' / 't12_edit' / name / f'seed_{a.seed}')
    out = Path(a.out_dir) / f'{name}__seed{a.seed}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, cfg)
    print(out, config_sha256(cfg))


def cmd_train(a):
    cfg = json.loads(Path(a.config).read_text())
    if a.log_every:
        cfg['log_every'] = a.log_every
    run_dir = Path(a.run_dir or cfg['run_dir'])
    tr = EditTrainer(cfg, run_dir, max_scenes=a.max_scenes)
    tr.no_save, tr.select_at_end = a.no_save, a.select_at_end
    if tr.node_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(run_dir / 'config.json', cfg)
    tr.fit(a.max_steps)


@torch.no_grad()
def cmd_samples(a):
    """Smoke figure input: K draws per scene from the run's EMA (latest.pt), one direction."""
    run_dir = Path(a.run_dir)
    cfg = json.loads((run_dir / 'config.json').read_text())
    tr = EditTrainer(cfg, run_dir, max_scenes=a.max_scenes)
    tr.swap_ema()
    keys = a.scenes.split(',')
    if a.direction == 'inverse':
        idx = [tr.inv_sel.scene_keys.index(k) for k in keys]
        chunk = np.stack([tr.inv_sel_items[tr.inv_sel_items[:, 0] == i][0] for i in idx])
        draws = tr.inverse_draws(chunk, a.K)[:, :, 0] * metrics_torch.HEIGHT_SCALE_M
        b = tr.inv_sel.batch(torch.as_tensor(chunk))
        out = dict(draws_m=draws.cpu().numpy(), gt_m=tr.inv_sel.height_raw[torch.as_tensor(idx)].float().cpu().numpy(),
                   input_rgb=render_inverse(b['condition'], cfg['condition_mode'], tr.L).cpu().numpy())
    else:
        idx = [tr.fwd_sel.keys.index(k) for k in keys]
        draws = tr.forward_draws(idx, a.K)
        sp = tr.fwd_sel
        h = torch.as_tensor(sp.heights[idx].astype(np.float32), device=tr.device)
        rc = torch.as_tensor(sp.tx_rc[idx], dtype=torch.float32, device=tr.device)
        out = dict(draws_dbm=draws.cpu().numpy(), gt_dbm=sp.P[idx].astype(np.float32),
                   input_rgb=render_forward_input(h, rc, tr.L, tr.hmax, tr.hmap).cpu().numpy())
    np.savez_compressed(a.out, scenes=np.array(keys), base=cfg['base'], res=cfg['res'], step=tr.step,
                        direction=a.direction, **out)
    print(a.out, flush=True)


def cmd_latents(a):
    """Inverse target latents for a config (t12_lora.cmd_latents with the config's heights / colour range)."""
    cfg = json.loads(Path(a.config).read_text())
    check_data_env(cfg)
    world, rank, device = T.dist_env()
    d, vb, res = cfg['data']['inverse'], SPECS[cfg['base']]['vae_base'], cfg['res']
    hmax, hmap = float(cfg['render']['h_max_m']), cfg['render'].get('h_map', 'linear')
    data = DS.CacheSplit(d['cache_dir'], d['train_split'])
    n = len(data) if not a.limit else min(a.limit, len(data))
    vae, L = T.load_vae(vb, device), T.load_luts(device)
    c, dn = vae.config.z_dim, T.BASES[vb]['down']
    shape = (n, N_D4, c, res // dn, res // dn)
    out = Path(d['latents'])
    if a.limit:
        out = out.with_name(out.stem + f'_first{a.limit}.npy')
    if out.resolve().parent == T.ART.resolve():
        raise SystemExit(f'{out}: t12_lora latents are written by t12_lora.py only')
    tmp = out.with_suffix('.tmp.npy')
    if int(os.environ.get('LOCAL_RANK', 0)) == 0:
        out.parent.mkdir(parents=True, exist_ok=True)
        np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16, shape=shape).flush()
    if world > 1:
        dist.barrier()
    arr = np.lib.format.open_memmap(tmp, mode='r+')
    t0 = time.time()
    mine = list(range(rank, n, world))
    for s0 in range(0, len(mine), a.scenes_per_batch):
        idx = mine[s0:s0 + a.scenes_per_batch]
        h = torch.from_numpy(DS.decode_height(np.asarray(data.height[idx], dtype=np.float32),
                                              d['height_decode']).astype(np.float32)).to(device)
        rgb = height_rgb(h[:, None], hmax, hmap, L)
        x = torch.stack([d4_apply(rgb, k) for k in range(N_D4)], 1).flatten(0, 1)
        with torch.no_grad():
            z = torch.cat([T.vae_encode(vae, vb, x[i:i + a.vae_batch], res) for i in range(0, len(x), a.vae_batch)])
        arr[idx] = z.view(len(idx), N_D4, *z.shape[1:]).half().cpu().numpy()
    arr.flush()
    del arr
    secs = torch.tensor([time.time() - t0], device=device)
    if world > 1:
        dist.all_reduce(secs, op=dist.ReduceOp.MAX)
        dist.barrier()
    if int(os.environ.get('LOCAL_RANK', 0)) == 0:      # node-local file: every node writes its own copy
        os.replace(tmp, out)
        write_json(out.with_suffix('.json'), dict(
            schema=SCHEMA, base=vb, revision=revision(cfg['base']), res=res, split=d['train_split'], n_scenes=n,
            shape=list(shape), dtype='float16', layout='[scene, d4 k, C, h, w], normalised (z - latents_mean) / latents_std',
            height_code='H2_turbo', height_max_m=hmax, height_map=hmap, height_decode=d['height_decode'],
            data_version=cfg.get('data_version'), luts_sha256=sha256_file(LUTS), cache_dir=d['cache_dir'],
            scene_keys_sha256=T.sha256_json(data.scene_keys[:n]), d4='txgeom.d4_apply on the encoded RGB at 256^2',
            world=world, seconds=round(float(secs[0]), 1), time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
        print(f'[latents] {out} {shape} {float(secs[0]):.0f} s', flush=True)
    if world > 1:
        dist.barrier()


@torch.no_grad()
def cmd_loadcheck(a):
    """Data smoke (v2 readiness): one training batch per direction through the training readers and renderings,
    the selection sets (sizes, subset), prompts; no model. Writes loadcheck.json and the rendered images."""
    cfg = json.loads(Path(a.config).read_text())
    check_data_env(cfg)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    L, g = T.load_luts(dev), np.random.default_rng(0)
    hmax, hmap = float(cfg['render']['h_max_m']), cfg['render'].get('h_map', 'linear')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep, imgs = dict(config=str(a.config), config_sha256=config_sha256(cfg), data_version=cfg.get('data_version'),
                     h_max_m=hmax, h_map=hmap, metrics_height_scale_m=metrics_torch.HEIGHT_SCALE_M,
                     r2m_data_version=common.DATA_VERSION, common_sha256=sha256_file(common.__file__),
                     datasets_sha256=sha256_file(DS.__file__)), {}
    if 'inverse' in cfg['directions']:
        d = cfg['data']['inverse']
        sp = GPUSplit(d['cache_dir'], d['train_split'], dev, cfg['condition_mode'], height_decode=d['height_decode'],
                      rssi_on_device=False)
        items = expand_items(len(sp.data), sp.data.index_pairs)
        it = items[np.sort(g.choice(len(items), min(a.n, len(items)), replace=False))]
        b = sp.batch(torch.from_numpy(it))
        hm = sp.height_raw[torch.as_tensor(it[:, 0], device=sp.height_raw.device)].float().to(dev)
        imgs['inverse_input'] = render_inverse(b['condition'].to(dev), cfg['condition_mode'], L)
        imgs['inverse_target'] = height_rgb(hm[:, None], hmax, hmap, L)
        rt = rgb_height(imgs['inverse_target'], hmax, hmap, L)[:, 0]
        sel = GPUSplit(d['cache_dir'], d['selection_split'], dev, cfg['condition_mode'], height_decode=d['height_decode'])
        sel_items = selection_items(cfg, sel, len(sel.data))
        lat = Path(d['latents'])
        rep['inverse'] = dict(
            train_scenes=len(sp.data), train_items=len(items), index_pairs=len(sp.data.index_pairs),
            batch_items=it.tolist(), batch_keys=[sp.scene_keys[i] for i in it[:, 0]],
            height_max_m_split=float(sp.height_raw.max()), share_gt100_split=float((sp.height_raw > 100).float().mean()),
            target_roundtrip_max_abs_m=float((rt - hm.clamp(0, hmax)).abs().max()),
            coverage_pct=T.coverage_of(b['observation_mask']), prompt=self_prompt(cfg, 'inverse', b),
            selection_scenes=len(sel.data), selection_items=len(sel_items),
            selection_scene_keys_sha256=T.sha256_json([sel.scene_keys[i] for i in sel_items[:, 0]]),
            latents=str(lat), latents_meta=json.loads(lat.with_suffix('.json').read_text()) if lat.with_suffix(
                '.json').exists() else None)
    if 'forward' in cfg['directions']:
        d = cfg['data']['forward']
        fc = FwdCache(d['cache_dir'], d['train_split'], dev)
        it = fc.items[np.sort(g.choice(len(fc.items), min(a.n, len(fc.items)), replace=False))]
        b = fc.batch(it)
        imgs['forward_input'] = render_forward_input(b['height_m'], b['tx_rc'], L, hmax, hmap)
        imgs['forward_target'] = render_power(b['target'], L)
        rep['forward'] = dict(train_items=len(fc.items), batch_items=it.tolist(),
                              height_max_m_batch=float(b['height_m'].max()),
                              target_dbm_range=[float(P_LO + 50 * b['target'].min()), float(P_LO + 50 * b['target'].max())],
                              prompt=self_prompt(cfg, 'forward', b))
        try:
            spk = SelectionPack(d['selection_pack'], d['selection_split'])
            rep['forward'].update(selection_entries=len(spk.keys), selection_pack_complete=spk.complete,
                                  selection_inputs_sha256=spk.inputs_sha256)
        except (FileNotFoundError, OSError) as e:
            rep['forward']['selection_pack_error'] = repr(e)
    np.savez_compressed(out / 'loadcheck_images.npz', **{k: v.cpu().numpy().astype(np.float16) for k, v in imgs.items()})
    write_json(out / 'loadcheck.json', rep)
    print('LOADCHECK OK', out / 'loadcheck.json', flush=True)


def self_prompt(cfg, direction, b):
    sec = cfg['prompt_sections'][direction]
    if direction == 'inverse':
        return prompt_template.render(sec, n_tx=1, coverage=T.coverage_of(b['observation_mask'])[0])
    return prompt_template.render(sec, tx_type='macro' if bool(b['macro'][0]) else 'micro',
                                  tx_height=int(round(float(b['tx_z'][0]))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('config')
    p.add_argument('--base', required=True, choices=list(SPECS))
    p.add_argument('--res', type=int, default=512)
    p.add_argument('--directions', nargs='+', required=True, choices=['inverse', 'forward'])
    p.add_argument('--condition-mode', default='power_mask', choices=['power_mask', 'mask_only'])
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--total', type=int, default=None)
    p.add_argument('--data-version', default='v1', choices=list(DATA))
    p.add_argument('--h-map', default='linear', choices=['linear', 'sqrt'], help='v2bench: G0 amendment 3 pick')
    p.add_argument('--out-dir', default=str(T.CODE / 'configs' / 't12_edit'))
    p = sub.add_parser('train')
    p.add_argument('--config', required=True)
    p.add_argument('--run-dir')
    p.add_argument('--max-steps', type=int)
    p.add_argument('--max-scenes', type=int, help='test only: restrict data to the first N scenes / entries')
    p.add_argument('--log-every', type=int)
    p.add_argument('--no-save', action='store_true')
    p.add_argument('--select-at-end', action='store_true', help='also run selection at the stop step (short pilots)')
    p = sub.add_parser('samples')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--direction', required=True, choices=['inverse', 'forward'])
    p.add_argument('--scenes', required=True)
    p.add_argument('--K', type=int, default=3)
    p.add_argument('--max-scenes', type=int)
    p.add_argument('--out', required=True)
    p = sub.add_parser('latents')
    p.add_argument('--config', required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--scenes-per-batch', type=int, default=1)
    p.add_argument('--vae-batch', type=int, default=8)
    p = sub.add_parser('loadcheck')
    p.add_argument('--config', required=True)
    p.add_argument('--n', type=int, default=8)
    p.add_argument('--out', required=True)
    a = ap.parse_args()
    {'config': cmd_config, 'train': cmd_train, 'samples': cmd_samples, 'latents': cmd_latents,
     'loadcheck': cmd_loadcheck}[a.cmd](a)


if __name__ == '__main__':
    main()
