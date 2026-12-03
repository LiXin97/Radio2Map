"""T12: a pretrained image generator (Qwen-Image / Qwen-Image-2.1) fine-tuned as the Radio2Map inverse model.

Design:
* target: heights painted with the G0 H2 turbo LUT (reports/t12/g0_luts.npz, v1 0-100 m linear), nearest-upsampled to
  the training resolution, VAE posterior mean, normalised with the VAE's latents_mean/std, packed like the pipeline.
  Inverse targets are precomputed for every (scene, D4 k) with D4 applied in pixel space (`latents` stage).
* condition: (Y, M) [or (0, M) for T12-mask] -> small conv encoder -> zero-init linear, added to the DiT's img_in
  output, one condition token per 16x16 px image token. Text: the shared template (prompt_template.py), embedded once
  per base (`text` stage).
* objective: flow matching, x_s = (1-s) x0 + s eps, v = eps - x0, MSE; s = the base's exponential dynamic shift of
  u ~ U(0,1) at the training sequence length; the DiT receives timestep = s.
* Training and selection: EpochSampler(items, 96, seed), D4 ks from noise_seed(seed, step) + 7919, (s, eps) from
  noise_seed(seed, step) * 64 + rank, cosine lr by update, EMA 0.9999 with warmup (trainable parameters only),
  selection every 8000 updates on the 637 selection scenes, K = 16, deployable draw seeds, scored with
  metrics_torch.scene_metrics / evaluation.aggregate. Sampling: the base's FlowMatchEulerDiscreteScheduler, 50 steps,
  no CFG; decoded heights through t12_g0.decode_height (same code as G0).

  python t12_lora.py text    --base qwen_image
  python t12_lora.py latents --base qwen_image --res 512 [--split train] [--limit N]     (torchrun for several GPUs)
  python t12_lora.py smoke   --base qwen_image --res 512 [--mode lora|full] [--no-grad-ckpt]
  torchrun --nproc_per_node=8 t12_lora.py train --config CFG [--max-steps N] [--run-dir DIR]
  python t12_lora.py config --base qwen_image --res 512 [--mode lora] [--condition-mode power_mask] [--seed 42]
  python t12_lora.py lowerbound --base qwen_image --res 512        (pre-registered GT-through-VAE reference row)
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
from common import append_jsonl, config_sha256, sha256_file, write_json  # noqa: E402
from datasets import CacheSplit, EpochSampler, GPUSplit, cfg_items, decode_height as raw_to_m, expand_items  # noqa: E402
from diffusion import sample_noise  # noqa: E402
from evaluation import SELECTION_SEED_BASE, aggregate, draw_seed  # noqa: E402
from metrics_torch import scene_metrics  # noqa: E402
from t12_g0 import LUTS, decode_height, encode_height  # noqa: E402
from train import atomic_save, dropout_seed, ema_decay_at, lr_at, noise_seed, selection_steps  # noqa: E402
from txgeom import d4_apply, d4_batch  # noqa: E402
import prompt_template  # noqa: E402

CODE = HERE.parent
MODELS = Path(os.environ.get('T12_MODELS', 'models'))   # node-local copy via env
ART = CODE / 'artifacts' / 't12'
SCHEMA = 'r2m-t12-lora-v1'
COND_PX, TOKEN_PX, N_D4 = 256, 16, 8
BASES = {
    'qwen_image': dict(dir='Qwen-Image', pipe='QwenImagePipeline', transformer='QwenImageTransformer2DModel',
                       vae='AutoencoderKLQwenImage', rgba=False, down=8, patch=2, text='pad',
                       lora=('to_q', 'to_k', 'to_v', 'to_out.0', 'add_q_proj', 'add_k_proj', 'add_v_proj', 'to_add_out',
                             'img_mlp.net.0.proj', 'img_mlp.net.2')),
    'qwen_image_21': dict(dir='Qwen-Image-2.1', pipe='QwenImage21Pipeline', transformer='QwenImage21Transformer2DModel',
                          vae='AutoencoderKLQwenImage21', rgba=True, down=16, patch=1, text='group',
                          lora=('to_q', 'to_k', 'to_v', 'to_out.0', 'img_mlp.proj', 'img_mlp.out', 'img_mlp.gate_layer')),
}
PROMPTS = {'power_mask': 'lora_inverse', 'mask_only': 'lora_inverse_posonly'}
HEIGHT_CODE = 'H2_turbo'


# ----------------------------------------------------------------------------- base adapters
def dist_env():
    world, rank, local = (int(os.environ.get(k, d)) for k, d in (('WORLD_SIZE', 1), ('RANK', 0), ('LOCAL_RANK', 0)))
    if world > 1 and not dist.is_initialized():
        dist.init_process_group('nccl')
    device = torch.device(f'cuda:{local}')
    torch.cuda.set_device(device)
    return world, rank, device


def revision(base):
    return (MODELS / BASES[base]['dir'] / 'HF_REVISION.txt').read_text().strip()


def load_vae(base, device):
    import diffusers
    vae = getattr(diffusers, BASES[base]['vae']).from_pretrained(str(MODELS / BASES[base]['dir']), subfolder='vae',
                                                                torch_dtype=torch.float32)
    vae = vae.to(device).eval().requires_grad_(False)
    c = vae.config.z_dim
    vae.t12_mean = torch.tensor(vae.config.latents_mean, device=device).view(1, c, 1, 1)
    vae.t12_std = torch.tensor(vae.config.latents_std, device=device).view(1, c, 1, 1)
    return vae


def vae_encode(vae, base, rgb01, res):
    """rgb [B,3,256,256] in [0,1] -> normalised posterior mean [B,C,res/down,res/down] (fp32, same path as G0)."""
    x = rgb01 if res == COND_PX else F.interpolate(rgb01, scale_factor=res // COND_PX, mode='nearest')
    x = x * 2 - 1
    if BASES[base]['rgba']:
        x = torch.cat([x, torch.ones_like(x[:, :1])], 1)
    z = vae.encode(x.unsqueeze(2)).latent_dist.mode()[:, :, 0]
    return (z - vae.t12_mean) / vae.t12_std


def vae_decode(vae, z_norm, res, chunk):
    """normalised latents -> rgb [B,3,256,256] in [0,1] (2x2 mean back to 256 at 512, as in G0)."""
    out = []
    for s in range(0, len(z_norm), chunk):
        z = z_norm[s:s + chunk].float() * vae.t12_std + vae.t12_mean
        y = vae.decode(z.unsqueeze(2)).sample[:, :3, 0]
        rgb = ((y.clamp(-1, 1) + 1) / 2).float()
        out.append(F.avg_pool2d(rgb, res // COND_PX) if res != COND_PX else rgb)
    return torch.cat(out)


def pack(z, base):
    """[B,C,H,W] latents -> [B,tokens,C*p*p] as the pipeline's _pack_latents (row-major over the token grid)."""
    b, c, h, w = z.shape
    if BASES[base]['patch'] == 1:
        return z.reshape(b, c, h * w).transpose(1, 2)
    z = z.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5)
    return z.reshape(b, (h // 2) * (w // 2), c * 4)


def unpack(x, base, h, w):
    b, n, ch = x.shape
    if BASES[base]['patch'] == 1:
        return x.transpose(1, 2).reshape(b, ch, h, w)
    c = ch // 4
    return x.view(b, h // 2, w // 2, c, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)


def load_luts(device):
    z = np.load(LUTS)
    return {k: torch.from_numpy(z[k]).to(device) for k in z.files}


def flow_scheduler(base):
    from diffusers import FlowMatchEulerDiscreteScheduler
    return FlowMatchEulerDiscreteScheduler.from_pretrained(str(MODELS / BASES[base]['dir']), subfolder='scheduler')


def shift_mu(sched, seq_len):
    c = sched.config
    m = (c.max_shift - c.base_shift) / (c.max_image_seq_len - c.base_image_seq_len)
    return seq_len * m + c.base_shift - m * c.base_image_seq_len


def train_sigma(u, mu):
    """Exponential time shift of the scheduler (sigma exponent 1) applied to u ~ U(0,1)."""
    return math.exp(mu) / (math.exp(mu) + (1 / u - 1))


def sample_sigmas(sched, steps, mu, device):
    """The pipeline's inference sigmas (linspace(1, 1/steps), dynamic shift, shift_terminal stretch) + final 0."""
    sched.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), mu=mu, device=device)
    return sched.sigmas.float().to(device)


# ----------------------------------------------------------------------------- model
class CondEncoder(nn.Module):
    """[B,C,256,256] condition -> [B,grid*grid,hidden] tokens; the output linear starts at zero (base unchanged)."""

    def __init__(self, in_ch, hidden, grid, width=64):
        super().__init__()
        n_down = int(round(math.log2(COND_PX // grid)))
        layers, c = [nn.Conv2d(in_ch, width, 3, padding=1), nn.SiLU()], width
        for _ in range(n_down):
            c2 = min(2 * c, 512)
            layers += [nn.Conv2d(c, c2, 3, stride=2, padding=1), nn.GroupNorm(32, c2), nn.SiLU()]
            c = c2
        layers += [nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(32, c), nn.SiLU()]
        self.body = nn.Sequential(*layers)
        self.out = nn.Linear(c, hidden)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, cond):
        return self.out(self.body(cond).flatten(2).transpose(1, 2))


class ImgInWithCond(nn.Module):
    """Wraps the DiT's img_in; adds the condition tokens set by T12Net for the current forward."""

    def __init__(self, img_in):
        super().__init__()
        self.img_in = img_in
        self.extra = None

    def forward(self, x):
        y = self.img_in(x)
        return y if self.extra is None else y + self.extra.to(y.dtype)


class T12Net(nn.Module):
    def __init__(self, transformer, cond_enc, base, grid):
        super().__init__()
        self.transformer, self.cond_enc, self.base, self.grid = transformer, cond_enc, base, grid

    def _call(self, x, extra, sigma, txt, txt_mask=None):
        b, g = x.shape[0], self.grid
        kw = dict(hidden_states=x, encoder_hidden_states=txt, encoder_hidden_states_mask=txt_mask, timestep=sigma,
                  img_shapes=[[(1, g, g)]] * b, return_dict=False)
        if self.base == 'qwen_image_21':      # t2i layout: text slots, then one image slot per 2x2 target tokens
            kw['img_mask'] = torch.cat([torch.zeros(b, txt.shape[1], dtype=torch.bool, device=x.device),
                                        torch.ones(b, g * g // 4, dtype=torch.bool, device=x.device)], 1)
        self.transformer.img_in.extra = extra
        try:
            out = self.transformer(**kw)[0]
        finally:
            self.transformer.img_in.extra = None
        return out[:, -x.shape[1]:]

    def forward(self, x, cond, sigma, txt, txt_mask):
        """Qwen-Image ('pad'): right-padded text + key mask, one call (fp32 test 10/11: equals the unpadded call to
        1.7e-6 relative; same number of collectives on every rank, as FSDP needs). Qwen-Image-2.1 ('group'): padding
        shifts its image positions (fp32: 57 % relative change), so samples are grouped by prompt length and each
        group runs unpadded (mask None), exactly as the pipeline runs one prompt. One DDP forward either way."""
        extra = self.cond_enc(cond)
        if BASES[self.base]['text'] == 'pad':
            self.last_groups = 1
            return self._call(x, extra, sigma, txt, txt_mask)
        lens = txt_mask.sum(1)
        groups = torch.unique(lens).tolist()
        self.last_groups = len(groups)
        if len(groups) == 1:
            return self._call(x, extra, sigma, txt[:, :groups[0]])
        out = None
        for n in groups:
            idx = (lens == n).nonzero().flatten()
            o = self._call(x[idx], extra[idx], sigma[idx], txt[idx, :n])
            if out is None:
                out = o.new_empty((x.shape[0], *o.shape[1:]))
            out[idx] = o
        return out


def build_model(cfg, device):
    """Frozen bf16 DiT (+ LoRA, or all DiT weights trainable in fp32 for mode 'full') + condition encoder."""
    import diffusers
    base, spec = cfg['base'], BASES[cfg['base']]
    tr = getattr(diffusers, spec['transformer']).from_pretrained(str(MODELS / spec['dir']), subfolder='transformer',
                                                                 torch_dtype=torch.bfloat16)
    tr.requires_grad_(False)
    if cfg['mode'] == 'lora':
        from peft import LoraConfig
        lc = cfg['lora']
        tr.add_adapter(LoraConfig(r=lc['rank'], lora_alpha=lc['alpha'], init_lora_weights='gaussian',
                                  target_modules=list(spec['lora']), exclude_modules=lora_excluded(cfg) or None))
    elif cfg['mode'] == 'full':
        tr = tr.to(device).float().requires_grad_(True)     # fp32 master weights (sharded by FSDP when cfg['fsdp'])
    else:
        raise ValueError(cfg['mode'])
    if base == 'qwen_image' and tr.config.num_layers != 60:
        raise ValueError('lora_excluded assumes 60 blocks')
    if cfg.get('grad_ckpt', True):
        tr.enable_gradient_checkpointing()
    tr.img_in = ImgInWithCond(tr.img_in)
    hidden = tr.config.num_attention_heads * tr.config.attention_head_dim
    grid = cfg['res'] // TOKEN_PX
    cond_enc = CondEncoder(2, hidden, grid, cfg['cond_encoder']['width'])
    net = T12Net(tr, cond_enc, base, grid).to(device)
    for p in net.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return net


def lora_excluded(cfg):
    """Qwen-Image's last block discards its text stream, so its text-output path never reaches the loss (dry run
    10/11: to_add_out has no gradient; add_q_proj only feeds it). Kept out of LoRA so DDP sees no unused parameters."""
    if cfg['base'] != 'qwen_image':
        return []
    last = 59
    return [f'transformer_blocks.{last}.attn.to_add_out', f'transformer_blocks.{last}.attn.add_q_proj']


def local(p):
    """FSDP2 parameters are DTensors; EMA and swaps work on the local shard."""
    return p.to_local() if hasattr(p, 'to_local') else p


def trainable(net):
    return [(n, p) for n, p in net.named_parameters() if p.requires_grad]


# ----------------------------------------------------------------------------- text
def text_cache_path(base):
    return ART / f'text_{base}_v1.pt'


def cmd_text(args):
    import diffusers
    _, _, device = dist_env()
    spec = BASES[args.base]
    pipe = getattr(diffusers, spec['pipe']).from_pretrained(str(MODELS / spec['dir']), transformer=None, vae=None,
                                                            torch_dtype=torch.bfloat16)
    pipe.text_encoder.to(device)
    prompts = {name: [prompt_template.render(name, n_tx=args.n_tx, coverage=c) for c in range(101)]
               for name in PROMPTS.values()}
    embeds, t0 = {}, time.time()
    for name, ps in prompts.items():
        for p in ps:
            if p in embeds:
                continue
            with torch.no_grad():
                out = pipe.encode_prompt(prompt=[p], device=device)
            emb, mask = out[0], out[1]
            if mask is not None and not bool(mask.all()):
                raise RuntimeError('single-prompt embedding came back padded')
            embeds[p] = emb[0].to(torch.bfloat16).cpu()
    lens = sorted({int(e.shape[0]) for e in embeds.values()})
    out = dict(schema=SCHEMA, base=args.base, revision=revision(args.base), n_tx=args.n_tx, prompts=prompts,
               embeds=embeds, template_sha256=sha256_file(prompt_template.ART / 'prompt_template_v1.txt'),
               token_lengths=lens, seconds=round(time.time() - t0, 1),
               peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    ART.mkdir(parents=True, exist_ok=True)
    tmp = text_cache_path(args.base).with_suffix('.tmp')
    torch.save(out, tmp)
    os.replace(tmp, text_cache_path(args.base))
    print(f'{len(embeds)} prompts, token lengths {lens}, dim {next(iter(embeds.values())).shape[-1]}, '
          f'{out["seconds"]} s, peak {out["peak_mem_gb"]:.1f} GB -> {text_cache_path(args.base)}', flush=True)


class TextBank:
    """coverage % -> cached prompt embedding of the run's template section; batches are right-padded with a mask."""

    def __init__(self, base, condition_mode, device):
        tc = torch.load(text_cache_path(base), map_location='cpu', weights_only=False)
        self.sha = sha256_file(text_cache_path(base))
        self.embeds = [tc['embeds'][p].to(device) for p in tc['prompts'][PROMPTS[condition_mode]]]
        self.pad_len = max(e.shape[0] for e in self.embeds)     # fixed: one shape for every batch and rank

    def batch(self, coverage):
        es = [self.embeds[c] for c in coverage]
        n = self.pad_len
        txt = torch.stack([F.pad(e, (0, 0, 0, n - e.shape[0])) for e in es])
        mask = torch.stack([torch.arange(n, device=txt.device) < e.shape[0] for e in es]).long()
        return txt, mask


def coverage_of(mask):
    """mask [B,1,H,W] -> shared-template coverage % per item (prompt_template.coverage_pct)."""
    return [prompt_template.coverage_pct(m) for m in mask[:, 0].bool().cpu().numpy()]


# ----------------------------------------------------------------------------- target latents
def latents_path(base, res, split, limit=None):
    return ART / (f'latents_{base}_{res}_{split}' + (f'_first{limit}' if limit else '') + '.npy')


def cmd_latents(args):
    world, rank, device = dist_env()
    data = CacheSplit(args.cache_dir, args.split)
    n = len(data) if not args.limit else min(args.limit, len(data))
    vae = load_vae(args.base, device)
    L = load_luts(device)
    c, d = vae.config.z_dim, BASES[args.base]['down']
    shape = (n, N_D4, c, args.res // d, args.res // d)
    out = latents_path(args.base, args.res, args.split, args.limit)
    tmp = out.with_suffix('.tmp.npy')
    if rank == 0:
        ART.mkdir(parents=True, exist_ok=True)
        np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float16, shape=shape).flush()
    if world > 1:
        dist.barrier()
    arr = np.lib.format.open_memmap(tmp, mode='r+')
    t0, done = time.time(), 0
    mine = list(range(rank, n, world))
    for s0 in range(0, len(mine), args.scenes_per_batch):
        idx = mine[s0:s0 + args.scenes_per_batch]
        h = torch.from_numpy(raw_to_m(np.asarray(data.height[idx], dtype=np.float32), 'int8_as_uint8')).to(device)
        rgb = encode_height(HEIGHT_CODE, h[:, None], L)                                  # [b,3,256,256]
        x = torch.stack([d4_apply(rgb, k) for k in range(N_D4)], 1).flatten(0, 1)       # [b*8,3,256,256]
        with torch.no_grad():
            z = torch.cat([vae_encode(vae, args.base, x[i:i + args.vae_batch], args.res)
                           for i in range(0, len(x), args.vae_batch)])
        arr[idx] = z.view(len(idx), N_D4, *z.shape[1:]).half().cpu().numpy()
        done += len(idx)
        if rank == 0 and (s0 // args.scenes_per_batch) % 50 == 0:
            print(f'[latents] rank0 {done}/{len(mine)} scenes, {(time.time() - t0) / done:.2f} s/scene, '
                  f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB', flush=True)
    arr.flush()
    del arr
    stats = torch.tensor([time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30], device=device)
    if world > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        dist.barrier()
    if rank == 0:
        os.replace(tmp, out)
        write_json(out.with_suffix('.json'), dict(
            schema=SCHEMA, base=args.base, revision=revision(args.base), res=args.res, split=args.split, n_scenes=n,
            shape=list(shape), dtype='float16', layout='[scene, d4 k, C, h, w], normalised (z - latents_mean) / latents_std',
            height_code=HEIGHT_CODE, height_max_m=100, luts_sha256=sha256_file(LUTS), cache_dir=str(args.cache_dir),
            scene_keys_sha256=sha256_json(data.scene_keys[:n]), d4='txgeom.d4_apply on the encoded RGB at 256^2',
            world=world, seconds=round(float(stats[0]), 1), peak_mem_gb=round(float(stats[1]), 2),
            time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
        print(f'[latents] {out} {shape} {float(stats[0]):.0f} s, peak {float(stats[1]):.1f} GB', flush=True)


def sha256_json(obj):
    import hashlib
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


# ----------------------------------------------------------------------------- trainer
def default_config(base, res, mode='lora', condition_mode='power_mask', seed=42, latents=None):
    return {
        'schema': SCHEMA, 'base': base, 'revision': revision(base), 'res': res, 'mode': mode,
        'condition_mode': condition_mode, 'prompt_section': PROMPTS[condition_mode], 'height_code': HEIGHT_CODE,
        'height_max_m': 100, 'train_seed': seed,
        'grad_ckpt': (base == 'qwen_image' and res == 512) or mode == 'full',     # smoke 10/11: QI 512 OOMs without
        'fsdp': mode == 'full' and base == 'qwen_image',                          # 20.7 B params: one GPU cannot hold
        'lora': {'rank': 64, 'alpha': 64, 'targets': list(BASES[base]['lora']), 'excluded': lora_excluded({'base': base})},
        'cond_encoder': {'width': 64},
        'data': {'cache_dir': '/tmp/r2m_cache/v1', 'train_split': 'train', 'selection_split': 'model_selection',
                 'height_decode': 'int8_as_uint8', 'selection_tx': 1, 'selection_traj': 0, 'augmentation': 'd4',
                 'latents': str(latents or latents_path(base, res, 'train'))},
        'optim': {'global_batch': 96, 'lr': 1e-4, 'min_lr': 1e-6, 'betas': [0.9, 0.999], 'weight_decay': 0.0,
                  'grad_clip': 1.0, 'warmup_updates': 0, 'schedule': 'cosine by update', 'precision': 'bf16',
                  'total_updates': 80000},
        'ema': {'decay': 0.9999, 'warmup': True, 'rule': 'decay_t = min(0.9999, (1+t)/(10+t))'},
        'selection': {'K': 16, 'ks': [1, 4, 5, 16], 'sampler': {'steps': 50}, 'seed_base': SELECTION_SEED_BASE,
                      'rows_per_batch': 64, 'vae_chunk': 8, 'every': 8000},
        'checkpoint': {'every': 2000}, 'log_every': 100,
    }


class T12Trainer:
    def __init__(self, cfg, run_dir, max_scenes=None):
        self.cfg, self.run_dir = cfg, Path(run_dir)
        self.world, self.rank, self.device = dist_env()
        self.ddp, self.is_main = self.world > 1, self.rank == 0
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.ckpt_dir = self.run_dir / 'checkpoints'
        o, d, base = cfg['optim'], cfg['data'], cfg['base']
        if o['global_batch'] % self.world:
            raise ValueError('global batch must divide by world size')
        if cfg['height_max_m'] != 100 or cfg['height_code'] != HEIGHT_CODE:
            raise ValueError('v1 target is H2 turbo 0-100 m (amendment 3 / v2 not wired yet)')
        self.base, self.res = base, cfg['res']
        self.lat_hw = cfg['res'] // BASES[base]['down']
        # data: the FullC stream (all (scene, tx, traj) items of the train split)
        self.train = GPUSplit(d['cache_dir'], d['train_split'], self.device, cfg['condition_mode'],
                              height_decode=d['height_decode'], rssi_on_device=False)
        self.items = expand_items(len(self.train.data), self.train.data.index_pairs)
        lmeta = json.loads(Path(d['latents']).with_suffix('.json').read_text())
        if lmeta['base'] != base or lmeta['res'] != self.res or lmeta['luts_sha256'] != sha256_file(LUTS):
            raise ValueError(f'latents {d["latents"]} do not match the config')
        if lmeta['scene_keys_sha256'] != sha256_json(self.train.scene_keys[:lmeta['n_scenes']]):
            raise ValueError('latents scene order differs from the cache')
        if lmeta['n_scenes'] < len(self.train.data):        # smoke only: restrict the stream to the encoded scenes
            if max_scenes is None:
                raise ValueError('latents cover only part of the split; full runs need all scenes')
            self.items = self.items[self.items[:, 0] < lmeta['n_scenes']]
        self.lat = torch.from_numpy(np.array(np.load(d['latents'], mmap_mode='r'))).to(self.device)   # fp16 on device
        self.sampler = EpochSampler(len(self.items), o['global_batch'], cfg['train_seed'])
        self.sel = GPUSplit(d['cache_dir'], d['selection_split'], self.device, cfg['condition_mode'],
                            height_decode=d['height_decode'])
        n_sel = len(self.sel.data) if max_scenes is None else min(max_scenes, len(self.sel.data))
        self.sel_items = cfg_items(cfg, n_sel)
        self.text = TextBank(base, cfg['condition_mode'], self.device)
        self.sched = flow_scheduler(base)
        self.mu = shift_mu(self.sched, (self.res // TOKEN_PX) ** 2)
        self.L = load_luts(self.device)
        self.vae = None        # loaded on first selection (decoder only needed there)

        torch.manual_seed(cfg['train_seed'])
        self.net = build_model(cfg, self.device)
        self.fsdp = bool(cfg.get('fsdp'))
        if self.fsdp:
            if BASES[base]['text'] != 'pad':
                raise ValueError('FSDP needs one transformer call per rank (text mode pad)')
            from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
            mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
            for blk in self.net.transformer.transformer_blocks:
                fully_shard(blk, mp_policy=mp)
            fully_shard(self.net, mp_policy=mp)
        self.no_save = False
        self.params = trainable(self.net)
        self.ema = [local(p).detach().clone() for _, p in self.params]
        self.opt = torch.optim.AdamW([p for _, p in self.params], lr=o['lr'], betas=tuple(o['betas']),
                                     weight_decay=o['weight_decay'], fused=True)
        self.step, self.best = 0, None
        latest = self.ckpt_dir / 'latest.pt'
        if latest.exists():
            if self.fsdp:
                raise NotImplementedError('sharded resume not wired yet')
            self.load(latest)
        self.model = (torch.nn.parallel.DistributedDataParallel(self.net, device_ids=[self.device.index],
                                                                gradient_as_bucket_view=True)
                      if self.ddp and not self.fsdp else self.net)
        self.n_trainable = sum(p.numel() for _, p in self.params)
        self.n_total = sum(p.numel() for p in self.net.parameters())

    # ------------------------------------------------------------------ state
    def state(self):
        return dict(schema=SCHEMA, step=self.step, config_sha256=config_sha256(self.cfg), best=self.best,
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
        self.opt.load_state_dict(ck['optimizer'])
        self.step, self.best = int(ck['step']), ck['best']
        if self.is_main:
            print(f'resumed from {path} at step {self.step}', flush=True)

    def save(self):
        if self.no_save:
            return
        if self.fsdp:
            raise NotImplementedError('sharded checkpoints not wired yet (FSDP smoke runs use --no-save)')
        if self.is_main:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            atomic_save(self.state(), self.ckpt_dir / 'latest.pt')
        if self.ddp:
            dist.barrier()

    # ------------------------------------------------------------------ one update
    def train_step(self):
        cfg, step = self.cfg, self.step
        gb, seed = cfg['optim']['global_batch'], cfg['train_seed']
        lr = lr_at(step, cfg)
        for g in self.opt.param_groups:
            g['lr'] = lr
        it = self.items[self.sampler.indices(step, self.rank, self.world)]
        batch = self.train.batch(torch.from_numpy(it))
        ag = torch.Generator().manual_seed(noise_seed(seed, step) + 7919)
        ks = torch.randint(0, N_D4, (gb,), generator=ag)[self.rank::self.world]
        batch = d4_batch(batch, ks.to(self.device))
        cond = batch['condition']
        x0 = pack(self.lat[torch.from_numpy(it[:, 0]).to(self.device), ks.to(self.device)].float(), self.base)
        txt, txt_mask = self.text.batch(coverage_of(batch['observation_mask']))
        gen = torch.Generator(device=self.device).manual_seed(noise_seed(seed, step) * 64 + self.rank)
        u = torch.rand(len(it), generator=gen, device=self.device)
        eps = torch.randn(x0.shape, generator=gen, device=self.device)
        sigma = train_sigma(u, self.mu)
        s = sigma.view(-1, 1, 1)
        xt = (1 - s) * x0 + s * eps
        torch.manual_seed(dropout_seed(seed, step, self.rank))
        self.net.train()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            pred = self.model(xt, cond, sigma, txt, txt_mask)
        loss = F.mse_loss(pred.float(), eps - x0)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([p for _, p in self.params], cfg['optim']['grad_clip'])
        gn = gn.full_tensor() if hasattr(gn, 'full_tensor') else gn
        self.opt.step()
        decay = ema_decay_at(step, cfg)
        with torch.no_grad():
            torch._foreach_lerp_(self.ema, [local(p).detach() for _, p in self.params], 1.0 - decay)
        self.step += 1
        return loss.detach(), gn.detach(), lr, decay

    # ------------------------------------------------------------------ sampling / selection
    @torch.no_grad()
    def sample(self, cond, coverage, seeds):
        """Euler on the base's inference sigmas from per-draw seeded noise -> heights normalised by 100 [n,1,256,256]."""
        c = self.lat.shape[2]
        noise = sample_noise((len(seeds), c, self.lat_hw, self.lat_hw), seeds, self.device)
        x = pack(noise, self.base)
        txt, txt_mask = self.text.batch(coverage)
        sig = sample_sigmas(self.sched, self.cfg['selection']['sampler']['steps'], self.mu, self.device)
        self.net.eval()
        for i in range(len(sig) - 1):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                v = self.net(x, cond, sig[i].expand(len(x)), txt, txt_mask)
            x = x + (sig[i + 1] - sig[i]) * v.float()
        if self.vae is None:
            self.vae = load_vae(self.base, self.device)
        rgb = vae_decode(self.vae, unpack(x, self.base, self.lat_hw, self.lat_hw), self.res,
                         self.cfg['selection']['vae_chunk'])
        h, _ = decode_height(HEIGHT_CODE, rgb, self.L)
        return h / 100.0

    def swap_ema(self):
        with torch.no_grad():
            for (_, p), e in zip(self.params, self.ema):
                lp = local(p)
                tmp = lp.detach().clone()
                lp.copy_(e)
                e.copy_(tmp)

    @torch.no_grad()
    def selection_rows(self, items, timing=None):
        s = self.cfg['selection']
        K, ks = s['K'], tuple(s['ks'])
        per = max(1, s['rows_per_batch'] // K)
        rows = []
        for start in range(0, len(items), per):
            t0 = time.time()
            chunk = torch.as_tensor(items[start:start + per])
            batch = self.sel.batch(chunk)
            cond = batch['condition'].repeat_interleave(K, dim=0)
            cov = [c for c in coverage_of(batch['observation_mask']) for _ in range(K)]
            seeds = [draw_seed(s['seed_base'], int(sc), k) for sc in chunk[:, 0].tolist() for k in range(K)]
            draws = self.sample(cond, cov, seeds).view(len(chunk), K, 1, COND_PX, COND_PX)
            for j, (sc, tx, tr) in enumerate(chunk[:, :3].tolist()):
                m = scene_metrics(draws[j], self.sel.height_raw[sc], ks=ks)
                rows.append(dict(scene_idx=sc, scene_key=self.sel.scene_keys[sc], tx_ids=[tx], trajectory_ids=[tr],
                                 metrics={str(k): v for k, v in m.items()}))
            if timing is not None:
                torch.cuda.synchronize()
                timing.append(dict(conditions=len(chunk), rows=len(chunk) * K, seconds=time.time() - t0))
        return rows

    def run_selection(self):
        s = self.cfg['selection']
        t0 = time.time()
        self.swap_ema()
        try:
            rows = self.selection_rows(self.sel_items[self.rank::self.world])
        finally:
            self.swap_ema()
        if self.ddp:
            gathered = [None] * self.world
            dist.all_gather_object(gathered, rows)
            rows = [r for part in gathered for r in part]
        rows.sort(key=lambda r: r['scene_idx'])
        secs = time.time() - t0
        if not self.is_main:
            return None
        sel_dir = self.run_dir / 'selection'
        sel_dir.mkdir(parents=True, exist_ok=True)
        with open(sel_dir / f'step_{self.step:07d}.jsonl', 'w') as f:
            for r in rows:
                f.write(json.dumps(dict(step=self.step, **r)) + '\n')
        ema_path = self.ckpt_dir / f'ema_step_{self.step:07d}.pt'
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        atomic_save(dict(schema=SCHEMA, step=self.step, config_sha256=config_sha256(self.cfg),
                         ema={n: e for (n, _), e in zip(self.params, self.ema)}), ema_path)
        summary = {str(k): aggregate(rows, k) for k in s['ks']}
        primary = summary[str(s['K'])]['crps_block_mean_m']
        rec = dict(step=self.step, K=s['K'], primary_metric=f"crps_block_mean_m@K{s['K']}", primary=primary,
                   summary=summary, seconds=round(secs, 1), ema_checkpoint=str(ema_path.relative_to(self.run_dir)),
                   ema_checkpoint_sha256=sha256_file(ema_path), selection_scenes=len(rows),
                   time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        if self.best is None or primary < self.best['primary']:
            self.best = dict(step=self.step, primary=primary, ema_checkpoint=rec['ema_checkpoint'],
                             ema_checkpoint_sha256=rec['ema_checkpoint_sha256'])
            write_json(self.run_dir / 'best_selection.json', self.best)
        rec['best_so_far'] = self.best
        append_jsonl(self.run_dir / 'selection.jsonl', rec)
        # no metric values in logs/stdout (selection numbers are archived, read only when the protocol allows)
        print(f'[selection] step {self.step} done, {len(rows)} conditions, {secs:.0f}s -> selection.jsonl', flush=True)
        return rec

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
            print(f'trainable={self.n_trainable:,} total={self.n_total:,} world={self.world} items={len(self.items):,} '
                  f'start={self.step} stop={stop_at}', flush=True)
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
                           max_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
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
        self.status('done' if self.step >= total else 'stopped_early')
        if self.ddp:
            dist.barrier()


# ----------------------------------------------------------------------------- commands
def cmd_train(args):
    cfg = json.loads(Path(args.config).read_text())
    run_dir = Path(args.run_dir or cfg['run_dir'])
    tr = T12Trainer(cfg, run_dir)
    tr.no_save = args.no_save
    if tr.is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(run_dir / 'config.json', cfg)
    tr.fit(args.max_steps)


def cmd_smoke(args):
    """One GPU at the per-rank batch of the 8-GPU run: step time / peak memory, then one selection chunk."""
    lat = latents_path(args.base, args.res, 'train', args.limit)
    cfg = default_config(args.base, args.res, args.mode, args.condition_mode, latents=lat)
    if args.no_grad_ckpt:
        cfg['grad_ckpt'] = False
    if args.grad_ckpt:
        cfg['grad_ckpt'] = True
    cfg['fsdp'] = False                                   # single-GPU smoke
    cfg['optim']['global_batch'] = cfg['optim']['global_batch'] // 8         # per-rank batch of the 8-GPU run
    cfg['log_every'] = 1
    cfg['selection']['rows_per_batch'] = args.rows_per_batch
    tag = f'{args.base}_{args.res}_{args.mode}_{"ckpt" if cfg["grad_ckpt"] else "nockpt"}'
    run_dir = Path(args.out) / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    rep = dict(tag=tag, argv=sys.argv, models=str(MODELS), base=args.base, res=args.res, mode=args.mode, grad_ckpt=cfg['grad_ckpt'],
               per_gpu_batch=cfg['optim']['global_batch'], host=os.uname().nodename,
               time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    t0 = time.time()
    tr = T12Trainer(cfg, run_dir, max_scenes=args.limit)
    rep.update(load_seconds=round(time.time() - t0, 1), trainable_params=tr.n_trainable, total_params=tr.n_total,
               mem_after_load_gb=torch.cuda.memory_allocated() / 2 ** 30)
    torch.cuda.reset_peak_memory_stats()
    times, losses, ngroups = [], [], []
    for i in range(args.steps):
        torch.cuda.synchronize()
        t = time.time()
        loss, gn, _, _ = tr.train_step()
        torch.cuda.synchronize()
        times.append(time.time() - t)
        losses.append(float(loss))
        ngroups.append(tr.net.last_groups)
        print(f'[smoke] step {i} loss {losses[-1]:.4f} gn {float(gn):.3f} {times[-1]:.2f}s groups {ngroups[-1]}', flush=True)
    st = sorted(times[3:]) or times
    rep.update(step_seconds_median=st[len(st) // 2], step_seconds_mean=sum(times[3:] or times) / len(times[3:] or times),
               step_seconds_all=[round(x, 3) for x in times], prompt_groups_per_step=ngroups, losses=losses,
               train_peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
    rep['gpu_hours_per_run_80k_8gpu'] = round(rep['step_seconds_mean'] * tr.cfg['optim']['total_updates'] * 8 / 3600, 1)
    if args.selection:
        torch.cuda.reset_peak_memory_stats()
        timing = []
        rows = tr.selection_rows(tr.sel_items[:args.selection_conditions], timing=timing)
        per_row = sum(x['seconds'] for x in timing[1:] or timing) / sum(x['rows'] for x in timing[1:] or timing)
        n_rows = 637 * cfg['selection']['K']
        rep.update(selection_timing=timing, selection_seconds_per_row=per_row,
                   selection_gpu_hours_per_round=round(per_row * n_rows / 3600, 2),
                   selection_wall_hours_per_round_8gpu=round(per_row * n_rows / 8 / 3600, 2),
                   selection_rounds=len(selection_steps(default_config(args.base, args.res))),
                   selection_peak_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30,
                   selection_rows_scored=len(rows))     # metric values not reported: protocol lock is 'selection unseen'
    write_json(run_dir / 'smoke.json', rep)
    print(json.dumps({k: v for k, v in rep.items() if k not in ('step_seconds_all', 'losses', 'selection_timing')}),
          flush=True)


@torch.no_grad()
def cmd_samples(args):
    """Smoke sample figure input: EMA weights of a (short) run, K deployable draws for named selection scenes."""
    run_dir = Path(args.run_dir)
    cfg = json.loads((run_dir / 'config.json').read_text())
    tr = T12Trainer(cfg, run_dir)              # resumes latest.pt (model, EMA, step)
    keys = args.scenes.split(',')
    idx = [tr.sel.scene_keys.index(k) for k in keys]
    items = torch.as_tensor(cfg_items(cfg, len(tr.sel.data))[idx])
    batch = tr.sel.batch(items)
    K = args.K
    tr.swap_ema()
    seeds = [draw_seed(cfg['selection']['seed_base'], int(sc), k) for sc in items[:, 0].tolist() for k in range(K)]
    cov = [c for c in coverage_of(batch['observation_mask']) for _ in range(K)]
    draws = tr.sample(batch['condition'].repeat_interleave(K, dim=0), cov, seeds)
    tr.swap_ema()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, scenes=np.array(keys), step=tr.step, base=cfg['base'], res=cfg['res'],
                        draws_m=(draws.view(len(keys), K, 256, 256) * 100).cpu().numpy().astype(np.float32),
                        gt_m=tr.sel.height_raw[torch.as_tensor(idx, device=tr.device)].clamp(0, 100).cpu().numpy(),
                        power=batch['condition'][:, 0].cpu().numpy(), mask=batch['observation_mask'][:, 0].cpu().numpy(),
                        seeds=np.array(seeds))
    print(out, 'step', tr.step)


def run_name(cfg):
    return f"{cfg['base']}_{cfg['res']}_{cfg['mode']}_{cfg['condition_mode']}"


def cmd_config(args):
    cfg = default_config(args.base, args.res, args.mode, args.condition_mode, args.seed)
    cfg['run_dir'] = str(CODE / 'runs' / 't12' / run_name(cfg) / f'seed_{args.seed}')
    out = Path(args.out) / f'{run_name(cfg)}__seed{args.seed}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, cfg)
    print(out, config_sha256(cfg))


@torch.no_grad()
def cmd_lowerbound(args):
    """Pre-registered reference row: GT heights -> H2 turbo -> VAE round trip at the training resolution -> decode,
    scored as K identical draws with the selection metric (the floor any model of this pipeline can reach)."""
    world, rank, device = dist_env()
    data = GPUSplit(args.cache_dir, args.split, device, 'mask_only')
    items = cfg_items({'data': {'selection_tx': 1, 'selection_traj': 0}}, len(data.data))[rank::world]
    vae, L = load_vae(args.base, device), load_luts(device)
    rows = []
    for s0 in range(0, len(items), args.batch):
        chunk = items[s0:s0 + args.batch]
        h = data.height_raw[torch.as_tensor(chunk[:, 0], device=device)][:, None]
        z = vae_encode(vae, args.base, encode_height(HEIGHT_CODE, h, L), args.res)
        hp, _ = decode_height(HEIGHT_CODE, vae_decode(vae, z, args.res, args.batch), L)
        for j, (sc, tx, tr) in enumerate(chunk[:, :3].tolist()):
            m = scene_metrics((hp[j:j + 1] / 100.0).expand(args.K, 1, -1, -1), data.height_raw[sc], ks=(args.K,))
            rows.append(dict(scene_idx=sc, scene_key=data.scene_keys[sc], tx_ids=[tx], trajectory_ids=[tr],
                             metrics={str(k): v for k, v in m.items()}))
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, rows)
        rows = [r for part in gathered for r in part]
    if rank == 0:
        rows.sort(key=lambda r: r['scene_idx'])
        out = ART / f'lowerbound_{args.base}_{args.res}_{args.split}.json'
        write_json(out, dict(schema=SCHEMA, base=args.base, revision=revision(args.base), res=args.res,
                             split=args.split, K=args.K, summary=aggregate(rows, args.K), rows=rows,
                             time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())))
        print(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('text')
    p.add_argument('--base', choices=BASES, required=True)
    p.add_argument('--n-tx', type=int, default=1)
    p = sub.add_parser('latents')
    p.add_argument('--base', choices=BASES, required=True)
    p.add_argument('--res', type=int, choices=(256, 512), required=True)
    p.add_argument('--split', default='train')
    p.add_argument('--limit', type=int)
    p.add_argument('--cache-dir', default='/tmp/r2m_cache/v1')
    p.add_argument('--scenes-per-batch', type=int, default=1)
    p.add_argument('--vae-batch', type=int, default=8, help='images per VAE encode call')
    p = sub.add_parser('smoke')
    p.add_argument('--base', choices=BASES, required=True)
    p.add_argument('--res', type=int, choices=(256, 512), required=True)
    p.add_argument('--mode', choices=('lora', 'full'), default='lora')
    p.add_argument('--condition-mode', choices=PROMPTS, default='power_mask')
    p.add_argument('--no-grad-ckpt', action='store_true')
    p.add_argument('--grad-ckpt', action='store_true')
    p.add_argument('--limit', type=int, default=64)
    p.add_argument('--steps', type=int, default=12)
    p.add_argument('--selection', action='store_true')
    p.add_argument('--selection-conditions', type=int, default=12)
    p.add_argument('--rows-per-batch', type=int, default=64)
    p.add_argument('--out', default='/tmp/t12/smoke')
    p = sub.add_parser('train')
    p.add_argument('--config', required=True)
    p.add_argument('--max-steps', type=int)
    p.add_argument('--run-dir')
    p.add_argument('--no-save', action='store_true', help='throughput / FSDP smoke: write no checkpoints')
    p = sub.add_parser('config')
    p.add_argument('--base', choices=BASES, required=True)
    p.add_argument('--res', type=int, choices=(256, 512), required=True)
    p.add_argument('--mode', choices=('lora', 'full'), default='lora')
    p.add_argument('--condition-mode', choices=PROMPTS, default='power_mask')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', default=str(CODE / 'configs' / 't12'))
    p = sub.add_parser('samples')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--scenes', required=True, help='comma-separated selection scene keys')
    p.add_argument('--K', type=int, default=3)
    p.add_argument('--out', required=True)
    p = sub.add_parser('lowerbound')
    p.add_argument('--base', choices=BASES, required=True)
    p.add_argument('--res', type=int, choices=(256, 512), required=True)
    p.add_argument('--split', default='model_selection')
    p.add_argument('--cache-dir', default='/tmp/r2m_cache/v1')
    p.add_argument('--K', type=int, default=16)
    p.add_argument('--batch', type=int, default=8)
    args = ap.parse_args()
    dict(text=cmd_text, latents=cmd_latents, smoke=cmd_smoke, train=cmd_train, config=cmd_config,
         lowerbound=cmd_lowerbound, samples=cmd_samples)[args.cmd](args)


if __name__ == '__main__':
    main()
