"""Prospective trainer for direct-height diffusion recipes.

Design notes:
* data: new scene-level splits (train / model_selection); calibration never used here.
* resume: every rank loads the same checkpoint (model, EMA, optimizer, step) before
  the DDP wrap; LR is a pure function of the step; the sample order, diffusion
  (t, eps) and dropout RNG are re-derived from (seed, step, rank) at every step,
  so a resumed run continues the identical stream. Verified by tests.
* selection: fixed selection scenes, fixed draw seeds, K=16, raw fixed-block CRPS
  at pre-declared update counts; not validation loss.
* EMA: selected/sampled weights are the EMA copy (fp32), with decay warmup.
* RNG separation: training streams are keyed by step; selection/eval draws use
  their own seeded generators and cannot perturb training.

Usage: python train.py --config <runnable config json> [--max-steps N] [--run-dir DIR]
       torchrun --nproc_per_node=2 train.py --config ...   (DDP)
"""
import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (append_jsonl, retry_io, code_hashes, config_sha256, environment_info, git_state, sha256_file,  # noqa: E402
                    snapshot_code, write_json, SPLIT_FILE, INDEX_FILE)
from datasets import (EpochSampler, GPUSplit, cfg_condition_channels, cfg_items, expand_items,  # noqa: E402
                      expand_multi_items)
from txgeom import d4_batch  # noqa: E402
from diffusion import Diffusion  # noqa: E402
from evaluation import SELECTION_SEED_BASE, aggregate, score_items  # noqa: E402

SCHEMA = 'radio2map-run-v1'


# ----------------------------------------------------------------------------- helpers
def lr_at(step, cfg):
    o = cfg['optim']
    warm = o.get('warmup_updates', 0)
    if step < warm:
        return o['lr'] * (step + 1) / warm
    frac = (step - warm) / max(1, o['total_updates'] - warm)
    return o['min_lr'] + 0.5 * (o['lr'] - o['min_lr']) * (1 + math.cos(math.pi * min(1.0, frac)))


def ema_decay_at(step, cfg):
    e = cfg['ema']
    if e.get('warmup', True):
        return min(e['decay'], (1 + step) / (10 + step))
    return e['decay']


def noise_seed(seed, step):
    return (int(seed) * 1_000_003 + int(step)) % (2 ** 62)


def dropout_seed(seed, step, rank):
    return (int(seed) * 7_000_003 + int(step) * 131 + int(rank) + 1) % (2 ** 62)


def subset_items(items, scene_keys, path):
    """Selection items restricted to the scenes listed in a subset file (json with scene_keys and
    scene_keys_sha256_json = sha256 of json.dumps(keys, sort_keys=True), the t12_lora.sha256_json convention)."""
    import hashlib
    p = Path(path) if os.path.isabs(path) else Path(__file__).resolve().parents[1] / path
    sub = json.loads(p.read_text())
    keys = sub['scene_keys']
    if hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest() != sub['scene_keys_sha256_json']:
        raise ValueError(f'{p}: scene_keys do not match scene_keys_sha256_json')
    pos = {k: i for i, k in enumerate(scene_keys)}
    missing = [k for k in keys if k not in pos]
    if missing:
        raise ValueError(f'{len(missing)} subset scenes not in the selection split, e.g. {missing[:3]}')
    out = items[np.isin(items[:, 0], [pos[k] for k in keys])]
    if len(np.unique(out[:, 0])) != len(keys):
        raise ValueError('subset scenes without a selection item')
    return out


def train_subset_items(items, scene_keys, spec):
    """Symmetric data curve: training items restricted to the scenes of a subset file (the T12 R5 / R6 nested
    subsets written by make_train_subsets.py). spec = data.train_subset = {file, n_scenes, keys_sha256}: the file's
    key count / key sha (t12_edit_abl.keys_sha = sha256 of the sorted key list) must equal its recorded values and the
    config's, then subset_items filters the items (and re-checks the sha); the item count must equal the file's."""
    import hashlib
    p = Path(spec['file']) if os.path.isabs(spec['file']) else Path(__file__).resolve().parents[1] / spec['file']
    sub = json.loads(p.read_text())
    keys = sub['scene_keys']
    sha = hashlib.sha256(json.dumps(keys, sort_keys=True).encode()).hexdigest()
    if not len(keys) == len(set(keys)) == sub['n_scenes'] == spec['n_scenes']:
        raise ValueError(f"{p}: {len(keys)} keys, file n_scenes {sub['n_scenes']}, config n_scenes {spec['n_scenes']}")
    if not sha == sub['kept_keys_sha256'] == spec['keys_sha256']:
        raise ValueError(f"{p}: keys sha {sha} != file {sub['kept_keys_sha256']} / config {spec['keys_sha256']}")
    if sub['scenes_total'] != len(scene_keys):
        raise ValueError(f"{p}: subset of {sub['scenes_total']} scenes, the train split has {len(scene_keys)}")
    out = subset_items(items, scene_keys, p)
    if len(out) != sub['n_items']:
        raise ValueError(f"{p}: {len(out)} training items, the file records {sub['n_items']}")
    return out, dict(file=str(p), file_sha256=sha256_file(p), scenes_total=len(scene_keys), n_scenes=len(keys),
                     keys_sha256=sha, n_items=int(len(out)))


def selection_steps(cfg):
    every, total = cfg['selection']['every'], cfg['optim']['total_updates']
    steps = list(range(every, total + 1, every))
    if not steps or steps[-1] != total:
        steps.append(total)
    return steps


def train_holdout_mask(scene_keys, fraction, salt):
    """Deterministic scene-level holdout inside train: True = used for training."""
    import hashlib
    h = np.array([int(hashlib.sha256((salt + '/' + k).encode()).hexdigest()[:12], 16) / 16 ** 12 for k in scene_keys])
    return h >= fraction


def build_objective(cfg):
    family = cfg.get('family', 'direct_height_diffusion')
    if family == 'direct_height_diffusion':
        df = cfg['diffusion']
        return Diffusion(df['timesteps'], df['objective'], df['loss_type'], df.get('clip_range', (0, 1)),
                         data_scale=df.get('data_scale', 'unit'), loss_weight_gamma=df.get('loss_weight_gamma', 0.0))
    o = cfg['objective']
    if family == 'regression':
        return Regression(o['loss_type'], o.get('clip_range', (0, 1)))
    if family == 'heteroscedastic':
        return Regression('heteroscedastic', o.get('clip_range', (0, 1)), o.get('log_var_range', (-8.0, 4.0)))
    if family == 'rectified_flow':
        return RectifiedFlow(o.get('time_scale', 999.0), o.get('clip_range', (0, 1)))
    raise ValueError(f'unknown family {family}')


def _atomic_save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_save(obj, path):
    retry_io(_atomic_save, obj, path)      # transient EDQUOT / EIO


def state_checksum(module):
    with torch.no_grad():
        return float(sum(p.double().sum() + p.double().abs().sum() * 1e-3 for p in module.state_dict().values()
                         if p.is_floating_point()))


# ----------------------------------------------------------------------------- trainer
class Trainer:
    def __init__(self, cfg, run_dir, max_steps=None):
        self.cfg, self.run_dir, self.max_steps = cfg, Path(run_dir), max_steps
        self.world = int(os.environ.get('WORLD_SIZE', 1))
        self.rank = int(os.environ.get('RANK', 0))
        self.local_rank = int(os.environ.get('LOCAL_RANK', 0))
        self.ddp = self.world > 1
        if self.ddp:
            dist.init_process_group('nccl' if torch.cuda.is_available() else 'gloo')
        self.device = torch.device(f'cuda:{self.local_rank}' if torch.cuda.is_available() else 'cpu')
        if self.device.type == 'cuda':
            torch.cuda.set_device(self.device)
            torch.backends.cuda.matmul.allow_tf32 = cfg['optim'].get('tf32', True)
            torch.backends.cudnn.allow_tf32 = cfg['optim'].get('tf32', True)
        if cfg.get('deterministic'):
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
            os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        else:
            torch.backends.cudnn.benchmark = True
        self.ckpt_dir = self.run_dir / 'checkpoints'
        self.is_main = self.rank == 0
        o = cfg['optim']
        if o['global_batch'] % self.world:
            raise ValueError('global batch must divide by world size')

        d = cfg['data']
        mode = cfg['condition_mode']
        dense = cfg.get('target') == 'rssi'      # S3a: the dense radio map is the target (condition unchanged)
        nyu = d.get('kind') == 'nyu'               # S3b: NYU sparse depth points -> dense depth (nyu.py)
        if nyu:
            from nyu import NYUSplit
            self.train = NYUSplit(d['cache_dir'], d.get('train_split', 'train'), self.device, mode, d['n_points'])
        else:
            self.train = GPUSplit(d['cache_dir'], d.get('train_split', 'train'), self.device, mode,
                                  height_decode=d['height_decode'], rssi_on_device=d.get('train_rssi_on_device', False),
                                  density=d.get('density'), obs_process=d.get('obs_process'), dense_power=dense)
        if d.get('index_kind', 'pairs') == 'multi':      # multi-TX index from the cache meta, first n_tx TX per entry
            self.items = expand_multi_items(len(self.train.data), self.train.data.multi_index, d.get('n_tx', 1))
        else:
            self.items = expand_items(len(self.train.data), self.train.data.index_pairs)
        self.excluded_scenes = []
        if d.get('train_holdout'):
            keep = train_holdout_mask(self.train.scene_keys, **d['train_holdout'])
            self.excluded_scenes = [k for k, m in zip(self.train.scene_keys, keep) if not m]
            self.items = self.items[keep[self.items[:, 0]]]
        if d.get('train_subset'):      # symmetric data curve: the T12 R5 / R6 training scenes (train_subset_items)
            self.items, sub = train_subset_items(self.items, self.train.scene_keys, d['train_subset'])
            if self.is_main:
                write_json(self.run_dir / 'train_subset.json', sub)
        self.sampler = EpochSampler(len(self.items), o['global_batch'], cfg['train_seed'])
        s = cfg['selection']
        if nyu:
            self.sel = NYUSplit(d['cache_dir'], d.get('selection_split', 'model_selection'), self.device, mode, d['n_points'])
        else:
            self.sel = GPUSplit(d['cache_dir'], d.get('selection_split', 'model_selection'), self.device, mode,
                                height_decode=d['height_decode'], density=d.get('density'), obs_process=d.get('obs_process'),
                                dense_power=dense)
        n_sel = len(self.sel.data) if not s.get('max_scenes') else min(s['max_scenes'], len(self.sel.data))
        self.sel_items = cfg_items(cfg, n_sel)
        if s.get('subset_file'):      # r3 inverse baselines: the T12 selection subset (reports/R3_INVERSE_BASELINES spec)
            self.sel_items = subset_items(self.sel_items, self.sel.scene_keys, s['subset_file'])

        torch.manual_seed(cfg['train_seed'])
        self.family = cfg.get('family', 'direct_height_diffusion')
        self.objective = build_objective(cfg)
        if self.family == 'direct_height_diffusion':
            self.out_channels = cfg['model'].get('out_channels', 1)
            self.in_channels = self.out_channels
        else:
            self.out_channels, self.in_channels = self.objective.out_channels, self.objective.in_channels
        self.target = cfg.get('target', 'height')
        self.condition_extra = cfg['data'].get('condition_extra')
        self.net = build_model(cfg['model'], cfg_condition_channels(cfg) + extra_condition_channels(cfg), self.out_channels,
                               in_channels=self.in_channels).to(self.device)
        if cfg['model'].get('channels_last'):
            self.net = self.net.to(memory_format=torch.channels_last)
        self.ema = copy.deepcopy(self.net).eval().requires_grad_(False)
        self.objective = self.objective.to(self.device)
        self.diffusion = self.objective   # historical attribute name
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=o['lr'], betas=tuple(o['betas']),
                                     weight_decay=o['weight_decay'], fused=self.device.type == 'cuda')
        self.step = 0
        self.best = None
        self.resumed_from = None
        latest = self.ckpt_dir / 'latest.pt'
        if latest.exists():
            self.load(latest)
        if self.ddp:
            sums = torch.tensor([state_checksum(self.net), state_checksum(self.ema), float(self.step)],
                                device=self.device, dtype=torch.float64)
            gathered = [torch.zeros_like(sums) for _ in range(self.world)]
            dist.all_gather(gathered, sums)
            if any(not torch.equal(g, gathered[0]) for g in gathered):
                raise RuntimeError(f'ranks disagree after init/resume: {[g.tolist() for g in gathered]}')
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.net, device_ids=[self.local_rank] if self.device.type == 'cuda' else None)
        else:
            self.model = self.net
        self.fwd = self.model
        self.ema_fwd = self.ema
        if cfg['model'].get('compile'):
            self.fwd = torch.compile(self.model)
            self.ema_fwd = torch.compile(self.ema)
        self.n_params = count_parameters(self.net)

    # ------------------------------------------------------------------ state
    def state(self):
        return dict(schema=SCHEMA, step=self.step, model=self.net.state_dict(), ema=self.ema.state_dict(),
                    optimizer=self.opt.state_dict(), best=self.best, config_sha256=config_sha256(self.cfg),
                    rng_note='training RNG is re-derived from (train_seed, step, rank) each step; no state needed')

    def load(self, path):
        ck = torch.load(path, map_location=self.device, weights_only=False)
        if ck.get('config_sha256') != config_sha256(self.cfg):
            raise RuntimeError(f'{path} was written by a different config; refusing to resume')
        self.net.load_state_dict(ck['model'])
        self.ema.load_state_dict(ck['ema'])
        self.opt.load_state_dict(ck['optimizer'])
        self.step, self.best = int(ck['step']), ck['best']
        self.resumed_from = dict(path=str(path), step=self.step)
        if self.is_main:
            print(f'resumed from {path} at step {self.step}', flush=True)

    def save(self):
        if self.is_main:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            atomic_save(self.state(), self.ckpt_dir / 'latest.pt')
        if self.ddp:
            dist.barrier()

    # ------------------------------------------------------------------ one update
    def train_step(self):
        cfg, step = self.cfg, self.step
        gb = cfg['optim']['global_batch']
        lr = lr_at(step, cfg)
        for g in self.opt.param_groups:
            g['lr'] = lr
        idx = self.sampler.indices(step, self.rank, self.world)
        obs_gen = None
        if cfg['data'].get('obs_process') or cfg['data'].get('kind') == 'nyu':
            # S5 matched observation process / S3b NYU points: one generator per (seed, step), gpus=1 runs
            if self.world != 1:
                raise ValueError('obs_process / NYU training is defined for single-GPU runs')
            obs_gen = torch.Generator(device=self.device).manual_seed(obs_train_seed(cfg['train_seed'], step))
        batch = self.train.batch(torch.from_numpy(self.items[idx]), obs_gen=obs_gen)
        if cfg['data'].get('augmentation') == 'd4':
            # P4 recipe C: one dihedral transform per global sample, keyed by (seed, step); rank slice as the sampler
            ag = torch.Generator().manual_seed(noise_seed(cfg['train_seed'], step) + 7919)
            ks = torch.randint(0, 8, (gb,), generator=ag)[self.rank::self.world].to(self.device)
            batch = d4_batch(batch, ks)
        elif cfg['data'].get('augmentation'):
            raise ValueError(f"unknown augmentation {cfg['data']['augmentation']}")
        gen = torch.Generator(device=self.device)
        x0, cond = compose(batch, self.target, self.condition_extra)
        if cfg['model'].get('tokens'):
            # token-selection score field, one per global sample, keyed by (seed, step) (t2_tokens.py)
            from t2_tokens import T2_SCORE_OFFSET
            tg = torch.Generator(device=self.device).manual_seed(noise_seed(cfg['train_seed'], step) + T2_SCORE_OFFSET)
            score = torch.rand((gb, 1, *cond.shape[-2:]), generator=tg, device=self.device)[self.rank::self.world]
            cond = torch.cat([cond.float(), score], 1)
        if self.family == 'direct_height_diffusion':
            gen.manual_seed(noise_seed(cfg['train_seed'], step))
            t_all = torch.randint(0, self.diffusion.timesteps, (gb,), generator=gen, device=self.device)
            noise_all = torch.randn((gb, self.out_channels, *x0.shape[-2:]), generator=gen, device=self.device)
            t, noise = t_all[self.rank::self.world], noise_all[self.rank::self.world]
        else:
            # other families draw their own (t, eps) from a step- and rank-keyed generator
            gen.manual_seed(noise_seed(cfg['train_seed'], step) * 64 + self.rank)
        torch.manual_seed(dropout_seed(cfg['train_seed'], step, self.rank))
        if cfg['model'].get('channels_last'):
            x0, cond = x0.contiguous(memory_format=torch.channels_last), cond.contiguous(memory_format=torch.channels_last)
            if self.family == 'direct_height_diffusion':
                noise = noise.contiguous(memory_format=torch.channels_last)
        self.net.train()
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cfg['optim']['precision'] == 'bf16'):
            if self.family == 'direct_height_diffusion':
                loss_ps = self.diffusion.training_loss(self.fwd, x0, cond, t, noise)
            else:
                loss_ps = self.objective.training_loss(self.fwd, x0, cond, gen)
        loss = loss_ps.mean()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.net.parameters(), cfg['optim']['grad_clip'])
        self.opt.step()
        decay = ema_decay_at(step, cfg)
        with torch.no_grad():
            ema_p = [p for p in self.ema.parameters()]
            net_p = [p.detach() for p in self.net.parameters()]
            torch._foreach_lerp_(ema_p, net_p, 1.0 - decay)
        self.step += 1
        return loss.detach(), gn.detach(), lr, decay

    # ------------------------------------------------------------------ selection
    def run_selection(self):
        s = self.cfg['selection']
        mine = self.sel_items[self.rank::self.world]
        kind = score_kind(self.cfg)
        hc = 0 if kind in ('rssi', 'depth') else height_channel(self.cfg)
        rows, info, secs = score_items(self.ema_fwd, self.diffusion, self.sel, mine, s['K'], s.get('seed_base', SELECTION_SEED_BASE),
                                       s['sampler'], ks=s.get('ks', [s['K']]), rows_per_batch=s.get('rows_per_batch', 512),
                                       precision=self.cfg['optim']['precision'],
                                       out_channels=self.out_channels if self.family == 'direct_height_diffusion' else 1,
                                       compose_fn=(lambda b: compose(b, self.target, self.condition_extra)[1]),
                                       score_channel=0 if hc is None else hc,
                                       score_kind=kind)
        if self.ddp:
            gathered = [None] * self.world
            dist.all_gather_object(gathered, rows)
            rows = [r for part in gathered for r in part]
        rows.sort(key=lambda r: r['scene_idx'])
        if not self.is_main:
            return None
        sel_dir = self.run_dir / 'selection'
        sel_dir.mkdir(parents=True, exist_ok=True)
        with open(sel_dir / f'step_{self.step:07d}.jsonl', 'w') as f:
            for r in rows:
                f.write(json.dumps(dict(step=self.step, **r)) + '\n')
        ema_path = self.ckpt_dir / f'ema_step_{self.step:07d}.pt'
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        atomic_save(dict(schema=SCHEMA, step=self.step, ema=self.ema.state_dict(), config_sha256=config_sha256(self.cfg)),
                    ema_path)
        summary = {str(k): aggregate(rows, k) for k in s.get('ks', [s['K']])}
        pf = s.get('primary_field', 'crps_block_mean_m')
        primary = summary[str(s['K'])][pf]
        rec = dict(step=self.step, K=s['K'], primary_metric=f"{pf}@K{s['K']}", primary=primary,
                   selection_kind=s.get('kind', 'deployable'),
                   summary=summary, sampler=info, seconds=round(secs, 1), ema_checkpoint=str(ema_path.relative_to(self.run_dir)),
                   ema_checkpoint_sha256=sha256_file(ema_path), selection_scenes=len(rows),
                   selection_condition=dict(tx=self.cfg['data'].get('selection_tx_list') or self.cfg['data'].get('selection_tx', 1),
                                            traj=self.cfg['data'].get('selection_traj', 0), density=self.cfg['data'].get('density')),
                   time=time.strftime('%Y-%m-%dT%H:%M:%S'))
        if self.best is None or primary < self.best['primary']:
            self.best = dict(step=self.step, primary=primary, ema_checkpoint=rec['ema_checkpoint'],
                             ema_checkpoint_sha256=rec['ema_checkpoint_sha256'])
            if s.get('kind', 'deployable') == 'deployable':
                write_json(self.run_dir / 'best_selection.json', self.best)
        rec['best_so_far'] = self.best
        append_jsonl(self.run_dir / 'selection.jsonl', rec)
        extra = '  '.join(f'{f}={summary[str(s["K"])][f]:.4f}' for f in ('energy_block_m', 'pixel_mean_mae_m', 'brier', 'f1')
                          if f in summary[str(s['K'])])
        print(f'[selection] step {self.step} {pf}={primary:.4f}  {extra}  ({secs:.0f}s)  best@{self.best["step"]}'
              f'  [{s.get("kind", "deployable")}]', flush=True)
        return rec

    # ------------------------------------------------------------------ loop
    def status(self, state, **extra):
        if self.is_main:
            write_json(self.run_dir / 'STATUS.json', dict(state=state, step=self.step,
                       total_updates=self.cfg['optim']['total_updates'], best=self.best,
                       updated=time.strftime('%Y-%m-%dT%H:%M:%S'), host=os.uname().nodename, **extra))

    def fit(self):
        cfg = self.cfg
        total = cfg['optim']['total_updates']
        stop_at = total if self.max_steps is None else min(total, self.step + self.max_steps)
        sel_steps = set(selection_steps(cfg))
        ckpt_every = cfg['checkpoint']['every']
        log_every = cfg.get('log_every', 100)
        self.status('running')
        if self.is_main:
            print(f'params={self.n_params:,} world={self.world} items={len(self.items):,} '
                  f'batches/epoch={self.sampler.batches_per_epoch} start={self.step} stop={stop_at}', flush=True)
        acc_loss, acc_gn, n_acc, t_last = 0.0, 0.0, 0, time.time()
        while self.step < stop_at:
            loss, gn, lr, decay = self.train_step()
            acc_loss += loss
            acc_gn += gn
            n_acc += 1
            if self.step % log_every == 0 or self.step == stop_at:
                torch.cuda.synchronize() if self.device.type == 'cuda' else None
                vals = torch.stack([acc_loss / n_acc, acc_gn / n_acc]).float()
                if self.ddp:
                    dist.all_reduce(vals)
                    vals /= self.world
                dt = time.time() - t_last
                epoch, pos = self.sampler.position(self.step)
                rec = dict(step=self.step, epoch=epoch, batch_in_epoch=pos, loss=float(vals[0]), grad_norm=float(vals[1]),
                           lr=lr, ema_decay=decay, imgs_per_s=n_acc * cfg['optim']['global_batch'] / dt,
                           step_seconds=dt / n_acc, max_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30
                           if self.device.type == 'cuda' else 0.0, time=time.strftime('%Y-%m-%dT%H:%M:%S'))
                if not math.isfinite(rec['loss']):
                    raise FloatingPointError(f'non-finite loss at step {self.step}')
                if self.is_main:
                    append_jsonl(self.run_dir / 'train.jsonl', rec)
                    print(json.dumps(rec), flush=True)
                acc_loss, acc_gn, n_acc, t_last = 0.0, 0.0, 0, time.time()
            if self.step in sel_steps:
                self.run_selection()
                t_last = time.time()
            if self.step % ckpt_every == 0 or self.step == stop_at or self.step in sel_steps:
                self.save()
                self.status('running')
                t_last = time.time()
        extra = {}
        if self.ddp:
            sums = torch.tensor([state_checksum(self.net), state_checksum(self.ema), float(self.step)],
                                device=self.device, dtype=torch.float64)
            gathered = [torch.zeros_like(sums) for _ in range(self.world)]
            dist.all_gather(gathered, sums)
            extra['ddp_rank_checksums_equal'] = all(torch.equal(g, gathered[0]) for g in gathered)
            if not extra['ddp_rank_checksums_equal']:
                raise RuntimeError(f'ranks diverged: {[g.tolist() for g in gathered]}')
        self.status('done' if self.step >= total else 'stopped_early', stop_reason=None if self.step >= total
                    else f'--max-steps reached at {self.step}', **extra)
        if self.ddp:
            dist.barrier()


def write_run_files(cfg, run_dir, argv):
    run_dir.mkdir(parents=True, exist_ok=True)
    resolved = run_dir / 'config_resolved.json'
    if resolved.exists():
        old = json.loads(resolved.read_text())
        if config_sha256(old) != config_sha256(cfg):
            raise RuntimeError(f'{resolved} differs from the requested config; use a new run dir')
    else:
        write_json(resolved, cfg)
    prov = dict(schema=SCHEMA, recipe=cfg['recipe'], train_seed=cfg['train_seed'], config_sha256=config_sha256(cfg),
                code_sha256=code_hashes(), split_file_sha256=sha256_file(SPLIT_FILE), index_file_sha256=sha256_file(INDEX_FILE),
                cache_meta_sha256={p.name: sha256_file(p) for p in sorted(Path(cfg['data']['cache_dir']).glob('*_meta.json'))},
                environment=environment_info(), argv=argv, written=time.strftime('%Y-%m-%dT%H:%M:%S'),
                git=git_state())
    stamp = time.strftime('%Y%m%dT%H%M%S')
    snapshot_code(run_dir / 'code_snapshots' / stamp)
    prov['code_snapshot'] = f'code_snapshots/{stamp}'
    hist = run_dir / 'provenance_history.jsonl'
    append_jsonl(hist, prov)
    write_json(run_dir / 'provenance.json', prov)
    with open(run_dir / 'RUN_COMMAND.txt', 'a') as f:
        f.write(time.strftime('%Y-%m-%dT%H:%M:%S ') + ' '.join(argv) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True, help='runnable config (configs/runnable/*.json)')
    ap.add_argument('--run-dir', help='override cfg["run_dir"]')
    ap.add_argument('--cache-dir', help='override cfg["data"]["cache_dir"] (not part of the config hash)')
    ap.add_argument('--max-steps', type=int, help='stop after this many further updates (smoke/pilot)')
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if cfg.get('schema') != SCHEMA:
        raise ValueError('not a runnable config of schema ' + SCHEMA)
    if args.cache_dir:
        cfg['data']['cache_dir'] = args.cache_dir
    run_dir = Path(args.run_dir or cfg['run_dir'])
    rank = int(os.environ.get('RANK', 0))
    if rank == 0:
        write_run_files(cfg, run_dir, [sys.executable] + sys.argv)
    trainer = None
    try:
        trainer = Trainer(cfg, run_dir, args.max_steps)
        trainer.fit()
    except BaseException as e:
        if rank == 0:
            tb = traceback.format_exc()
            (run_dir / 'traceback.txt').write_text(tb)
            write_json(run_dir / 'STATUS.json', dict(state='failed', error=repr(e), step=getattr(trainer, 'step', None),
                                                   updated=time.strftime('%Y-%m-%dT%H:%M:%S')))
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
