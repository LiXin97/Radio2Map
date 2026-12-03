"""Task F (forward) harness: height map + TX -> dense received power (spec: the Task F evaluation specification).

One trainer / selector / predictor for three families (config `family`):
  ours       x0-prediction diffusion: ConditionalUNet (models.build_model, in 1 / out 1 / condition 4
             channels), diffusion.Diffusion (cosine, 1000 steps, pred_x0, L2); samples by DDIM from selection.sampler
             (50 steps, eta 0, clipped_x0), noise per draw from a fixed seed (rule below). K_F = 4 draws per entry.
  radiounet  fwd_models.RadioUNet, deterministic; trained as the paper (two stages, spec of 10/10):
             updates [0, S) train stage 1 only (MSE on forward_both(x)[0], optimiser over stage1_parameters()),
             updates [S, total) stage 1 frozen, MSE on forward_both(x, detach_stage1=True)[1], optimiser over
             stage2_parameters(); optimiser and cosine LR schedule restart at S = total_updates // 2. Selection and
             prediction use forward(x) (= stage 2 output).
  pmnet      fwd_models.PMNet (output_stride 16, bn_momentum from model.bn_momentum, 0.1 in the recipes), MSE.
Condition (all families, spec 6.2-6.3; no distance maps): 4 channels
  [min(H, data.height_max_m) / 100 (not clipped at 1), TX one-hot 2x2 marker at rows floor(r)+{0,1}, cols floor(c)+{0,1}
   (= the positionMap marker whose mean is tx_rc), constant tx_z / 100, constant macro flag].
Target x = (clip(P, -120, -70) + 120) / 50; prediction in dBm = clip(x, 0, 1) * 50 - 120.
Training items: every valid (train block, TX) pair of the forward cache (build_fwd_cache.py), one global permutation per
epoch (datasets.EpochSampler); D4 augmentation (data.augmentation 'd4': one dihedral transform per sample, the same on
condition and target, keyed by (train_seed, step) as train.py). Budget: total_updates x global_batch <= 7,680,000.
EMA (fp32 copy, decay warmup train.ema_decay_at; buffers copied), cosine LR (train.lr_at), resumable
checkpoints/latest.pt written with train.atomic_save; the config hash ignores location fields (run_dir,
data.forward_cache_dir, data.selection_pack) so a cache copied to node /tmp still resumes.
Selection every selection.every updates and at the end, on the EMA weights: the model_selection pack entries (taskf_eval
pack: condition TX), K draws each (ours: selection.K = 4, fixed seeds; deterministic: 1), each draw scored by
taskf_eval.taskf_values; item = mean over its K draws, an item with a null draw is dropped for that column (counted);
validation.jsonl gets mean rmse_out_union (main) and rmse_union (+ the other full-map columns), sampler steps / NFE;
best_selection.json = min rmse_out_union. run_info.json / STATUS.json: params, samples seen, wall time, device / GPU.
Draw seeds (selection and predict): evaluation.draw_seed(seed_base, crc32(scene_key), k) = seed_base +
1000 * crc32(scene_key) + k, so a draw does not depend on shard or order.

usage:
  forward_v1resim.py train   --config configs/runnable/fwd_ours__seed42.json [--run-dir D] [--max-steps N]
                             [--override '{"optim": {"global_batch": 4}}' ...]
  forward_v1resim.py predict --run-dir D --pack DIR --split model_selection --out SUBDIR [--ckpt best|latest|PATH]
                             [--k 4] [--limit n] [--keys k1 k2]                       # (a) pack inputs
  forward_v1resim.py predict --run-dir D --pack DIR --split id_test --heights-npz F --out SUBDIR   # (b) city samples
     F: heights [n,K,256,256] float metres (any value; clipped to [0, height_max_m] before / 100), scene_key [n],
        optional tx [n]; TX metadata (tx_rc, tx_z, macro) is taken from the pack's inputs file by scene_key.
     Output: SUBDIR/part_<i>.npz with scene_key [n], tx [n], maps [n,K,256,256] float16 dBm (spec section 1), plus
     SUBDIR/../<name>_predict_info.json; score with taskf_eval.py score --source SUBDIR.
"""
import argparse
import copy
import inspect
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'physics'))
from common import append_jsonl, environment_info, git_state, sha256_file, sha256_json, write_json  # noqa: E402
from datasets import EpochSampler  # noqa: E402
from diffusion import Diffusion, sample_noise  # noqa: E402
from evaluation import SELECTION_SEED_BASE, draw_seed  # noqa: E402
from train import atomic_save, dropout_seed, ema_decay_at, lr_at, noise_seed, selection_steps  # noqa: E402
from txgeom import d4_batch  # noqa: E402
import taskf_eval as TE  # noqa: E402

try:
    import fwd_models
    FWD_MODELS_ERROR = None
except Exception as e:          # the deterministic baselines need training/fwd_models.py; 'ours' does not
    fwd_models, FWD_MODELS_ERROR = None, repr(e)

SCHEMA = 'radio2map-taskf-fwd-run-v1'
FAMILIES = ('ours', 'radiounet', 'pmnet')
BUDGET_SAMPLES = 7_680_000            # spec 6.5: 80,000 x 96, the inverse core recipe direct_wide96__pred_x0_l2__d4
FLOOR, CEIL = -120.0, -70.0
RANGE = CEIL - FLOOR
HEIGHT_UNIT_M = 100.0
COND_CHANNELS = 4
N = 256
PREDICT_SEED_BASE = 300_000_000
SEL_COLUMNS = ('rmse_out_union', 'rmse_union', 'rmse_route_union', 'floor_f1', 'nmse', 'mae_union', 'rmse_nf')
LOCATION_FIELDS = (('run_dir',), ('data', 'forward_cache_dir'), ('data', 'selection_pack'))


# ----------------------------------------------------------------------------- config
def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def config_hash(cfg):
    c = copy.deepcopy(cfg)
    for path in LOCATION_FIELDS:
        d = c
        for p in path[:-1]:
            d = d.get(p, {})
        d.pop(path[-1], None)
    return sha256_json(c)


def check_config(cfg):
    if cfg.get('schema') != SCHEMA:
        raise ValueError(f'not a {SCHEMA} config')
    if cfg['family'] not in FAMILIES:
        raise ValueError(f"family {cfg['family']} not in {FAMILIES}")
    o = cfg['optim']
    n = o['total_updates'] * o['global_batch']
    if n > BUDGET_SAMPLES:
        raise AssertionError(f'budget: {o["total_updates"]} x {o["global_batch"]} = {n:,} > {BUDGET_SAMPLES:,} samples')
    if cfg['family'] != 'ours' and fwd_models is None:
        raise ImportError(f'family {cfg["family"]} needs training/fwd_models.py: {FWD_MODELS_ERROR}')
    if cfg['family'] == 'pmnet' and o['global_batch'] < 2:
        raise ValueError('PMNet (BatchNorm on the 1x1 image-pool branch) needs a training batch >= 2')
    return cfg


def load_config(path, overrides=()):
    cfg = json.loads(Path(path).read_text())
    for ov in overrides or ():
        cfg = deep_merge(cfg, json.loads(ov))
    return check_config(cfg)


# ----------------------------------------------------------------------------- condition / target
def tx_marker(tx_rc, n=N):
    """tx_rc [B,2] (row, col) = mean of the 2x2 positionMap marker -> one-hot marker [B,1,n,n]."""
    b = tx_rc.shape[0]
    rc = torch.floor(tx_rc.float()).long().clamp(0, n - 2)
    m = torch.zeros((b, n, n), device=tx_rc.device)
    i = torch.arange(b, device=tx_rc.device)
    for dr in (0, 1):
        for dc in (0, 1):
            m[i, rc[:, 0] + dr, rc[:, 1] + dc] = 1.0
    return m[:, None]


def build_condition(height_m, tx_rc, tx_z, macro, height_max_m):
    """height_m [B,H,W] metres (any float); tx_rc [B,2]; tx_z [B] m; macro [B] -> condition [B,4,H,W] (spec 6.2-6.3)."""
    h = height_m.float().clamp(0.0, float(height_max_m)) / HEIGHT_UNIT_M
    b, H, W = h.shape
    const = lambda v: v.float().view(b, 1, 1, 1).expand(b, 1, H, W)   # noqa: E731
    return torch.cat([h[:, None], tx_marker(tx_rc, H), const(tx_z / HEIGHT_UNIT_M), const(macro)], 1)


def to_unit(P_dbm):
    return (P_dbm.float().clamp(FLOOR, CEIL) - FLOOR) / RANGE


def to_dbm(x):
    return x.float().clamp(0.0, 1.0) * RANGE + FLOOR


def entry_seed(base, scene_key, k):
    return draw_seed(base, zlib.crc32(str(scene_key).encode()), k)


# ----------------------------------------------------------------------------- data
class FwdCache:
    """Forward cache of one split (build_fwd_cache.py): heights on the device, RSSI gathered from the host memmap."""

    def __init__(self, cache_dir, split, device):
        d = Path(cache_dir)
        self.meta_path = d / f'{split}_fwd_meta.json'
        self.meta = json.loads(self.meta_path.read_text())
        self.scene_keys = self.meta['scene_keys']
        self.tx_ids = self.meta['tx_ids']
        self.rssi = np.load(d / f'{split}_fwd_rssi.npy', mmap_mode='r')
        h = np.load(d / f'{split}_height.npy', mmap_mode='r')
        if len(h) != len(self.scene_keys) or self.rssi.shape[:2] != (len(self.scene_keys), len(self.tx_ids)):
            raise ValueError('forward cache arrays and meta disagree')
        self.device = torch.device(device)
        self.height = torch.from_numpy(np.array(h)).to(self.device)        # uint8 metres (copy: memmap is read-only)
        self.valid = np.array(self.meta['tx_valid'], bool)
        nan2 = [math.nan, math.nan]
        self.tx_rc = torch.tensor([[v if v is not None else nan2 for v in row] for row in self.meta['tx_rc']],
                                  dtype=torch.float32)
        self.tx_z = torch.tensor([[v if v is not None else math.nan for v in row] for row in self.meta['tx_z']],
                                 dtype=torch.float32)
        self.macro = torch.tensor(self.meta['macro'], dtype=torch.float32)
        self.items = np.argwhere(self.valid).astype(np.int64)        # [M,2] (scene, TX position), scene-major

    def batch(self, it):
        """it: int64 numpy [B,2] (scene, TX position) -> dict of device tensors."""
        order = np.lexsort((it[:, 1], it[:, 0]))       # sorted reads from the memmap, then undo the order
        block = np.empty((len(it), N, N), np.int8)
        block[order] = self.rssi[it[order, 0], it[order, 1]]
        s, t = torch.from_numpy(it[:, 0]), torch.from_numpy(it[:, 1])
        dev = self.device
        return dict(height_m=self.height[s.to(dev)].float(), tx_rc=self.tx_rc[s, t].to(dev), tx_z=self.tx_z[s, t].to(dev),
                    macro=self.macro[s, t].to(dev), target=to_unit(torch.from_numpy(block).to(dev))[:, None])


# ----------------------------------------------------------------------------- families
class _BothStages(torch.nn.Module):
    """forward(x) -> forward_both(x, detach_stage1) of a RadioUNet (so the training call can be compiled)."""

    def __init__(self, net, detach_stage1):
        super().__init__()
        self.net, self.detach_stage1 = net, detach_stage1

    def forward(self, x):
        return self.net.forward_both(x, detach_stage1=self.detach_stage1)


class Family:
    def __init__(self, cfg, device):
        self.cfg, self.device, self.name = cfg, device, cfg['family']
        m = dict(cfg['model'])
        self.diffusion = None
        self.model_kwargs = {}
        if self.name == 'ours':
            self.net = build_model(m, COND_CHANNELS, 1, in_channels=1)
            df = cfg['diffusion']
            self.diffusion = Diffusion(df['timesteps'], df['objective'], df['loss_type'], df.get('clip_range', (0, 1)),
                                       schedule=df.get('schedule', 'cosine')).to(device)
        else:
            cls = dict(radiounet=fwd_models.RadioUNet, pmnet=fwd_models.PMNet)[self.name]
            allowed = set(inspect.signature(cls.__init__).parameters) - {'self', 'in_channels', 'out_channels'}
            unknown = sorted(k for k in m if k not in allowed and k not in ('compile', 'note', 'channels_last'))
            if unknown:
                raise ValueError(f'{self.name}: unknown model keys {unknown}; constructor takes {sorted(allowed)}')
            self.model_kwargs = {k: v for k, v in m.items() if k in allowed}
            self.net = cls(in_channels=COND_CHANNELS, out_channels=1, **self.model_kwargs)
        self.net = self.net.to(device)
        self.two_stage = self.name == 'radiounet' and cfg.get('objective', {}).get('two_stage', True)
        self.switch_step = cfg['optim']['total_updates'] // 2 if self.two_stage else None

    # -- phases (RadioUNet two-stage curriculum; one phase otherwise)
    def phase(self, step):
        return 0 if not self.two_stage or step < self.switch_step else 1

    def phase_start(self, step):
        return self.phase_bounds(self.phase(step))[0]

    def phase_bounds(self, phase):
        total = self.cfg['optim']['total_updates']
        if not self.two_stage:
            return 0, total
        return (0, self.switch_step) if phase == 0 else (self.switch_step, total)

    def lr(self, step):
        a, b = self.phase_bounds(self.phase(step))
        return lr_at(step - a, dict(optim=dict(self.cfg['optim'], total_updates=b - a)))

    def trainable(self, phase):
        if not self.two_stage:
            return list(self.net.parameters())
        return list(self.net.stage1_parameters() if phase == 0 else self.net.stage2_parameters())

    def make_optimizer(self, phase):
        o = self.cfg['optim']
        if self.two_stage:
            for p in self.net.stage1_parameters():
                p.requires_grad_(phase == 0)
        return torch.optim.AdamW(self.trainable(phase), lr=o['lr'], betas=tuple(o['betas']),
                                 weight_decay=o['weight_decay'], fused=self.device.type == 'cuda')

    def train_module(self, phase):
        """Module called in the training step: the net (ours / pmnet) or a forward_both wrapper (radiounet)."""
        return _BothStages(self.net, detach_stage1=phase == 1) if self.two_stage else self.net

    def loss(self, fwd, x0, cond, phase, gen_seed):
        """Per-sample loss [B]."""
        if self.name == 'ours':
            gen = torch.Generator(device=self.device).manual_seed(gen_seed)
            t = torch.randint(0, self.diffusion.timesteps, (x0.shape[0],), generator=gen, device=self.device)
            noise = torch.randn(x0.shape, generator=gen, device=self.device)
            return self.diffusion.training_loss(fwd, x0, cond, t, noise)
        out = fwd(cond)
        if self.two_stage:
            out = out[phase]
        return ((out.float() - x0) ** 2).flatten(1).mean(1)

    @torch.no_grad()
    def predict(self, net, cond, seeds, sampler, precision):
        """cond [B,4,H,W]; seeds [B] (ours) -> (x in [0,1] [B,1,H,W] float32, info)."""
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.device.type == 'cuda' and precision == 'bf16'):
            if self.name == 'ours':
                noise = sample_noise((len(cond), 1, *cond.shape[-2:]), seeds, cond.device)
                if sampler.get('noise_scale', 1.0) != 1.0:      # initial-noise scale x_T (TASKF amendment 2 grid)
                    noise = noise * float(sampler['noise_scale'])
                x, info = self.diffusion.ddim_sample(net, cond, noise, steps=sampler['steps'], eta=sampler['eta'],
                                                     convention=sampler['convention'])
                info = {k: v for k, v in info.items() if k != 'timesteps'}
            else:
                x, info = net(cond), dict(sampler='deterministic', nfe=1, steps=1)
        return x.float().clamp(0.0, 1.0), info

    def describe(self):
        d = dict(family=self.name, condition_channels=COND_CHANNELS, n_params=count_parameters(self.net))
        if self.name == 'ours':
            d.update(diffusion=self.diffusion.describe(), backbone='ConditionalUNet (models.build_model)')
        else:
            d.update(model_class=f'fwd_models.{type(self.net).__name__}', model_kwargs=self.model_kwargs,
                     fwd_models_sha256=sha256_file(HERE / 'fwd_models.py'), loss='MSE on the normalised target')
        if self.name == 'radiounet':
            d.update(two_stage=self.two_stage, switch_step=self.switch_step, width=self.net.width,
                     curriculum='stage 1 only on [0, switch), stage 2 only (stage 1 frozen, detached) on '
                                '[switch, total); optimiser, cosine LR and the EMA decay warmup restart at the '
                                'switch (so the EMA stage 1 converges to the frozen stage 1 that stage 2 is trained '
                                'on); selection / predict = forward(x) (stage 2 output)')
        if self.name == 'pmnet':
            d.update(bn_momentum=self.model_kwargs.get('bn_momentum', 'constructor default (upstream 0.001)'),
                     output_stride=self.net.output_stride, width=self.net.width)
        return d


# ----------------------------------------------------------------------------- selection
class SelectionPack:
    """model_selection entries of a taskf_eval pack (inputs + reference)."""

    def __init__(self, root, split, max_items=None):
        zi, zr = TE.load_pack(split, root)
        n = len(zi['scene_key']) if not max_items else min(max_items, len(zi['scene_key']))
        self.keys = [str(k) for k in zi['scene_key'][:n]]
        self.tx = zi['tx'][:n].astype(int)
        self.heights = zi['heights'][:n]
        self.tx_rc, self.tx_z, self.macro = zi['tx_rc'][:n], zi['tx_z'][:n], zi['macro'][:n]
        self.P, self.routes = zr['P'][:n], zr['routes'][:n]
        self.split, self.root, self.complete = split, str(root), bool(zi['complete'])
        self.inputs_sha256 = sha256_file(TE.pack_paths(split, root)[0])


def selection_K(cfg):
    return int(cfg['selection'].get('K', 4)) if cfg['family'] == 'ours' else 1


def predict_entries(fam, net, heights_m, tx_rc, tx_z, macro, keys, K, seed_base, sampler, precision, rows_per_batch,
                    height_max_m, ks=None):
    """Yield (entry indices, maps dBm [n,K,H,W] float32 numpy, info). heights_m: [n,H,W] (one per entry) or
    [n,K,H,W] (one per draw: path (b)). Draw k of entry i uses seed entry_seed(seed_base, keys[i], k)."""
    n = len(keys)
    per = max(1, rows_per_batch // K)
    dev = fam.device
    for a in range(0, n, per):
        idx = list(range(a, min(n, a + per)))
        rows = [(i, k) for i in idx for k in range(K)]
        hm = np.stack([heights_m[i][k] if heights_m[i].ndim == 3 else heights_m[i] for i, k in rows]).astype(np.float32)
        cond = build_condition(torch.from_numpy(hm).to(dev),
                               torch.as_tensor(np.stack([tx_rc[i] for i, _ in rows]), dtype=torch.float32, device=dev),
                               torch.as_tensor(np.array([tx_z[i] for i, _ in rows]), dtype=torch.float32, device=dev),
                               torch.as_tensor(np.array([macro[i] for i, _ in rows]), dtype=torch.float32, device=dev),
                               height_max_m)
        seeds = [entry_seed(seed_base, keys[i], k) for i, k in rows]
        x, info = fam.predict(net, cond, seeds, sampler, precision)
        yield idx, to_dbm(x)[:, 0].cpu().numpy().reshape(len(idx), K, *x.shape[-2:]), info


def run_selection(fam, ema, ema_fwd, sel, cfg, step, run_dir):
    """ema: the EMA module (state dict, eval mode); ema_fwd: the callable used to predict (maybe compiled)."""
    s = cfg['selection']
    K = selection_K(cfg)
    sampler = s.get('sampler', {}) if cfg['family'] == 'ours' else {}
    t0 = time.time()
    per_item, info = [], {}
    rows_per_batch = s.get('rows_per_batch', 64)
    ema.eval()
    for idx, maps, info in predict_entries(fam, ema_fwd, sel.heights.astype(np.float32), sel.tx_rc, sel.tx_z, sel.macro,
                                           sel.keys, K, s.get('seed_base', SELECTION_SEED_BASE), sampler,
                                           cfg['optim'].get('precision', 'bf16'), rows_per_batch,
                                           cfg['data'].get('height_max_m', 100)):
        for j, i in enumerate(idx):
            h = sel.heights[i].astype(np.int64)
            vals = [TE.taskf_values(maps[j, k], sel.P[i], h, sel.routes[i]) for k in range(K)]
            item = dict(scene_key=sel.keys[i], tx=int(sel.tx[i]), macro=bool(sel.macro[i]))
            for c in SEL_COLUMNS:
                v = [x[c] for x in vals]
                item[c] = None if any(x is None for x in v) else float(np.mean(v))
                item[c + '_sd'] = None if any(x is None for x in v) else float(np.std(v))
            per_item.append(item)
    secs = time.time() - t0
    summ = {}
    for c in SEL_COLUMNS:
        v = [r[c] for r in per_item if r[c] is not None]
        summ[c] = float(np.mean(v)) if v else None
        summ[c + '_null_items'] = len(per_item) - len(v)
        sd = [r[c + '_sd'] for r in per_item if r[c + '_sd'] is not None]
        summ[c + '_within_item_sd'] = float(np.mean(sd)) if sd and K > 1 else None
    sel_dir = run_dir / 'selection'
    sel_dir.mkdir(parents=True, exist_ok=True)
    with open(sel_dir / f'step_{step:07d}.jsonl', 'w') as f:
        for r in per_item:
            f.write(json.dumps(dict(step=step, **r)) + '\n')
    ck = run_dir / 'checkpoints' / f'ema_step_{step:07d}.pt'
    atomic_save(dict(schema=SCHEMA, step=step, ema=ema.state_dict(), config_sha256=config_hash(cfg)), ck)
    nfe = int(info.get('nfe', 1))
    rec = dict(step=step, samples_seen=step * cfg['optim']['global_batch'], phase=fam.phase(max(step - 1, 0)),
               main_metric='rmse_out_union', rmse_out_union=summ['rmse_out_union'], rmse_union=summ['rmse_union'],
               summary=summ, n_items=len(per_item), K=K,
               sampler=dict(info, nfe_per_draw=nfe, nfe_total=nfe * K * len(per_item),
                            seed_rule=f"evaluation.draw_seed({s.get('seed_base', SELECTION_SEED_BASE)}, "
                                      "crc32(scene_key), k)" if cfg['family'] == 'ours' else None),
               pack=dict(root=sel.root, split=sel.split, complete=sel.complete, inputs_sha256=sel.inputs_sha256),
               seconds=round(secs, 1), ema_checkpoint=str(ck.relative_to(run_dir)), ema_checkpoint_sha256=sha256_file(ck),
               time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    append_jsonl(run_dir / 'validation.jsonl', rec)
    rows = [json.loads(x) for x in (run_dir / 'validation.jsonl').read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r['rmse_out_union'] is not None]
    if rows:
        best = min(rows, key=lambda r: (r['rmse_out_union'], r['step']))
        write_json(run_dir / 'best_selection.json',
                   dict(step=best['step'], rmse_out_union=best['rmse_out_union'], rmse_union=best['rmse_union'],
                        ema_checkpoint=best['ema_checkpoint'], ema_checkpoint_sha256=best['ema_checkpoint_sha256'],
                        K=best['K'], n_items=best['n_items'],
                        rule='min mean rmse_out_union (dB) over the model_selection pack entries, EMA weights, '
                             'item = mean over its K draws (TASKF spec 6.4); ties -> earlier step'))
    print(f"[selection] step {step} rmse_out_union={summ['rmse_out_union']} rmse_union={summ['rmse_union']} "
          f"items={len(per_item)} K={K} nfe/draw={nfe} ({secs:.0f}s)", flush=True)
    return rec


# ----------------------------------------------------------------------------- training
def gpu_name(dev):
    return torch.cuda.get_device_name(dev) if dev.type == 'cuda' else None


def cmd_train(a):
    cfg = load_config(a.config, a.override)
    run = Path(a.run_dir or cfg['run_dir'])
    (run / 'checkpoints').mkdir(parents=True, exist_ok=True)
    resolved = run / 'config_resolved.json'
    if resolved.exists() and config_hash(json.loads(resolved.read_text())) != config_hash(cfg):
        raise SystemExit(f'{resolved} differs from the requested config (location fields aside); use a new run dir')
    write_json(resolved, cfg)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dev.type == 'cpu':
        torch.set_num_threads(a.threads)
    else:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = cfg['optim'].get('tf32', True)
        torch.backends.cudnn.benchmark = True
    d, o, seed = cfg['data'], cfg['optim'], int(cfg['train_seed'])
    torch.manual_seed(seed)
    fam = Family(cfg, dev)
    ema = copy.deepcopy(fam.net).eval().requires_grad_(False)
    data = FwdCache(d['forward_cache_dir'], d.get('train_split', 'train'), dev)
    sel = SelectionPack(d['selection_pack'], d.get('selection_split', 'model_selection'),
                        cfg['selection'].get('max_items'))
    if not (sel.complete and data.meta.get('complete_split', True)) and not a.allow_incomplete:
        raise SystemExit('selection pack or train cache is incomplete (built with --available-only); '
                         'a real run must select on every entry -- pass --allow-incomplete only for smoke tests')
    sampler = EpochSampler(len(data.items), o['global_batch'], seed)
    step, best, wall = 0, None, 0.0
    phase = 0
    opt = fam.make_optimizer(phase)
    latest = run / 'checkpoints' / 'latest.pt'
    resumed = None
    if latest.exists():
        st = torch.load(latest, map_location=dev, weights_only=False)
        if st.get('config_sha256') != config_hash(cfg):
            raise SystemExit(f'{latest} was written by a different config; refusing to resume')
        fam.net.load_state_dict(st['net'])
        ema.load_state_dict(st['ema'])
        step, wall = int(st['step']), float(st.get('wall_seconds', 0.0))
        phase = fam.phase(step)
        opt = fam.make_optimizer(phase)
        if st.get('opt_phase', 0) == phase:
            opt.load_state_dict(st['opt'])
        resumed = dict(step=step, wall_seconds=wall)
        print(f'resumed from {latest} at step {step}', flush=True)
    total = o['total_updates']
    stop = total if a.max_steps is None else min(total, step + a.max_steps)
    sel_steps = set(selection_steps(cfg))
    use_compile = cfg['model'].get('compile') and dev.type == 'cuda'
    compiled = {}

    def train_fn(ph):
        if ph not in compiled:
            m = fam.train_module(ph)
            compiled[ph] = torch.compile(m) if use_compile else m
        return compiled[ph]
    ema_fwd = torch.compile(ema) if use_compile and fam.name == 'ours' else ema
    info = dict(schema=SCHEMA, recipe=cfg.get('recipe'), train_seed=seed, config_sha256=config_hash(cfg),
                **fam.describe(), global_batch=o['global_batch'], total_updates=total,
                budget=dict(max_samples=BUDGET_SAMPLES, planned_samples=total * o['global_batch']),
                device=str(dev), gpu_name=gpu_name(dev), precision=o.get('precision'), compile=bool(use_compile),
                forward_cache=dict(dir=d['forward_cache_dir'], meta_sha256=sha256_file(data.meta_path),
                                   n_scenes=len(data.scene_keys), n_items=len(data.items),
                                   complete_split=data.meta.get('complete_split')),
                selection=dict(pack=sel.root, split=sel.split, n_items=len(sel.keys), complete_pack=sel.complete,
                               K=selection_K(cfg), sampler=cfg['selection'].get('sampler') if fam.name == 'ours' else None,
                               every=cfg['selection']['every'], steps=sorted(sel_steps)),
                augmentation=d.get('augmentation'), height_max_m=d.get('height_max_m', 100),
                sampler_epoch=sampler.describe(), environment=environment_info(), git=git_state(),
                argv=[sys.executable] + sys.argv, resumed=resumed,
                started=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    write_json(run / 'run_info.json', info)

    def status(state, **kw):
        write_json(run / 'STATUS.json', dict(state=state, step=step, total_updates=total,
                                             samples_seen=step * o['global_batch'], wall_seconds=round(wall, 1),
                                             gpu_hours=round(wall / 3600, 3) if dev.type == 'cuda' else 0.0,
                                             n_params=info['n_params'], device=str(dev), gpu_name=gpu_name(dev),
                                             best=best_now(), updated=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                             host=os.uname().nodename, **kw))

    def best_now():
        p = run / 'best_selection.json'
        return json.loads(p.read_text()) if p.exists() else None

    def save():
        atomic_save(dict(schema=SCHEMA, net=fam.net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                         opt_phase=phase, step=step, wall_seconds=wall, config_sha256=config_hash(cfg)), latest)

    print(f"{fam.name}: params={info['n_params']:,} items={len(data.items):,} batches/epoch={sampler.batches_per_epoch} "
          f"start={step} stop={stop} device={dev}", flush=True)
    status('running')
    acc, t_seg, t_log = [], time.time(), time.time()
    ema_p, ema_b = list(ema.parameters()), list(ema.buffers())
    net_p, net_b = list(fam.net.parameters()), list(fam.net.buffers())
    try:
        while step < stop:
            ph = fam.phase(step)
            if ph != phase:              # RadioUNet: optimiser + LR schedule restart, stage 1 frozen
                phase = ph
                opt = fam.make_optimizer(phase)
                print(f'[phase] step {step}: switch to phase {phase} (two-stage RadioUNet)', flush=True)
            lr = fam.lr(step)
            for pg in opt.param_groups:
                pg['lr'] = lr
            b = data.batch(data.items[sampler.indices(step)])
            cond = build_condition(b['height_m'], b['tx_rc'], b['tx_z'], b['macro'], d.get('height_max_m', 100))
            x0 = b['target']
            if d.get('augmentation') == 'd4':
                ag = torch.Generator().manual_seed(noise_seed(seed, step) + 7919)
                ks = torch.randint(0, 8, (o['global_batch'],), generator=ag).to(dev)
                aug = d4_batch(dict(cond=cond, target=x0), ks)
                cond, x0 = aug['cond'], aug['target']
            elif d.get('augmentation'):
                raise ValueError(f"unknown augmentation {d['augmentation']}")
            torch.manual_seed(dropout_seed(seed, step, 0))
            fam.net.train()
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda' and o.get('precision') == 'bf16'):
                loss = fam.loss(train_fn(phase), x0, cond, phase, noise_seed(seed, step)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(fam.trainable(phase), o['grad_clip'])
            opt.step()
            step += 1
            dec = ema_decay_at(step - 1 - fam.phase_start(step - 1), cfg)
            with torch.no_grad():
                torch._foreach_lerp_(ema_p, [p.detach() for p in net_p], 1.0 - dec)
                for be, bn in zip(ema_b, net_b):
                    be.copy_(bn)
            acc.append((loss.detach(), gn.detach()))
            if step % cfg.get('log_every', 100) == 0 or step == stop:
                if dev.type == 'cuda':
                    torch.cuda.synchronize()
                now = time.time()
                lv = float(torch.stack([x for x, _ in acc]).float().mean())
                if not math.isfinite(lv):
                    raise FloatingPointError(f'non-finite loss at step {step}')
                rec = dict(step=step, phase=phase, epoch=sampler.position(step)[0], loss=lv,
                           loss_db_rms=math.sqrt(max(lv, 0.0)) * RANGE if fam.name != 'ours' else None,
                           grad_norm=float(torch.stack([g for _, g in acc]).float().mean()), lr=lr, ema_decay=dec,
                           step_seconds=(now - t_log) / len(acc), imgs_per_s=len(acc) * o['global_batch'] / (now - t_log),
                           samples_seen=step * o['global_batch'],
                           max_mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == 'cuda' else 0.0,
                           time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
                append_jsonl(run / 'train.jsonl', rec)
                print(json.dumps(rec), flush=True)
                acc, t_log = [], time.time()
            if step in sel_steps:
                wall += time.time() - t_seg
                t_seg = time.time()
                run_selection(fam, ema, ema_fwd, sel, cfg, step, run)
                wall += time.time() - t_seg
                t_seg, t_log = time.time(), time.time()
            if step % cfg['checkpoint']['every'] == 0 or step == stop or step in sel_steps:
                wall += time.time() - t_seg
                t_seg = time.time()
                save()
                status('running')
                t_log = time.time()
    except BaseException as e:
        wall += time.time() - t_seg
        status('failed', error=repr(e))
        raise
    wall += time.time() - t_seg
    t_seg = time.time()
    status('done' if step >= total else 'stopped_early',
           stop_reason=None if step >= total else f'--max-steps reached at {step}')
    info.update(finished=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), final_step=step,
                samples_seen=step * o['global_batch'], wall_seconds=round(wall, 1),
                gpu_hours=round(wall / 3600, 3) if dev.type == 'cuda' else 0.0, best_selection=best_now())
    write_json(run / 'run_info.json', info)


# ----------------------------------------------------------------------------- predict
def resolve_ckpt(run, which):
    if which in (None, 'best'):
        p = run / 'best_selection.json'
        if p.exists():
            b = json.loads(p.read_text())
            path = run / b['ema_checkpoint']
            if sha256_file(path) != b['ema_checkpoint_sha256']:
                raise SystemExit(f'{path} does not match the sha256 in best_selection.json')
            return path, 'best_selection'
        if which == 'best':
            raise SystemExit(f'{p} missing')
        which = 'latest'
    if which == 'latest':
        return run / 'checkpoints' / 'latest.pt', 'latest'
    return Path(which), 'path'


def cmd_predict(a):
    run = Path(a.run_dir)
    cfg = check_config(json.loads((run / 'config_resolved.json').read_text()))
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dev.type == 'cpu':
        torch.set_num_threads(a.threads)
    fam = Family(cfg, dev)
    ck_path, ck_kind = resolve_ckpt(run, a.ckpt)
    st = torch.load(ck_path, map_location=dev, weights_only=False)
    if st.get('config_sha256') != config_hash(cfg):
        raise SystemExit(f'{ck_path} was written by a different config')
    fam.net.load_state_dict(st['ema'])
    net = fam.net.eval()
    zi = dict(np.load(TE.pack_paths(a.split, a.pack)[0]))        # model-side: the public inputs file only
    pos = {str(k): i for i, k in enumerate(zi['scene_key'])}
    if a.heights_npz:
        hz = np.load(a.heights_npz)
        keys = [str(k) for k in hz['scene_key']]
        heights = np.asarray(hz['heights'], np.float32)
        if heights.ndim != 4 or heights.shape[2:] != (N, N) or len(heights) != len(keys):
            raise SystemExit(f'heights must be [n,K,{N},{N}] with one scene_key per row, got {heights.shape}')
        missing = [k for k in keys if k not in pos]
        if missing:
            raise SystemExit(f'{len(missing)} scene_keys not in the pack inputs, e.g. {missing[:3]}')
        rows = [pos[k] for k in keys]
        if 'tx' in hz.files and not np.array_equal(hz['tx'].astype(int), zi['tx'][rows].astype(int)):
            raise SystemExit('tx of the heights file differs from the pack entries')
        K = heights.shape[1]
        source = dict(kind='heights_npz', path=str(a.heights_npz), sha256=sha256_file(a.heights_npz))
    else:
        keys = [str(k) for k in zi['scene_key']]
        if a.keys:
            keys = [k for k in keys if k in set(a.keys)]
        if a.limit:
            keys = keys[:a.limit]
        rows = [pos[k] for k in keys]
        heights = zi['heights'][rows].astype(np.float32)
        K = a.k or (4 if fam.name == 'ours' else 1)
        source = dict(kind='pack_inputs', path=str(TE.pack_paths(a.split, a.pack)[0]))
    if fam.name != 'ours' and not a.heights_npz and K != 1:
        raise SystemExit('a deterministic model submits K = 1 (spec section 1)')
    out = Path(a.out)
    if out.exists() and any(out.glob('*.npz')) and not a.overwrite:
        raise SystemExit(f'{out} already holds shards (score globs every *.npz); use a new --out or --overwrite')
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob('*.npz'):
        f.unlink()
    sampler = dict(cfg['selection'].get('sampler', {})) if fam.name == 'ours' else {}
    if a.steps:
        sampler['steps'] = a.steps
    if a.noise_scale is not None:
        sampler['noise_scale'] = a.noise_scale
    seed_base = a.seed_base
    tx_rc, tx_z, macro, txs = zi['tx_rc'][rows], zi['tx_z'][rows], zi['macro'][rows], zi['tx'][rows].astype(int)
    t0, info, shard, buf = time.time(), {}, 0, []

    def flush():
        nonlocal shard, buf
        if not buf:
            return
        idx = [i for i, _ in buf]
        maps = np.stack([m for _, m in buf]).astype(np.float16)
        if not np.isfinite(maps).all():
            raise ValueError('non-finite prediction')
        np.savez(out / f'part_{shard:05d}.npz', scene_key=np.array([keys[i] for i in idx]), tx=txs[idx],
                 maps=maps)
        shard, buf = shard + 1, []
    for idx, maps, info in predict_entries(fam, net, heights, tx_rc, tx_z, macro, keys, K, seed_base, sampler,
                                           cfg['optim'].get('precision', 'bf16'), a.rows_per_batch,
                                           cfg['data'].get('height_max_m', 100)):
        for j, i in enumerate(idx):
            buf.append((i, np.clip(maps[j], FLOOR, CEIL)))
            if len(buf) >= a.shard_size:
                flush()
    flush()
    meta = dict(schema=SCHEMA, run_dir=str(run), family=fam.name, recipe=cfg.get('recipe'), train_seed=cfg['train_seed'],
                checkpoint=str(ck_path), checkpoint_kind=ck_kind, checkpoint_step=int(st['step']),
                checkpoint_sha256=sha256_file(ck_path), split=a.split, pack=str(a.pack), source=source,
                n_entries=len(keys), K=K, shards=shard, sampler=info if fam.name == 'ours' else dict(sampler='deterministic'),
                noise_scale=float(sampler.get('noise_scale', 1.0)) if fam.name == 'ours' else None,
                seed_rule=f'evaluation.draw_seed({seed_base}, crc32(scene_key), k)' if fam.name == 'ours' else None,
                height_max_m=cfg['data'].get('height_max_m', 100), device=str(dev), gpu_name=gpu_name(dev),
                seconds=round(time.time() - t0, 1), written=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    write_json(out.parent / f'{out.name}_predict_info.json', meta)
    print(json.dumps({k: meta[k] for k in ('family', 'n_entries', 'K', 'shards', 'checkpoint_step', 'seconds')}
                     | dict(out=str(out))), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--config', required=True)
    t.add_argument('--run-dir')
    t.add_argument('--max-steps', type=int)
    t.add_argument('--override', action='append', default=[], help='JSON deep-merged into the config (smoke)')
    t.add_argument('--threads', type=int, default=1, help='torch threads on CPU')
    t.add_argument('--allow-incomplete', action='store_true', help='smoke only: train/select on partial data')
    p = sub.add_parser('predict')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--ckpt', default=None, help="'best' (default if present), 'latest' or a checkpoint path")
    p.add_argument('--pack', default=str(TE.PACK))
    p.add_argument('--split', default='model_selection')
    p.add_argument('--heights-npz', help='(b) float heights [n,K,256,256] + scene_key [n] (+ tx [n])')
    p.add_argument('--out', required=True, help='shard directory (only shards of this submission)')
    p.add_argument('--k', type=int, help='(a) draws per entry (default: 4 ours, 1 deterministic)')
    p.add_argument('--keys', nargs='*')
    p.add_argument('--limit', type=int)
    p.add_argument('--steps', type=int, help='override the DDIM steps (ours; smoke / TASKF amendment 2 grid)')
    p.add_argument('--noise-scale', type=float, help='scale of the initial DDIM noise x_T (ours; TASKF amendment 2 grid)')
    p.add_argument('--seed-base', type=int, default=PREDICT_SEED_BASE)
    p.add_argument('--rows-per-batch', type=int, default=64)
    p.add_argument('--shard-size', type=int, default=64)
    p.add_argument('--overwrite', action='store_true')
    p.add_argument('--threads', type=int, default=1)
    a = ap.parse_args()
    dict(train=cmd_train, predict=cmd_predict)[a.cmd](a)


if __name__ == '__main__':
    main()
