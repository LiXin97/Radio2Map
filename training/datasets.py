"""Scene-level datasets over the compact cache built by build_cache.py.

Data contract (every path returns the same tensors):
  condition        [C,256,256]  power_only=[Y]; power_mask=[Y,M]; mask_only=[0,M]; prior_only=[0,0]
  height           [1,256,256]  H = clip(raw,0,S)/S, S = common.HEIGHT_SCALE_M (100 m on v1, 255 m on v2)
  occupancy        [1,256,256]  B = raw > 0 (supervision / oracle only, never an input)
  observation_mask [1,256,256]  M from trajectory coordinates
  scene_key, tx_ids, trajectory_ids
with Y = M * clip((RSSI+120)/50, 0, 1) and 0 at unobserved pixels. No dense RSSI,
GT height, GT occupancy or TX indicator is ever placed in the condition.

Two access paths share one definition:
  * ProspectiveDataset: per-example CPU/NumPy path (torch Dataset), the reference.
  * GPUSplit: the whole split resident on one GPU; gathers a batch with pure
    tensor ops. Used by the trainer and evaluator; tested equal to the CPU path.
"""
import json
import zlib
from pathlib import Path

import numpy as np
import torch

from common import HEIGHT_SCALE_M, CODE_DIR, POWER_HIGH_DBM, POWER_LOW_DBM, check_data_version, sha256_json
from txgeom import TX_MODES, load_txpos, tx_features

CONDITIONS = ('power_only', 'power_mask', 'mask_only', 'prior_only')
# heightMap.npy is int8; buildings taller than 127 m are stored wrapped (e.g. 160 m -> -96).
# 'int8_as_uint8' decodes them as uint8 (0..255 m); 'raw' keeps the int8 values.
HEIGHT_DECODES = ('int8_as_uint8', 'raw')
CONDITION_CHANNELS = dict(power_only=1, power_mask=2, mask_only=2, prior_only=2)   # single-TX


def condition_channels(mode, n_tx=1):
    """Channels of the condition for n_tx power maps sharing one mask."""
    if mode in TX_MODES:                     # per-TX feature groups + the shared mask (txgeom.tx_features)
        return TX_MODES[mode] * n_tx + 1
    return dict(power_only=n_tx, power_mask=n_tx + 1, mask_only=2, prior_only=2)[mode]


def cfg_condition_channels(cfg):
    return condition_channels(cfg['condition_mode'], cfg['data'].get('n_tx', 1))
POWER_RANGE = float(POWER_HIGH_DBM - POWER_LOW_DBM)
_BITS = np.array([128, 64, 32, 16, 8, 4, 2, 1], dtype=np.uint8)


def decode_height(raw, decode):
    """raw heightMap values (float) -> metres under the chosen decode."""
    if decode == 'raw':
        return raw
    if decode == 'int8_as_uint8':
        return raw + 256 * (raw < 0)
    raise ValueError(f'unknown height decode {decode}')


def encode_condition(power, mask, mode):
    """power: normalised clipped RSSI in [0,1] (any value where mask==0); mask: {0,1}.

    power is [...,H,W] (one TX) or [...,T,H,W] (T transmitters sharing the mask); mask is [...,H,W].
    NumPy or torch. Returns [...,C,H,W] with C = T (power_only), T+1 (power_mask) or 2 (mask_only, prior_only):
    power_mask = [Y_1..Y_T, M]; mask_only = [0, M]; prior_only = [0, 0].
    """
    lib = torch if isinstance(power, torch.Tensor) else np
    if power.ndim == mask.ndim:                                # single TX -> T axis
        power = power[..., None, :, :] if lib is np else power.unsqueeze(-3)
    m = mask[..., None, :, :] if lib is np else mask.unsqueeze(-3)
    y = power * m
    cat = (lambda xs: torch.cat(xs, dim=-3)) if lib is torch else (lambda xs: np.concatenate(xs, axis=-3))
    zero = lib.zeros_like(m)
    if mode == 'power_only':
        return y
    if mode == 'power_mask':
        return cat([y, m])
    if mode == 'mask_only':
        return cat([zero, m])
    if mode == 'prior_only':
        return cat([zero, zero])
    raise ValueError(f'unknown condition mode {mode}')


class CacheSplit:
    """Memory-mapped view of one split of the cache."""

    def __init__(self, cache_dir, split):
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.meta = json.loads((self.cache_dir / f'{split}_meta.json').read_text())
        check_data_version(self.meta, f'{cache_dir}/{split}')
        self.height = np.load(self.cache_dir / f'{split}_height.npy', mmap_mode='r')
        self.rssi = np.load(self.cache_dir / f'{split}_rssi.npy', mmap_mode='r')
        self.mask = np.load(self.cache_dir / f'{split}_mask.npy', mmap_mode='r')
        self.scene_keys = self.meta['scene_keys']
        self.tx_ids = self.meta['tx_ids']
        self.traj_ids = self.meta['traj_ids']
        self.tx_pos = {tx: i for i, tx in enumerate(self.tx_ids)}
        self.traj_pos = {tr: i for i, tr in enumerate(self.traj_ids)}
        self.index_pairs = [tuple(p) for p in self.meta['index_pairs']]
        # v2 routes r3 (cache schema radio2map-v2bench-cache-2, meta route_rule 'r3-16draw4'): the mask
        # array holds one slot per drive of the pool (meta pool_size); the trajectory id of an item is a draw number.
        # Draw 0 = the fixed given drives (meta given_drives, 0-3: selection / test / holdout; an empty one is simply
        # empty); draw d >= 1: rng = default_rng([draw_seed, crc32(scene_key), tx, d]), n = draw_min if
        # draw_min == draw_max else rng.integers(draw_min, draw_max + 1), then min(n, #non-empty) drives taken
        # uniformly without replacement from the scene's non-empty drives. The mask is the OR of the drawn drives:
        # a function of (scene key, tx, draw) and the seed only.
        self.route_rule = self.meta.get('route_rule')
        if self.route_rule is not None:
            if self.route_rule != 'r3-16draw4' or self.mask.shape[1] != self.meta['pool_size']:
                raise ValueError(f'unknown route rule {self.route_rule} or mask / pool_size mismatch')
            self.draw_min, self.draw_max = int(self.meta['draw_min']), int(self.meta['draw_max'])
            self.draw_seed = int(self.meta['draw_seed'])
            self.given_slots = [int(v) for v in self.meta['given_drives']]
            self.nonempty = [np.flatnonzero(v) for v in self.meta['drive_nonempty']]
            self.scene_crc = [zlib.crc32(k.encode()) for k in self.scene_keys]
        self.densities = [float(d) for d in self.meta.get('densities', [1.0])]
        self.multi_index = self.meta.get('multi_index')
        if len(self.scene_keys) != len(self.height):
            raise ValueError('cache meta and arrays disagree')
        if self.mask.ndim != (5 if len(self.densities) > 1 else 4):
            raise ValueError('mask array layout does not match the recorded densities')

    def density_level(self, density):
        """Index of a density value in the cache (density None -> full support)."""
        if density is None:
            return len(self.densities) - 1
        if float(density) not in self.densities:
            raise KeyError(f'density {density} not in cache densities {self.densities}')
        return self.densities.index(float(density))

    def drive_slots(self, scene_idx, tx, draw):
        """r3: mask slots of item (scene, tx, draw); see __init__."""
        if int(draw) == 0:
            return list(self.given_slots)
        ne = self.nonempty[scene_idx]
        rng = np.random.default_rng([self.draw_seed, self.scene_crc[scene_idx], int(tx), int(draw)])
        n = self.draw_min if self.draw_min == self.draw_max else int(rng.integers(self.draw_min, self.draw_max + 1))
        return sorted(int(v) for v in rng.choice(ne, min(n, len(ne)), replace=False))

    def packed_mask(self, scene_idx, traj, density=None, tx=None):
        if self.route_rule is not None:
            if tx is None:
                raise ValueError('r3 caches need the TX id of the item to draw its drives')
            return np.bitwise_or.reduce(self.mask[scene_idx][self.drive_slots(scene_idx, tx, traj)], axis=0)
        m = self.mask[scene_idx, self.traj_pos[traj]]
        return m if self.mask.ndim == 4 else m[self.density_level(density)]

    def __len__(self):
        return len(self.scene_keys)

    def example(self, scene_idx, tx, traj, mode, height_decode='int8_as_uint8', density=None):
        """tx: one TX id or a list of TX ids (power channels Y_1..Y_T share the trajectory mask)."""
        txs = [int(t) for t in (tx if isinstance(tx, (list, tuple, np.ndarray)) else [tx])]
        raw = decode_height(np.asarray(self.height[scene_idx], dtype=np.float32), height_decode).astype(np.float32)
        mask = np.unpackbits(self.packed_mask(scene_idx, traj, density, tx=txs[0]), axis=-1).astype(np.float32)
        power = np.stack([self.rssi[scene_idx, self.tx_pos[t]].astype(np.float32) / POWER_RANGE for t in txs])
        return dict(condition=encode_condition(power, mask, mode).astype(np.float32),
                    height=(np.clip(raw, 0, HEIGHT_SCALE_M) / HEIGHT_SCALE_M)[None].astype(np.float32),
                    occupancy=(raw > 0).astype(np.float32)[None],
                    observation_mask=mask[None],
                    scene_key=self.scene_keys[scene_idx], tx_ids=txs, trajectory_ids=[int(traj)])


def expand_items(n_scenes, pairs):
    """Every (scene, pair) combination, scene-major. Returns int64 [n,3] = scene, tx, traj."""
    pairs = np.asarray(pairs, dtype=np.int64)
    scenes = np.repeat(np.arange(n_scenes, dtype=np.int64), len(pairs))
    return np.concatenate([scenes[:, None], np.tile(pairs, (n_scenes, 1))], axis=1)


def fixed_items(n_scenes, tx=1, traj=0):
    """Items [n, 3 + (T-1)]: (scene, tx_1, traj, tx_2, ..., tx_T); tx may be an int or a list."""
    txs = [int(t) for t in (tx if isinstance(tx, (list, tuple)) else [tx])]
    cols = [np.arange(n_scenes), np.full(n_scenes, txs[0]), np.full(n_scenes, traj)] + [np.full(n_scenes, t) for t in txs[1:]]
    return np.stack(cols, axis=1).astype(np.int64)


def expand_multi_items(n_scenes, entries, n_tx):
    """Multi-TX index (cache meta 'multi_index'): every (scene, entry) with the first n_tx TX of each entry."""
    rows = []
    for e in entries:
        if len(e['tx']) < n_tx:
            raise ValueError('index entry has fewer TX than n_tx')
        rows.append([e['tx'][0], e['traj']] + list(e['tx'][1:n_tx]))
    rows = np.asarray(rows, dtype=np.int64)
    scenes = np.repeat(np.arange(n_scenes, dtype=np.int64), len(rows))
    return np.concatenate([scenes[:, None], np.tile(rows, (n_scenes, 1))], axis=1)


def item_tx_ids(row):
    """TX ids of one item row (scene, tx_1, traj, tx_2, ...)."""
    row = [int(v) for v in row]
    return [row[1]] + row[3:]


def cfg_items(cfg, n_scenes, traj=None):
    """Fixed per-scene evaluation/selection items for a run config (canonical TX list, trajectory 0)."""
    d = cfg['data']
    tx = d.get('selection_tx_list') or d.get('selection_tx', 1)
    return fixed_items(n_scenes, tx, d.get('selection_traj', 0) if traj is None else traj)


class ProspectiveDataset(torch.utils.data.Dataset):
    def __init__(self, cache_dir, split, mode, items=None, height_decode='int8_as_uint8'):
        if mode not in CONDITIONS:
            raise ValueError(mode)
        self.data = CacheSplit(cache_dir, split)
        self.mode, self.height_decode = mode, height_decode
        self.items = expand_items(len(self.data), self.data.index_pairs) if items is None else np.asarray(items)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        scene, tx, traj = (int(v) for v in self.items[i])
        ex = self.data.example(scene, tx, traj, self.mode, self.height_decode)
        for k in ('condition', 'height', 'occupancy', 'observation_mask'):
            ex[k] = torch.from_numpy(ex[k])
        return ex


def _upload(arr, device, chunk=256):
    """Copy a (memory-mapped) array to the device in chunks, bounding host memory."""
    out = torch.empty(arr.shape, dtype=torch.from_numpy(np.empty(0, arr.dtype)).dtype, device=device)
    for i in range(0, len(arr), chunk):
        out[i:i + chunk] = torch.from_numpy(np.ascontiguousarray(arr[i:i + chunk])).to(device)
    return out


class GPUSplit:
    """Whole split resident on a device; batch gather is pure tensor indexing."""

    def __init__(self, cache_dir, split, device, mode, load_rssi=True, height_decode='int8_as_uint8',
                 rssi_on_device=True, density=None, txpos_dir=None, dense_power=False, obs_process=None):
        if mode not in CONDITIONS and mode not in TX_MODES:
            raise ValueError(mode)
        self.obs_process = obs_process      # S5 matched observation process (obs_process.py); None = unchanged
        if obs_process and (txpos_dir or dense_power):
            raise ValueError('obs_process is defined for plain conditions only')
        self.data = CacheSplit(cache_dir, split)
        self.mode, self.height_decode = mode, height_decode
        self.dense_power = dense_power      # P4-B surrogate target only; conditions are built from power * mask
        self.device = torch.device(device)
        d = self.data
        # height_raw holds decoded heights in metres (unclipped)
        self.height_raw = decode_height(_upload(d.height, self.device), height_decode)
        self.density = density
        if d.mask.ndim == 5:          # multi-density cache: keep only the requested level on the device
            self.mask_packed = _upload(d.mask[:, :, d.density_level(density)], self.device)
        else:
            if density is not None and float(density) != 1.0:
                raise KeyError('cache has no density levels')
            self.mask_packed = _upload(d.mask, self.device)
        # prior_only / mask_only never read RSSI; skipping the upload also proves it.
        # rssi_on_device=False keeps RSSI in the (page-cached, process-shared) memmap and
        # gathers the batch on the host: identical values, less device memory.
        self.rssi, self.rssi_host = None, None
        # dense_power (P4-B surrogate, S3a radio-map target) needs RSSI even when the condition does not
        # (S3a mask_only); the condition is still built by encode_condition from the mode alone.
        if load_rssi and (mode in ('power_only', 'power_mask', 'tx_a0', 'tx_a1') or dense_power):
            if rssi_on_device:
                self.rssi = _upload(d.rssi, self.device)
            else:
                self.rssi_host = d.rssi
                self.tx_pos_np = np.full(max(d.tx_ids) + 1, -1, dtype=np.int64)
                self.tx_pos_np[d.tx_ids] = np.arange(len(d.tx_ids))
        self.tx_lookup = torch.full((max(d.tx_ids) + 1,), -1, dtype=torch.long)
        self.tx_lookup[torch.tensor(d.tx_ids)] = torch.arange(len(d.tx_ids))
        self.traj_lookup = torch.full((max(d.traj_ids) + 1,), -1, dtype=torch.long)
        self.traj_lookup[torch.tensor(d.traj_ids)] = torch.arange(len(d.traj_ids))
        self.tx_lookup, self.traj_lookup = self.tx_lookup.to(self.device), self.traj_lookup.to(self.device)
        self.bits = torch.tensor(_BITS, device=self.device)
        self.txpos = None
        if mode in TX_MODES:
            # P4: TX positions from artifacts/txpos_v1 (build_txpos.py), indexed [scene, tx id]; the table's scene
            # order must be the cache's (checked by hash), so v1 and v2 caches both work
            self.txpos = load_txpos(split, d.scene_keys, txpos_dir).to(self.device)

    @property
    def scene_keys(self):
        return self.data.scene_keys

    def batch(self, items, obs_gen=None):
        """items: int64 [B,3+(T-1)] = (scene, tx_1, traj, tx_2, ..., tx_T) on any device.

        obs_gen: generator for the S5 observation process during training (one per (train_seed, step));
        without it the process uses one fixed generator per scene (selection / evaluation)."""
        items = torch.as_tensor(items, device=self.device)
        tx_cols = [1] + list(range(3, items.shape[1]))
        scene, traj = items[:, 0], self.traj_lookup[items[:, 2]]
        tx = torch.stack([self.tx_lookup[items[:, c]] for c in tx_cols], 1)       # [B,T]
        if (tx < 0).any() or (traj < 0).any():
            raise KeyError('TX or trajectory id not present in cache')
        if self.data.route_rule is None:
            packed = self.mask_packed[scene, traj]                  # [B,256,32]
        else:                                                       # r3: OR of the drives drawn for each item
            it = items[:, :3].cpu().numpy()
            sl = [self.data.drive_slots(int(a), int(b), int(c)) for a, b, c in it]
            w = max(len(v) for v in sl)
            slots = torch.as_tensor([v + [v[0]] * (w - len(v)) for v in sl], device=self.device)   # [B,W]
            packed = self.mask_packed[scene, slots[:, 0]]
            for j in range(1, w):
                packed = packed | self.mask_packed[scene, slots[:, j]]
        mask = ((packed.unsqueeze(-1) & self.bits) > 0).flatten(-2).float()   # [B,256,256]
        if self.rssi is not None:
            power = self.rssi[scene.unsqueeze(1), tx].float() / POWER_RANGE           # [B,T,256,256]
        elif self.rssi_host is not None:
            it = items.cpu().numpy()
            block = np.empty((len(it), len(tx_cols), *self.rssi_host.shape[-2:]), dtype=np.uint8)
            for j, c in enumerate(tx_cols):
                txp = self.tx_pos_np[it[:, c]]
                order = np.lexsort((txp, it[:, 0]))          # sorted reads, then undo the order
                block[order, j] = self.rssi_host[it[order, 0], txp[order]]
            power = torch.from_numpy(block).to(self.device, non_blocking=False).float() / POWER_RANGE
        else:
            power = torch.zeros((len(items), len(tx_cols), *mask.shape[-2:]), device=self.device)
        raw = self.height_raw[scene]
        if self.obs_process:
            from obs_process import apply, apply_per_scene
            power, mask = (apply(power, mask, self.obs_process, obs_gen) if obs_gen is not None
                           else apply_per_scene(power, mask, self.obs_process, scene))
        if self.txpos is not None:
            txp = self.txpos[scene.unsqueeze(1), torch.stack([items[:, c] for c in tx_cols], 1)]   # [B,T,2]
            if torch.isnan(txp).any():
                raise KeyError('TX position missing')
            cond = tx_features(power, mask, txp, self.mode)
        else:
            cond = encode_condition(power, mask, self.mode)
        if self.dense_power:
            return dict(power=power, height=(raw.clamp(0, HEIGHT_SCALE_M) / HEIGHT_SCALE_M).unsqueeze(1),
                        observation_mask=mask.unsqueeze(1), condition=cond)
        return dict(condition=cond,
                    height=(raw.clamp(0, HEIGHT_SCALE_M) / HEIGHT_SCALE_M).unsqueeze(1),
                    occupancy=(raw > 0).float().unsqueeze(1),
                    observation_mask=mask.unsqueeze(1))


class EpochSampler:
    """Deterministic global batches: a permutation per epoch from (seed, epoch).

    Global batch b of epoch e is perm[e][b*B:(b+1)*B]; rank r of W takes the
    strided slice [r::W], so the global sample sequence does not depend on W.
    Only full batches are used (drop_last). Position is a pure function of the
    global step, so resuming needs nothing beyond the step counter.
    """

    def __init__(self, n_items, global_batch, seed):
        self.n_items, self.global_batch, self.seed = int(n_items), int(global_batch), int(seed)
        self.batches_per_epoch = self.n_items // self.global_batch
        if self.batches_per_epoch < 1:
            raise ValueError('global batch larger than dataset')
        self._epoch, self._perm = None, None

    def position(self, step):
        return divmod(int(step), self.batches_per_epoch)

    def indices(self, step, rank=0, world_size=1):
        epoch, b = self.position(step)
        if epoch != self._epoch:
            self._perm = np.random.default_rng([self.seed, epoch]).permutation(self.n_items)
            self._epoch = epoch
        glob = self._perm[b * self.global_batch:(b + 1) * self.global_batch]
        return glob[rank::world_size]

    def describe(self):
        first = np.random.default_rng([self.seed, 0]).permutation(self.n_items)[:8].tolist()
        return dict(n_items=self.n_items, global_batch=self.global_batch, seed=self.seed,
                    batches_per_epoch=self.batches_per_epoch, first_epoch0_items=first,
                    rule='perm_e = default_rng([seed, e]).permutation(n_items); rank slice [r::W]',
                    epoch0_perm_sha256=sha256_json(np.random.default_rng([self.seed, 0]).permutation(self.n_items).tolist()))
