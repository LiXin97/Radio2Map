"""T12 test inference: K raw draws per test item from a run's selected EMA, written in the formats the existing scorers
read. No scores here.

Model, sampler and decoding are the locked t12_edit.py (imported unchanged), exactly as the in-run selection uses them
(EditTrainer.inverse_inputs / forward_inputs / sample, t12_lora.vae_decode avg_pool2d 512 -> 256 on the RGB, then the
nearest-LUT decode rgb_height / decode_power). The only differences from selection, all registered:
  * items: the test split's (scene, TX alias 0 = test_tx_k, draw 0) / the TASKF test pack entries, all of them;
  * seeds: entry_seed(300000000, scene_key, k) in both directions (selection: base 100000000);
  * clips before writing: heights [0, 255] m, power [-120, -70] dBm (no-ops for LUT-decoded values).
EMA: the run's own best_selection_<direction>.json (step, ema_checkpoint relative to the run dir, sha256 checked);
the json's metric value is never read into the output or printed (blind rule).

  inverse -> <out>/<cond>/<split>/shard_NNNN.npz (np.savez_compressed: scene_key [n] str, tx [n] int64 = test_tx_k,
             heights [n,K,256,256] float16 m; <= 64 rows per shard, rows sorted by scene_key, tmp + os.replace) and
             <out>/MANIFEST.json (fc_eval_r3.py check: index_sha256, K, shards {path: sha256, rows} + provenance)
  forward -> <out>/<name>_<split>/part_NNNNN.npz (np.savez: scene_key, tx, maps [n,K,256,256] float16 dBm; one part
             per rank, pack order) and <out>/<name>_<split>_predict_info.json (seed_rule, checkpoint, sampler, K, n)

usage (8 GPUs; the run's train cache + latents must exist on a local disk):
  torchrun --standalone --nproc_per_node=8 t12_edit_test.py inverse --run-dir RUN --cache DIR --split id_test \
      --cond g4 --out preds_r3/<run> [--config CFG] [--ema EMA.pt] [--max-items N]
  torchrun --standalone --nproc_per_node=8 t12_edit_test.py forward --run-dir RUN --pack ROOT --split id_test \
      --name <run> --out DIR [--config CFG] [--ema EMA.pt] [--max-items N]
--cond v205: --cache = data/v2_eval_variants_r3, --split = the variant name, written to <out>/v205/<variant>/.
--split v2plus_test (a separately frozen test-only set, TEST_SETS): test_tx_k and the MANIFEST
index_sha256 come from its own index data/v2plus_test/V2PLUS_TEST_INDEX.jsonl, not FREEZE_INDEX, so it needs its own
--out (MANIFEST.json there; the entry uses <pred>/v2plus_test); forward records PACKS_v2plus_test.json of its pack.
The cache / pack files are named v2plus_test_* (built as ood_test, renamed; contents unchanged).
--script t12_edit_abl.py: edit-path ablations (R1-R3, R5-R7): its AblTrainer, and its height code (R1 gray) set
from the config before drawing (t12_edit looks rgb_height / height_rgb up at call time). R4 / QI (t12_lora*) are
not handled here.
Restartable: a shard / part whose file exists and whose rows match is kept, not redrawn.
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t12_edit as E  # noqa: E402  (locked; imported only)

TEST_SEED_BASE = 300000000
SEED_RULE = 'evaluation.draw_seed(300000000, zlib.crc32(scene_key utf-8), k) = forward_v1resim.entry_seed(300000000, scene_key, k)'
ROWS_PER_SHARD = 64
H_CLIP, P_CLIP = (0.0, 255.0), (-120.0, -70.0)
HERE = Path(__file__).resolve().parent
FREEZE_INDEX = HERE.parents[1] / 'data' / 'v2_freeze' / 'FREEZE_INDEX.jsonl'
TEST_SETS = {'v2plus_test': HERE.parents[1] / 'data' / 'v2plus_test' / 'V2PLUS_TEST_INDEX.jsonl'}   # split -> own index


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def code_shas():
    return {f: sha256_file(HERE / f) for f in ('t12_edit_test.py', 't12_edit.py', 't12_edit_abl.py', 't12_lora.py',
                                               'forward_v1resim.py', 'datasets.py', 'evaluation.py')}


def trainer_factory(script, cfg):
    """t12_edit.EditTrainer, or t12_edit_abl.AblTrainer with the config's height code set (module-level switch)."""
    if script == 't12_edit.py':
        return E.EditTrainer
    import t12_edit_abl as A
    A.set_code(A.code_of(cfg))
    return A.AblTrainer


def resolve_ema(run_dir, direction, ema=None):
    """-> (path, step, sha256) of the selected EMA; only step / path / sha are taken from the best json."""
    if ema:
        p = Path(ema)
        return p, int(torch.load(p, map_location='cpu', weights_only=False)['step']), sha256_file(p)
    rec = json.loads((Path(run_dir) / f'best_selection_{direction}.json').read_text())
    p = Path(run_dir) / rec['ema_checkpoint']
    got = sha256_file(p)
    if got != rec['ema_checkpoint_sha256']:
        raise SystemExit(f'{p}: sha256 {got} != best_selection_{direction}.json {rec["ema_checkpoint_sha256"]}')
    return p, int(rec['step']), got


def test_tx(split, keys, cache):
    """scene_key ('<city>/<tile_id>', FREEZE_INDEX 'city') -> the real test_tx_k from FREEZE_INDEX (not the cache
    alias 0; a TEST_SETS split: its own index); a split meta carrying its own test_tx_k must agree."""
    t = {}
    with open(TEST_SETS.get(split, FREEZE_INDEX)) as f:
        for line in f:
            r = json.loads(line)
            t[f"{r['city']}/{r['tile_id']}"] = int(r['test_tx_k'])
    m = json.loads((Path(cache) / f'{split}_meta.json').read_text())
    if m.get('test_tx_k') is not None:
        own = dict(zip(m['scene_keys'], map(int, m['test_tx_k'])))
        bad = [k for k in keys if own.get(k) != t[k]]
        if bad:
            raise SystemExit(f'{split}: meta test_tx_k != FREEZE_INDEX for {len(bad)} keys, e.g. {bad[:3]}')
    return np.array([t[k] for k in keys], np.int64)


def write_npz(path, compressed, **arrays):
    """tmp + os.replace; returns the sha256 of the final file."""
    tmp = path.with_name(path.name[:-4] + '.tmp.npz')
    (np.savez_compressed if compressed else np.savez)(tmp, **arrays)
    os.replace(tmp, path)
    return sha256_file(path)


def shard_ok(path, keys):
    try:
        with np.load(path, allow_pickle=False) as z:
            return [str(k) for k in z['scene_key']] == list(keys)
    except Exception:
        return False


# ----------------------------------------------------------------------------- draws (selection code, test seeds)
@torch.no_grad()
def inverse_draws(tr, sp, idx, keys, K):
    """t12_edit.EditTrainer.inverse_draws with items (scene, 0, 0) of split sp and the test seeds -> metres [n,K,N,N]."""
    chunk = np.array([[i, 0, 0] for i in idx], np.int64)
    b = sp.batch(torch.as_tensor(chunk))
    ks0 = torch.zeros(len(chunk), dtype=torch.long, device=tr.device)
    img, ref, pr = tr.inverse_inputs(b, ks0)
    rep = lambda t: t.repeat_interleave(K, 0)  # noqa: E731
    seeds = [E.entry_seed(TEST_SEED_BASE, k_, k) for k_ in keys for k in range(K)]
    rgb = tr.sample(rep(img), E.T.pack(rep(ref), tr.vb), [p for p in pr for _ in range(K)], seeds)
    return E.rgb_height(rgb, tr.hmax, tr.hmap, tr.L).view(len(chunk), K, E.N, E.N)


@torch.no_grad()
def forward_draws(tr, sp, idx, K):
    """t12_edit.EditTrainer.forward_draws on pack sp with the test seeds -> dBm [n,K,N,N]."""
    dev = tr.device
    h = torch.as_tensor(sp.heights[idx].astype(np.float32), device=dev)
    rc = torch.as_tensor(sp.tx_rc[idx], dtype=torch.float32, device=dev)
    z = torch.as_tensor(sp.tx_z[idx], dtype=torch.float32)
    m = torch.as_tensor(sp.macro[idx])
    img, ref, pr = tr.forward_inputs(h, rc, z, m, torch.zeros(len(idx), dtype=torch.long, device=dev))
    rep = lambda t: t.repeat_interleave(K, 0)  # noqa: E731
    seeds = [E.entry_seed(TEST_SEED_BASE, sp.keys[i], k) for i in idx for k in range(K)]
    rgb = tr.sample(rep(img), E.T.pack(rep(ref), tr.vb), [p for p in pr for _ in range(K)], seeds)
    return E.decode_power(rgb, tr.L).view(len(idx), K, E.N, E.N)


# ----------------------------------------------------------------------------- inverse
def plan_shards(keys, n_items):
    """item indices sorted by scene_key, cut into <= 64-row shards."""
    order = sorted(range(n_items), key=lambda i: keys[i])
    return [order[a:a + ROWS_PER_SHARD] for a in range(0, len(order), ROWS_PER_SHARD)]


def run_inverse(tr, sp, keys, txs, shards, K, per, d, rank, world, log):
    """rank r draws shards r, r + world, ...; returns {shard name: (sha256, rows)} of its shards."""
    done = {}
    for j in range(rank, len(shards), world):
        idx = shards[j]
        f = d / f'shard_{j:04d}.npz'
        kk = [keys[i] for i in idx]
        if f.exists() and shard_ok(f, kk):
            done[f.name] = (sha256_file(f), len(idx))
            continue
        hs = []
        for a in range(0, len(idx), per):
            hs.append(inverse_draws(tr, sp, idx[a:a + per], kk[a:a + per], K).clamp(*H_CLIP).half().cpu().numpy())
        done[f.name] = (write_npz(f, True, scene_key=np.array(kk), tx=txs[idx], heights=np.concatenate(hs)), len(idx))
        log(f'{f.name} {len(idx)} rows')
    return done


def update_manifest(out, rel, shards, info):
    """<out>/MANIFEST.json: replace this <cond>/<split>'s shard list, keep the others; tmp + os.replace."""
    man = Path(out) / 'MANIFEST.json'
    m = json.loads(man.read_text()) if man.exists() else {}
    for k in ('index_sha256', 'K', 'encoding', 'seed_rule', 'freeze_index'):
        if k in m and m[k] != info[k]:
            raise SystemExit(f'{man}: {k} {m[k]} != {info[k]}')
    m.update({k: info[k] for k in ('index_sha256', 'K', 'encoding', 'seed_rule', 'freeze_index')})
    m.setdefault('shards', {})
    m['shards'] = {p: v for p, v in m['shards'].items() if not p.startswith(rel + '/')}
    m['shards'].update({f'{rel}/{n}': dict(sha256=s, rows=r) for n, (s, r) in sorted(shards.items())})
    m.setdefault('parts', {})[rel] = {k: v for k, v in info.items() if k not in ('index_sha256', 'K', 'encoding',
                                                                                   'seed_rule', 'freeze_index')}
    tmp = man.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(m, indent=1, sort_keys=True))
    os.replace(tmp, man)


def slow_group(tr):
    """A gloo group with a 6 h timeout. Ranks finish their shards / parts at different times (41
    ood_test shards on 8 ranks: one rank has one shard more, ~23 min; a resumed line recomputes only some shards), and
    the NCCL all_gather in tr.gather has the 10 min default timeout -> wait here first, then gather together."""
    return E.dist.new_group(backend='gloo', timeout=datetime.timedelta(hours=6)) if tr.ddp else None


def wait_all(tr, group):
    if tr.ddp:
        E.dist.barrier(group=group)


def cmd_inverse(a, make_trainer=None, make_split=None):
    run_dir = Path(a.run_dir)
    cfg = json.loads(Path(a.config or run_dir / 'config.json').read_text())
    ema, step, ema_sha = resolve_ema(run_dir, 'inverse', a.ema)
    if torch.load(ema, map_location='cpu', weights_only=False).get('config_sha256') != E.config_sha256(cfg):
        raise SystemExit(f'{ema}: written by another config than {E.config_sha256(cfg)}')
    K = cfg['selection']['inverse']['K']
    rel = f'v205/{a.split}' if a.cond == 'v205' else f'{a.cond}/{a.split}'
    d = Path(a.out) / rel
    tr = (make_trainer or trainer_factory(a.script, cfg))(cfg, Path(a.scratch))   # max_scenes None
    tr.load_ema(ema)
    sp = (make_split or E.GPUSplit)(a.cache, a.split, tr.device, cfg['condition_mode'],
                                    height_decode=cfg['data']['inverse']['height_decode'])
    keys = [str(k) for k in sp.scene_keys]
    n = len(sp.data) if a.max_items is None else min(a.max_items, len(sp.data))
    txs = test_tx(a.split, keys, a.cache)
    shards = plan_shards(keys, n)
    log = (lambda s: print(f'[test inverse {rel}] rank {tr.rank}: {s}', flush=True))
    if tr.is_main:
        d.mkdir(parents=True, exist_ok=True)
        print(f'[test inverse {rel}] step {step}, {n} items, {len(shards)} shards, K {K}', flush=True)
    if tr.ddp:
        E.dist.barrier()
    slow = slow_group(tr)
    t0 = time.time()
    per = max(1, cfg['selection']['rows_per_batch'] // K)
    mine = run_inverse(tr, sp, keys, txs, shards, K, per, d, tr.rank, tr.world, log)
    wait_all(tr, slow)
    allsh = {}
    for part in tr.gather([mine]):
        allsh.update(part)
    if tr.is_main:
        if len(allsh) != len(shards):
            raise SystemExit(f'{len(allsh)} of {len(shards)} shards written')
        meta = Path(a.cache) / f'{a.split}_meta.json'
        index = TEST_SETS.get(a.split, FREEZE_INDEX)
        info = dict(index_sha256=sha256_file(index), freeze_index=str(index), K=K,
                    encoding='heights float16 metres, clip [0, 255], np.savez_compressed', seed_rule=SEED_RULE,
                    run_dir=str(run_dir), ema_checkpoint=str(ema), ema_checkpoint_sha256=ema_sha, ema_step=step,
                    config_sha256=E.config_sha256(cfg), code_sha256=code_shas(), sampler=cfg['selection']['sampler'],
                    cache=str(a.cache), split=a.split, cond=a.cond, cache_meta_sha256=sha256_file(meta),
                    n_items=n, n_shards=len(shards), seconds=round(time.time() - t0, 1),
                    time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), host=os.uname().nodename)
        update_manifest(a.out, rel, allsh, info)
        print(f'[test inverse {rel}] done: {n} items, {len(shards)} shards, {time.time() - t0:.0f} s', flush=True)


# ----------------------------------------------------------------------------- forward
def cmd_forward(a, make_trainer=None, make_pack=None):
    run_dir = Path(a.run_dir)
    cfg = json.loads(Path(a.config or run_dir / 'config.json').read_text())
    ema, step, ema_sha = resolve_ema(run_dir, 'forward', a.ema)
    if torch.load(ema, map_location='cpu', weights_only=False).get('config_sha256') != E.config_sha256(cfg):
        raise SystemExit(f'{ema}: written by another config than {E.config_sha256(cfg)}')
    K = cfg['selection']['forward']['K']
    tr = (make_trainer or trainer_factory(a.script, cfg))(cfg, Path(a.scratch))   # max_scenes None
    tr.load_ema(ema)
    sp = (make_pack or E.SelectionPack)(a.pack, a.split, max_items=a.max_items)
    if not sp.complete:
        raise SystemExit(f'{a.pack} {a.split}: pack not complete')
    n = len(sp.keys)
    d = Path(a.out) / f'{a.name}_{a.split}'
    if tr.is_main:
        d.mkdir(parents=True, exist_ok=True)
        print(f'[test forward {a.split}] step {step}, {n} entries, K {K}', flush=True)
    if tr.ddp:
        E.dist.barrier()
    slow = slow_group(tr)
    t0 = time.time()
    lo, hi = tr.rank * n // tr.world, (tr.rank + 1) * n // tr.world      # one part per rank, pack order
    f = d / f'part_{tr.rank:05d}.npz'
    kk = sp.keys[lo:hi]
    if hi > lo and not (f.exists() and shard_ok(f, kk)):
        per = max(1, cfg['selection']['rows_per_batch'] // K)
        maps = [forward_draws(tr, sp, list(range(a_, min(a_ + per, hi))), K).clamp(*P_CLIP).half().cpu().numpy()
                for a_ in range(lo, hi, per)]
        write_npz(f, False, scene_key=np.array(kk), tx=sp.tx[lo:hi].astype(np.int64), maps=np.concatenate(maps))
    wait_all(tr, slow)
    parts = {}
    for p in tr.gather([{f.name: (sha256_file(f), hi - lo)} if hi > lo else {}]):
        parts.update(p)
    if tr.is_main:
        info = dict(seed_rule=SEED_RULE, K=K, n_entries=n, split=a.split, pack=str(a.pack),
                    packs_json_sha256=sha256_file(Path(a.pack) / (f'PACKS_{a.split}.json' if a.split in TEST_SETS
                                                                  else 'PACKS_v2.json')), run_dir=str(run_dir),
                    ema_checkpoint=str(ema), ema_checkpoint_sha256=ema_sha, ema_step=step,
                    config_sha256=E.config_sha256(cfg), code_sha256=code_shas(), sampler=cfg['selection']['sampler'],
                    encoding='maps float16 dBm, clip [-120, -70], np.savez', parts=parts,
                    seconds=round(time.time() - t0, 1), time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    host=os.uname().nodename)
        p = Path(a.out) / f'{a.name}_{a.split}_predict_info.json'
        tmp = p.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(info, indent=1, sort_keys=True))
        os.replace(tmp, p)
        print(f'[test forward {a.split}] done: {n} entries, {len(parts)} parts, {time.time() - t0:.0f} s', flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    for c in ('inverse', 'forward'):
        p = sub.add_parser(c)
        p.add_argument('--run-dir', required=True, help='the run dir holding config.json, best_selection_*.json, checkpoints/')
        p.add_argument('--config', default=None, help='default: <run-dir>/config.json')
        p.add_argument('--ema', default=None, help='override the selected EMA (tests only)')
        p.add_argument('--split', required=True)
        p.add_argument('--out', required=True)
        p.add_argument('--scratch', default='/tmp/t12/test_scratch', help='EditTrainer run dir (nothing is saved there)')
        p.add_argument('--max-items', type=int, default=None, help='tests only')
        p.add_argument('--script', default='t12_edit.py', choices=['t12_edit.py', 't12_edit_abl.py'])
        if c == 'inverse':
            p.add_argument('--cache', required=True)
            p.add_argument('--cond', required=True, choices=['g4', 'g1', 'g2', 'g8', 'v205'])
        else:
            p.add_argument('--pack', required=True)
            p.add_argument('--name', required=True)
    a = ap.parse_args(argv)
    {'inverse': cmd_inverse, 'forward': cmd_forward}[a.cmd](a)


if __name__ == '__main__':
    main()
