"""Formal r3 scoring entry for K-sample height submissions (FC evaluation specification section 1 + amendment 1; the locked
physics/fc_eval.py and physics/fc_eval_v2.py are imported, not modified). This version has the submission side only:

  check    validate one submission directory = one (run, condition, split): preds_r3/<run>/<cond>/<split>/*.npz
  encode_dm(h) -> uint16 decimetres whose integer-metre rounding equals fc_eval.to_int_m(h) pixel for pixel
  load_heights(npz, row) -> float64 metres [K,256,256] from either encoding

Submission shard (npz, <= 64 rows, rows sorted by scene_key):
  scene_key [n] str   '<city>/<tile_id>' (FREEZE_INDEX 'city', not 'city_key'; = the cache scene_keys)
  tx        [n] int   the tile's real test_tx_k (1..100), not the cache alias 0
  heights    [n,K,256,256] float16 metres        (spec section 1 as locked), or
  heights_dm [n,K,256,256] uint16 decimetres     (encode_dm; needs FC amendment 2 registered before formal use)
  K = 16 draws in sampling order; values already clipped to [0, 255] m on the 256^2 evaluation grid [y, x].
Expected items: id_test = FREEZE_INDEX split 'test' (1,520), ood_test = 'holdout' (2,606), variants = the
scene_keys / test_tx_k of data/v2_eval_variants_r3/<split>_meta.json (200 each). Each (scene_key, tx) exactly once.
MANIFEST.json (preds_r3/<run>/MANIFEST.json, found two levels above the directory unless --manifest): index_sha256 must
equal the FREEZE_INDEX sha256; shards {"<cond>/<split>/shard_0000.npz": {"sha256": ..., "rows": n}} must match disk.

usage: python3 physics/fc_eval_r3.py check --source preds_r3/<run>/g4/id_test --split id_test [--dry-run] [--out f.json]
       python3 physics/fc_eval_r3.py selftest        (encode_dm on random and tie-heavy heights)
--dry-run: partial coverage and a missing MANIFEST are warnings instead of errors (20-entry fake submissions).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fc_eval as F  # noqa: E402

INDEX = HERE.parents[1] / 'data' / 'v2_freeze' / 'FREEZE_INDEX.jsonl'
VARIANTS = HERE.parents[1] / 'data' / 'v2_eval_variants_r3'
SPLIT_OF = {'id_test': 'test', 'ood_test': 'holdout'}
K, MAX_ROWS, H_MAX = 16, 64, 255


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def encode_dm(h):
    """float heights (m, any shape) -> uint16 decimetres q with fc_eval.to_int_m(q / 10) == fc_eval.to_int_m(h)
    everywhere: q = rint(clip(h, 0, 255) * 10); where rounding q / 10 to metres disagrees with rounding h (fraction in
    [.45, .55): double rounding, np.round is half-to-even), q moves one step towards h. Error <= 0.05 m, <= 0.1 m there."""
    h = np.clip(np.asarray(h, np.float64), 0, H_MAX)
    m = F.to_int_m(h)
    q = np.rint(h * 10)
    bad = F.to_int_m(q / 10) != m
    q[bad] += np.sign(m[bad] * 10 - q[bad])
    assert (F.to_int_m(q / 10) == m).all(), 'encode_dm: integer metres changed'
    return q.astype(np.uint16)


def load_heights(z, row):
    """-> float64 metres [K,256,256] of one row of an opened shard, either encoding."""
    if 'heights_dm' in z:
        return z['heights_dm'][row].astype(np.float64) / 10
    return z['heights'][row].astype(np.float64)


def expected_items(split):
    """-> {scene_key: test_tx_k} for id_test / ood_test / a variant split name."""
    if split in SPLIT_OF:
        rows = (json.loads(line) for line in open(INDEX))
        return {f"{r['city']}/{r['tile_id']}": int(r['test_tx_k']) for r in rows
                if r['split'] == SPLIT_OF[split] and not r['drop']}
    m = json.loads((VARIANTS / f'{split}_meta.json').read_text())
    return dict(zip(m['scene_keys'], map(int, m['test_tx_k'])))


def check_shard(f, want, seen, err, warn):
    try:
        z = np.load(f, allow_pickle=False)
        names = set(z.files)
    except Exception as e:  # noqa: BLE001
        err.append(f'{f.name}: unreadable ({type(e).__name__}: {e})')
        return 0
    enc = [n for n in ('heights', 'heights_dm') if n in names]
    miss = {'scene_key', 'tx'} - names
    if miss or len(enc) != 1:
        err.append(f'{f.name}: arrays {sorted(names)}; need scene_key, tx and exactly one of heights / heights_dm')
        return 0
    if names - {'scene_key', 'tx', enc[0]}:
        warn.append(f'{f.name}: extra arrays {sorted(names - {"scene_key", "tx", enc[0]})} (ignored)')
    try:
        keys, tx = z['scene_key'], z['tx']
    except ValueError as e:
        err.append(f'{f.name}: scene_key / tx need a fixed-width array (np.array(list_of_str)), not object ({e})')
        return 0
    h = z[enc[0]]
    n = len(keys)
    if keys.dtype.kind != 'U' or tx.dtype.kind not in 'iu' or tx.shape != (n,) or keys.ndim != 1:
        err.append(f'{f.name}: scene_key {keys.dtype}{keys.shape} / tx {tx.dtype}{tx.shape}; need str [n] / int [n]')
        return 0
    dt = {'heights': np.float16, 'heights_dm': np.uint16}[enc[0]]
    if h.dtype != dt or h.shape != (n, K, F.g.N, F.g.N):
        err.append(f'{f.name}: {enc[0]} {h.dtype}{h.shape}; need {np.dtype(dt)} {(n, K, F.g.N, F.g.N)}')
        return 0
    if n > MAX_ROWS:
        warn.append(f'{f.name}: {n} rows > {MAX_ROWS}')
    if list(keys) != sorted(keys):
        warn.append(f'{f.name}: rows not sorted by scene_key')
    if enc[0] == 'heights':
        hv = h.astype(np.float32)
        if not np.isfinite(hv).all():
            err.append(f'{f.name}: non-finite heights')
        elif hv.min() < 0 or hv.max() > H_MAX:
            err.append(f'{f.name}: heights outside [0, {H_MAX}] m (min {hv.min():.3f}, max {hv.max():.3f}); clip first')
    elif h.max() > H_MAX * 10:
        err.append(f'{f.name}: heights_dm max {int(h.max())} > {H_MAX * 10}')
    for k, t in zip(map(str, keys), map(int, tx)):
        if k not in want:
            err.append(f'{f.name}: {k} not in this split')
        elif t != want[k]:
            err.append(f'{f.name}: {k} tx {t} != test_tx_k {want[k]}')
        if k in seen:
            err.append(f'{f.name}: {k} duplicated (also in {seen[k]})')
        seen[k] = f.name
    return n


def cmd_check(a):
    src = Path(a.source)
    want = expected_items(a.split)
    err, warn, seen, rows = [], [], {}, {}
    shards = sorted(p for p in src.glob('*.npz') if not p.name.endswith('.tmp.npz'))
    if not shards:
        err.append(f'no *.npz shards in {src}')
    for f in shards:
        rows[f.name] = check_shard(f, want, seen, err, warn)
    missing = sorted(set(want) - set(seen))
    if missing:
        (warn if a.dry_run else err).append(f'{len(missing)} of {len(want)} items missing, e.g. {missing[:3]}')
    idx_sha = sha256(INDEX)
    man = Path(a.manifest) if a.manifest else src.parent.parent / 'MANIFEST.json'
    if not man.exists():
        (warn if a.dry_run else err).append(f'no MANIFEST.json at {man}')
    else:
        m = json.loads(man.read_text())
        if m.get('index_sha256') != idx_sha:
            err.append(f'MANIFEST index_sha256 {m.get("index_sha256")} != FREEZE_INDEX {idx_sha}')
        if m.get('K', K) != K:
            err.append(f'MANIFEST K {m.get("K")} != {K}')
        rel = f'{src.parent.name}/{src.name}/'
        listed = {p[len(rel):]: v for p, v in m.get('shards', {}).items() if p.startswith(rel)}
        for name in sorted(set(listed) | set(rows)):
            if name not in rows:
                err.append(f'MANIFEST lists {rel}{name}, not on disk')
            elif name not in listed:
                err.append(f'{rel}{name} not in MANIFEST')
            elif listed[name].get('sha256') != sha256(src / name) or listed[name].get('rows') != rows[name]:
                err.append(f'{rel}{name}: sha256 / rows differ from MANIFEST')
    rep = dict(source=str(src), split=a.split, ok=not err, n_expected=len(want), n_seen=len(seen),
               n_missing=len(missing), shards=rows, errors=err[:50], n_errors=len(err), warnings=warn[:50],
               index_sha256=idx_sha, manifest=str(man) if man.exists() else None,
               code_sha256={f: sha256(HERE / f) for f in ('fc_eval_r3.py', 'fc_eval.py')})
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ('ok', 'n_expected', 'n_seen', 'n_missing', 'n_errors')}))
    for line in err[:20]:
        print('ERROR', line)
    for line in warn[:20]:
        print('WARN', line)
    sys.exit(0 if rep['ok'] else 1)


def cmd_selftest(a):
    rng = np.random.default_rng(20261013)
    ties = (rng.integers(0, 255, 200_000) + rng.uniform(0.44, 0.56, 200_000))
    wide = rng.uniform(-5, 270, 200_000)
    h = np.concatenate([ties, wide, np.arange(0, 255.01, 0.05), [0, 255, 2.5, 3.5, 254.5, 255.5]])
    q = encode_dm(h)
    d = q / 10
    c = np.clip(h, 0, H_MAX)
    err = np.abs(d - c)
    out = dict(n=len(h), int_m_identical=bool((F.to_int_m(d) == F.to_int_m(h)).all()), max_err_m=float(err.max()),
               frac_err_gt_005=float((err > 0.05 + 1e-9).mean()), max_err_wide_m=float(np.abs(d - c)[200_000:400_000].max()))
    print(json.dumps(out))
    sys.exit(0 if out['int_m_identical'] and out['max_err_m'] <= 0.1 + 1e-9 else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    c = sp.add_parser('check')
    c.add_argument('--source', required=True)
    c.add_argument('--split', required=True)
    c.add_argument('--manifest')
    c.add_argument('--dry-run', action='store_true')
    c.add_argument('--out')
    sp.add_parser('selftest')
    a = ap.parse_args()
    {'check': cmd_check, 'selftest': cmd_selftest}[a.cmd](a)


if __name__ == '__main__':
    main()
