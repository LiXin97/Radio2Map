"""Extra r3 scoring on top of the locked physics/fc_score_r3.py (4cb6000d; imported and called, never modified):
light-subset and variant splits, K != 16 submissions, K = 8 views of K = 16 submissions, and building-occupancy
IoU / F1. Spec: the inverse-baseline specification; lock gate
reports in reports/r3_inverse/extra_gates/. Since extra_v3 also: the v2+ test split v2plus_test (check layouts a / b, its
FC item lists via `lists`) and valid-only summary cells (<cell>_valid). fc partitions the
workers on the S5x chunks of the FULL split (missing items do not move chunks between workers; unchanged when nothing is
missing), check refuses a *.tmp.npz in the split dir (Submission would read it), summarize counts an FC item with a NaN /
inf draw as left out (null_items, _n, _left_out; before only None) and refuses groups with items short of K draws
(--allow-partial: listed in 'partial'), and K = 64 submissions are accepted for check / crps (CRPS at k = 1, 2, 4, 5, 8,
16, 32, 64, PIT at 64; FC of K > 16 is refused: the K curve is CRPS only).

Splits (`--split`):
  id_test / ood_test        full test splits (FREEZE_INDEX test 1,520 / holdout 2,606); check = fc_eval_r3 check (formal)
  id_light200 / ood_light200  artifacts/light_subset_v2.json (sha a2d1f833..., ID 200 + OOD 200, tx = test_tx_k)
  id_light__g<a>-<b>__<lvl>    variants (data/v2_eval_variants_r3/<split>_meta.json, 200 ID light scenes each)
  v2plus_test               v2+ test-only cities: every row of data/v2plus_test/V2PLUS_TEST_INDEX.jsonl (sha256
                            c65323ca..., 2,592 = 36 cities x 72 tiles, split holdout, set v2plus_test, drop []), tx =
                            test_tx_k, K = 16, cond g4 (routes r3: 16 drives, given drives 0-3). --v2plus-index (default
                            env R2M_V2PLUS_INDEX, else that file) may point at a copy; its sha256 must be c65323ca.
                            Truth / regions / S5x reference come from the rows' own files through fc_score_r3.Truth /
                            Reference unchanged (row files relative to the data root R2M_DATA_ROOT as FREEZE rows).
Submission: preds_r3/<run>/<cond>/<split>/*.npz + preds_r3/<run>/MANIFEST.json exactly as fc_eval_r3 (scene_key, tx,
  heights f16 m | heights_dm), except K = MANIFEST 'K' (8 or 16; absent = 16 as fc_eval_r3). v2plus_test: the split
  directory must be <run>/g4/v2plus_test, K 16, and the MANIFEST binds the v2+ index in one of two layouts:
  (a) MANIFEST index_sha256 = c65323ca... (T12 form, e.g. preds_r3/t12_<tag>__v2plus/MANIFEST.json), or
  (b) MANIFEST index_sha256 = the r3 FREEZE_INDEX sha 8106cd89... (training/inv_r3_test.py manifest hard-codes it) plus
      <run>/V2PLUS_PROVENANCE.json with v2plus_index_sha256 = c65323ca... (and MANIFEST 'provenance', if present,
      saying the same). Anything else is refused.

check      fc_eval_r3 check rules with K from the MANIFEST: fc_eval_r3.check_shard is called unchanged (its module
           global K is set to the submission's K for the call and restored); coverage = exactly the split's items;
           MANIFEST index_sha256 / K / per-shard sha256 + rows. Splits fc_eval_r3 knows (id_test, ood_test, 
           variants) at K = 16 go to fc_eval_r3 check itself. --allow-missing: missing items are warnings, listed in
           the report / metas (never silent).
fc         = fc_score_r3 fc (same CLI, same output names fc_<split>_<tag>_w<iii>.jsonl + .meta.json, same per-worker
           partition by S5x chunk, rows by fc_score_r3.fc_rows unchanged) on any split above, K draws per item.
           --ref gt|empty|swap: reference rows (swap partner = fc_score_r3's rule on the sorted FULL parent split).
           --tx-k K [K ...]: re-simulate at TX K of the tile's 100-TX S5x set instead of test_tx_k, against the S5x
           map of (tile, K) (fc_score_r3.Reference unchanged, fed the row with test_tx_k = K); rows carry tx = K;
           tag <tag>__tx<K>, so files never collide with the default ones. Capability only (no registered use).
crps       = fc_score_r3 crps with ks = (1, 4, 5, K) and PIT / interval at K (rng seed 20260920 consumed in sorted
           scene_key order of the scored items). --view <light split> --first-k k: score a checked full-split
           submission on the light items with draws 0..k-1 .
           --ref gt|empty|swap: reference CRPS rows (K = 1).
occ        building occupancy per draw: pred = h > 0.5 m, true = clip(truth, 0, 255) > 0.5 m (T12 G0 rule);
           IoU = |P & T| / |P | T|, F1 (Dice) = 2|P & T| / (|P| + |T|), both 1 when the union is empty.
           Row per item with the K per-draw values -> occ_<split>_<tag>.jsonl + .meta.json. --ref as fc.
--ref (fc / crps / occ / crpsblk; K = 1, tag = the ref name; occupancy = clip(truth, 0, 255) > 0.5 m):
  gt | empty | swap  as fc_score_r3
  flat         footprint at the city's median building height: pixel-level np.median of clip(truth) over the building
               pixels of every tile of that city in the FULL parent split (medians, tile and pixel counts in the
               meta 'source'); non-building pixels 0
  shuffled     buildings = 4-connected components of the true occupancy (scipy.ndimage.label, raster order); each
               building gets the np.median height of building perm[i] of the same tile, perm =
               default_rng([20261015, crc32(scene_key)]).permutation(n); flat roofs; < 2 buildings: own medians.
               Per-item n_buildings / n_unchanged / n_fixed_points in the meta 'source'
  bldgmedian   (optional control) every building at its own median height, flat roofs (flat roof vs shuffle)
crpsblk    per-block CRPS of crps (same arguments incl. --view / --first-k / --ref) -> crpsblk_<label>_<tag>.npz:
           scene_key [n], tx [n], block_crps_m [n,16,16] f64 (metrics_torch empirical_crps of the 16 x 16 block means
           at K, row-major [by, bx]; item mean = scene_metrics crps_block_mean_m, checked <= 1e-9 per item),
           crps_block_mean_m [n] f64, bldg_frac / has_bldg (true building pixels > 0.5 m), dist_given_m [n,16,16] f32
           (block centre (16 b + 7.5) px to the nearest pixel centre of the given mask, 1 px = 1 m, inf if empty;
           given = fc_score_r3.Truth.regions 'given' = drives 0-3 OR, variants: the variant's condition mask),
           heldout_frac (Truth.regions 'heldout' = heldout_street_g4) + .meta.json. The crps command is unchanged.
summarize  --out DIR... --json-out f [--view id_light200@k8 ...]: FC by fc_score_r3.summarize_fc (unchanged), CRPS by
           evaluation.aggregate at the rows' K, occ = per item mean over draws, mean over items, fc_eval.boot CI.
           Group label: light splits '<split>@k<K>'; views '<light split>@k<k>' built by filtering full-split FC / occ
           rows (scene in the light set, k < k); other splits as fc_score_r3. Flat keys '<label>/<run>__<cond>/<col>'
           as fc_score_r3 plus n_expected / n_scored / n_missing / null_items per column (table rule: <= 1 % left
           out -> double dagger, > 1 % -> '--'). variants other than g0-3__none and --tx-k groups (tag
           ..__tx<K>; the FC item lists are built on test_tx_k): FC flat keys for 'full' only.
           v2plus_test FC columns use the v2+ item lists (`lists`; --v2plus-lists, default env R2M_V2PLUS_LISTS, else
           reports/v2_freeze_check/v2plus_test/fc_item_lists_v2plus_test.json; index_sha256 must be c65323ca and
           code_sha256 the locked fc_main_ok_r3.py 95496a03), united with the r3 lists (scene keys are disjoint).
           Valid-only cells: for every flat cell (FC union columns, CRPS fields at K, occ IoU / F1) in which some scored
           item has no finite value (None or NaN / inf; FC: any draw None or non-finite; occ: any draw non-finite),
           three more keys: <cell>_valid (mean over the valid items), <cell>_ci95_valid (fc_eval.boot over them =
           training/make_tables.boot: items resampled with replacement, default_rng(20260918), 2,000 resamples,
           .025 / .975 quantiles) and <cell>_n_valid; res['valid'][<cell>] lists n_items / n_valid / invalid items.
           Cells without such items get none of them. Existing keys and the _n / _left_out rule are unchanged.
lists      v2+ FC item lists: physics/fc_main_ok_r3.py (locked 95496a03, imported, `work` called unchanged on the
           index rows grouped by its own s5x_chunks map, as its main) on --v2plus-index -> the fc_item_lists_r3.json
           schema (rule, index, index_sha256, code_sha256 = fc_main_ok_r3's, totals, fc_main_ok / fc_buf10_ok /
           fc_given_ok, tiles) + built_by. fc_main_ok = heldout_ok and nf(heldout_street_g4) >= 50, nf(R) = pixels of
           R with S5x P(tile, test_tx_k) > -120 dBm; full-map FC = every tile. Resumable (--checkpoint jsonl, one line
           per chunk; --budget-s stops cleanly, exit 3 = rerun to continue). --index-rows r3 runs the same on the
           FREEZE_INDEX test / holdout rows (regression against fc_item_lists_r3.json; --max-chunks for a sample).
pack     copy one split's decoded shards of a zero-shot run's 'sub/inverse_<setting>' dir
           (fc_<group>_<i>.npz, both groups in one dir, no MANIFEST) into <preds-root>/<run>/<cond>/<split>/ and
           add them to <preds-root>/<run>/MANIFEST.json (K, index_sha256, shard sha256 / rows, source files' sha256).

usage (physics env as fc_score_r3: PYTHONPATH=physics/env/... MI_VARIANT=llvm_ad_mono_polarized DRJIT_LIBLLVM_PATH=..
       R2M_DATA_VERSION=v2 python3.12 -s):
  score_r3_extra.py check --source preds_r3/<run>/<cond>/id_light200 --split id_light200 [--allow-missing]
  score_r3_extra.py fc    --source preds_r3/<run>/<cond>/id_light200 --split id_light200 --out DIR [--worker i --nworkers n]
  score_r3_extra.py crps  --source preds_r3/<run>/<cond>/id_light200 --split id_light200 --out DIR
  score_r3_extra.py crps  --source preds_r3/<run>/g4/id_test --split id_test --view id_light200 --first-k 8 --out DIR
  score_r3_extra.py occ   --source preds_r3/<run>/<cond>/<split> --split <split> --out DIR | --ref gt|empty|swap|..
  score_r3_extra.py crpsblk --source preds_r3/<run>/<cond>/<split> --split <split> --out DIR [--view .. --first-k 8]
  score_r3_extra.py fc    --ref gt --split id_light200 --out DIR --tx-k 7 50
  score_r3_extra.py summarize --out DIR [DIR ...] --json-out f.json [--view id_light200@k8 ood_light200@k8]
  score_r3_extra.py pack  --from RUN_DIR/sub/inverse_zeroshot --split id_light200 --run RUN \
                          --cond zeroshot --preds-root preds_r3 --k 8
  score_r3_extra.py check --source preds_r3/<set>__v2plus/g4/v2plus_test --split v2plus_test
  score_r3_extra.py crps  --source preds_r3/<set>__v2plus/g4/v2plus_test --split v2plus_test --out DIR
  score_r3_extra.py lists --out fc_item_lists_v2plus_test.json --checkpoint ck.jsonl [--workers 8 --budget-s 240]
"""
import argparse
import hashlib
import re
import json
import os
import shutil
import subprocess
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

if os.environ.setdefault('R2M_DATA_VERSION', 'v2') != 'v2':     # before anything imports training/common
    sys.exit('score_r3_extra scores v2 / r3 data: R2M_DATA_VERSION must be v2')
HERE = Path(__file__).resolve().parent
PHYS = HERE if (HERE / 'fc_score_r3.py').exists() else Path(
    os.environ.get('R2M_PHYSICS', str(HERE)))
sys.path.insert(0, str(PHYS))
import fc_score_r3 as S  # noqa: E402

F, F2, F3 = S.F, S.F2, S.F3
LOCKED = {'fc_score_r3.py': '4cb6000dcc86d61393ddef16544bcc758a63c7fa1074f627f2c4d134fd29a0dc',
          'fc_eval_r3.py': 'f3ecd766db40aa185c0d05d0a95ebfaca7bfc8ebe444ae6bd85a46d03208cfd4'}
LIGHT = PHYS.parent / 'artifacts' / 'light_subset_v2.json'
LIGHT_SHA = 'a2d1f833f4728a2658bc026827b1d3e4721983ab1782b1d6e59c2f98fdf7db8b'
LIGHT_SPLITS = {'id_light200': 'id_test', 'ood_light200': 'ood_test'}
CONTROL_205 = 'id_light__g0-3__none'      # the control: drives 0-3, no perturbation (held-out FC defined)
ALLOWED_K = (8, 16, 64)
CURVE_KS = (2, 8, 16, 32)                 # K > 16 (K = 64): the K curve's extra CRPS points
OCC_THR_M = 0.5                           # T12 G0 occupancy rule (t12_g0.py / t12_g0_v2.py: h > 0.5 m)
REFS = ('gt', 'empty', 'swap', 'flat', 'shuffled', 'bldgmedian')
SHUFFLE_SEED = 20261015
BLK = 16
V2PLUS = 'v2plus_test'                    # v2+ test-only cities (spec appendix 6)
V2PLUS_SHA = 'c65323cae940e9cf804f96ceb5f6e147f458d5ad9aeacafda63eca6f21e376b3'
V2PLUS_N, V2PLUS_K, V2PLUS_COND = 2592, 16, 'g4'
V2PLUS_INDEX = Path(os.environ.get('R2M_V2PLUS_INDEX') or PHYS.parents[1] / 'data' / 'v2plus_test' / 'V2PLUS_TEST_INDEX.jsonl')
V2PLUS_LISTS = Path(os.environ.get('R2M_V2PLUS_LISTS') or PHYS.parent / 'reports' / 'v2_freeze_check' / 'v2plus_test' /
                    'fc_item_lists_v2plus_test.json')
V2PLUS_PROV = 'V2PLUS_PROVENANCE.json'
FREEZE_SHA = '8106cd89ec569b85ba7398ab7952fa4831d25114cd3473911bbafa3ace5af546'   # r3 FREEZE_INDEX (inv_r3_test manifest)
FC_MAIN_OK_SHA = '95496a03dd96b37b89a4d0ac089b0a465afe7bef1ce2ff937972a1e824120c2b'  # physics/fc_main_ok_r3.py (r3 lists)

for _f, _sha in LOCKED.items():           # refuse to run on anything but the locked scorer / validator
    if F3.sha256(PHYS / _f) != _sha:
        sys.exit(f'{PHYS / _f} is not the locked {_sha[:8]}')


def code_sha():
    return dict(S.code_sha(), **{'score_r3_extra.py': F3.sha256(Path(__file__).resolve())})


def write_meta(out, name, **kw):
    """fc_score_r3.write_meta (code / index / lists sha, UTC time) + this file's sha and the light subset sha.
    v2plus_test: + v2plus_index / v2plus_index_sha256 (the locked write_meta's index_sha256 stays the r3 FREEZE sha)."""
    if kw.get('split') == V2PLUS:
        kw.update(v2plus_index=str(V2PLUS_INDEX), v2plus_index_sha256=V2PLUS_SHA,
                  index_note='index_sha256 / lists_sha256 are stamped by the locked fc_score_r3.write_meta (r3 FREEZE '
                             'index and r3 lists); the items of this file are the v2+ index v2plus_index_sha256')
    S.write_meta(Path(out), name, extra_code_sha256=code_sha(), light_subset_sha256=F3.sha256(LIGHT), **kw)


# ---------------------------------------------------------------- splits
def light():
    if F3.sha256(LIGHT) != LIGHT_SHA:
        sys.exit(f'{LIGHT} sha256 != {LIGHT_SHA[:8]}')
    return json.loads(LIGHT.read_text())


_V2P = {}


def v2plus_rows():
    """scene_key ('<city>/<tile_id>') -> V2PLUS_TEST_INDEX row, sorted: all 2,592 rows (split holdout, set v2plus_test,
    drop []); the bytes parsed are the bytes whose sha256 was checked."""
    if 'rows' not in _V2P:
        b = V2PLUS_INDEX.read_bytes()
        sha = hashlib.sha256(b).hexdigest()
        if sha != V2PLUS_SHA:
            sys.exit(f'{V2PLUS_INDEX} sha256 {sha[:8]} != the v2plus_test index {V2PLUS_SHA[:8]}')
        rows = {}
        for line in b.decode().splitlines():
            r = json.loads(line)
            k = f"{r['city']}/{r['tile_id']}"
            assert r['split'] == 'holdout' and r['set'] == V2PLUS and not r['drop'] and k not in rows, k
            rows[k] = r
        assert len(rows) == V2PLUS_N, len(rows)
        _V2P['rows'] = dict(sorted(rows.items()))
    return _V2P['rows']


def parent_split(split):
    if split in F3.SPLIT_OF or split == V2PLUS:
        return split
    if split in LIGHT_SPLITS:
        return LIGHT_SPLITS[split]
    if split.startswith('id_light__'):                    # variants: built from id_test (meta source_split)
        return json.loads((F3.VARIANTS / f'{split}_meta.json').read_text())['source_split']
    sys.exit(f'unknown split {split}')


def expected(split):
    """-> {scene_key: test_tx_k} of a split (id_test / ood_test / light / variant / v2plus_test)."""
    if split in LIGHT_SPLITS:
        L, p = light(), LIGHT_SPLITS[split]
        assert sorted(L['splits'][p]) == sorted(L['tx'][p]), split
        return {k: int(L['tx'][p][k]) for k in L['splits'][p]}
    if split == V2PLUS:
        return {k: int(r['test_tx_k']) for k, r in v2plus_rows().items()}
    return F3.expected_items(split)


def full_rows(parent):
    """scene_key -> index row of a full parent split: fc_score_r3.index_rows (id_test / ood_test) or the v2+ rows."""
    return v2plus_rows() if parent == V2PLUS else S.index_rows(parent)


def index_rows(split):
    """scene_key -> FREEZE_INDEX row, sorted (fc_score_r3.index_rows for id_test / ood_test, a filter of it otherwise;
    v2plus_test: the V2PLUS_TEST_INDEX rows)."""
    full = full_rows(parent_split(split))
    if split in F3.SPLIT_OF or split == V2PLUS:
        return full
    want = expected(split)
    for k, t in want.items():
        assert k in full and int(full[k]['test_tx_k']) == t, f'{split}: {k} tx {t} not a {parent_split(split)} item'
    return {k: full[k] for k in sorted(want)}


def label(split, k=None):
    """Summary group label: light splits carry their K ('id_light200@k8'); others as fc_score_r3."""
    return f'{split}@k{k}' if split in LIGHT_SPLITS else split


# ---------------------------------------------------------------- check
def manifest_path(src, manifest=None):
    return Path(manifest) if manifest else Path(src).parent.parent / 'MANIFEST.json'


def sub_k(src, manifest=None):
    m = manifest_path(src, manifest)
    return int(json.loads(m.read_text()).get('K', F3.K)) if m.exists() else None


def v2plus_binding(m, root):
    """-> (layout 'a' | 'b' | None, error or None): how a MANIFEST binds the v2+ index (module docstring)."""
    s = m.get('index_sha256')
    if s == V2PLUS_SHA:
        return 'a', None
    if s != FREEZE_SHA:
        return None, (f'MANIFEST index_sha256 {s}: {V2PLUS} needs the v2+ index sha {V2PLUS_SHA} (layout a) or the r3 '
                      f'FREEZE_INDEX sha {FREEZE_SHA} plus {V2PLUS_PROV} with v2plus_index_sha256 {V2PLUS_SHA} (layout b)')
    p = root / V2PLUS_PROV
    if not p.exists():
        return 'b', f'MANIFEST index_sha256 is the r3 FREEZE_INDEX sha {FREEZE_SHA[:8]}: layout b needs {p} (not found)'
    try:
        prov = json.loads(p.read_text())
    except ValueError as e:
        return 'b', f'{p}: unreadable ({e})'
    if not isinstance(prov, dict) or prov.get('v2plus_index_sha256') != V2PLUS_SHA:
        got = prov.get('v2plus_index_sha256') if isinstance(prov, dict) else None
        return 'b', f'{p}: v2plus_index_sha256 {got} != the v2+ index {V2PLUS_SHA}'
    if prov.get('set', V2PLUS) != V2PLUS:
        return 'b', f'{p}: set {prov.get("set")!r} != {V2PLUS}'
    mp = m.get('provenance')
    if mp is not None and (not isinstance(mp, dict) or mp.get('v2plus_index_sha256') != V2PLUS_SHA):
        return 'b', f'MANIFEST provenance does not carry v2plus_index_sha256 {V2PLUS_SHA[:8]} ({V2PLUS_PROV} does)'
    return 'b', None


def check(src, split, manifest=None, allow_missing=False, k_expect=None):
    """fc_eval_r3 cmd_check rules, K from the MANIFEST, items = expected(split). -> report dict.
    v2plus_test: directory <run>/g4/v2plus_test, K 16, MANIFEST layout a or b (v2plus_binding) instead of the FREEZE
    index sha; coverage, shard and MANIFEST shard rules as for every split."""
    src = Path(src)
    want = expected(split)
    err, warn, seen, rows = [], [], {}, {}
    man = manifest_path(src, manifest)
    m = json.loads(man.read_text()) if man.exists() else None
    K = int(m.get('K', F3.K)) if m else (k_expect or F3.K)
    v2p, layout = split == V2PLUS, None
    if v2p and src.name != V2PLUS:
        err.append(f'{V2PLUS} submissions must sit in a directory named {V2PLUS} (<run>/{V2PLUS_COND}/{V2PLUS}), '
                   f'not {src.name!r}')
    if v2p and src.parent.name != V2PLUS_COND:
        err.append(f'{V2PLUS}: condition directory {src.parent.name!r} != {V2PLUS_COND} (given drives 0-3)')
    if v2p and K != V2PLUS_K:
        err.append(f'{V2PLUS}: MANIFEST K {K} != {V2PLUS_K}')
    if m is None:
        err.append(f'no MANIFEST.json at {man}')
    if K not in ALLOWED_K:
        err.append(f'MANIFEST K {K} not in {ALLOWED_K}')
    if k_expect is not None and K != k_expect:
        err.append(f'MANIFEST K {K} != expected {k_expect}')
    shards = sorted(p for p in src.glob('*.npz') if not p.name.endswith('.tmp.npz'))
    if not shards:
        err.append(f'no *.npz shards in {src}')
    tmps = sorted(p.name for p in src.glob('*.tmp.npz'))
    if tmps:                                  # Submission (fc_eval.submission_index) would read them (appendix 12)
        err.append(f'{len(tmps)} *.tmp.npz in {src} (a writer at work or a leftover), e.g. {tmps[0]}')
    k_locked = F3.K
    try:                                      # fc_eval_r3.check_shard unchanged; its global K = this submission's K
        F3.K = K
        for f in shards:
            rows[f.name] = F3.check_shard(f, want, seen, err, warn)
    finally:
        F3.K = k_locked
    missing = sorted(set(want) - set(seen))
    if missing:
        (warn if allow_missing else err).append(f'{len(missing)} of {len(want)} items missing, e.g. {missing[:3]}')
    idx_sha = V2PLUS_SHA if v2p else F3.sha256(F3.INDEX)
    if m is not None:
        if v2p:
            layout, e = v2plus_binding(m, man.parent)
            if e:
                err.append(e)
        elif m.get('index_sha256') != idx_sha:
            err.append(f'MANIFEST index_sha256 {m.get("index_sha256")} != FREEZE_INDEX {idx_sha}')
        rel = f'{src.parent.name}/{src.name}/'
        listed = {p[len(rel):]: v for p, v in m.get('shards', {}).items() if p.startswith(rel)}
        for name in sorted(set(listed) | set(rows)):
            if name not in rows:
                err.append(f'MANIFEST lists {rel}{name}, not on disk')
            elif name not in listed:
                err.append(f'{rel}{name} not in MANIFEST')
            elif listed[name].get('sha256') != F3.sha256(src / name) or listed[name].get('rows') != rows[name]:
                err.append(f'{rel}{name}: sha256 / rows differ from MANIFEST')
    rep = dict(source=str(src), split=split, K=K, ok=not err, n_expected=len(want), n_seen=len(seen),
               n_missing=len(missing), missing=missing, allow_missing=allow_missing, shards=rows, errors=err[:50],
               n_errors=len(err), warnings=warn[:50], index_sha256=idx_sha, manifest=str(man) if m else None,
               code_sha256=code_sha())
    if v2p:
        rep.update(v2plus_layout=layout, v2plus_index=str(V2PLUS_INDEX), manifest_index_sha256=(m or {}).get(
            'index_sha256'), provenance=str(man.parent / V2PLUS_PROV) if layout == 'b' else None)
    return rep


def known_to_fc_eval_r3(split):
    return split in F3.SPLIT_OF or (F3.VARIANTS / f'{split}_meta.json').exists()


def checked(a):
    """-> (K, missing keys) of a submission that passes; exits otherwise. Splits fc_eval_r3 knows (id_test, ood_test,
     variants) at K = 16 without --allow-missing: fc_eval_r3 check itself (fc_score_r3.checked); this module's
    check only for the light splits, K = 8 and --allow-missing."""
    if a.no_check:
        return sub_k(a.source) or F3.K, []
    if known_to_fc_eval_r3(a.split) and sub_k(a.source) in (None, F3.K) and not a.allow_missing:
        S.checked(a.source, a.split, False)           # the registered validator (id_test / ood_test / variants)
        return F3.K, []
    rep = check(a.source, a.split, allow_missing=a.allow_missing)
    if not rep['ok']:
        sys.exit(f'score_r3_extra check failed for {a.source}:\n' + '\n'.join(rep['errors'][:20]))
    return rep['K'], rep['missing']


def cmd_check(a):
    rep = check(a.source, a.split, a.manifest, a.allow_missing, a.k)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ('ok', 'K', 'n_expected', 'n_seen', 'n_missing', 'n_errors', 'v2plus_layout')
                      if k in rep}))
    for line in rep['errors'][:20]:
        print('ERROR', line)
    for line in rep['warnings'][:20]:
        print('WARN', line)
    sys.exit(0 if rep['ok'] else 1)


# ---------------------------------------------------------------- sources
def sources_for(a, rows, truth):
    """-> (tag, K, key -> heights [K,256,256] m, missing keys, source description)."""
    if a.ref in ('flat', 'shuffled', 'bldgmedian'):
        return a.ref, 1, *footprint_source(a, rows, truth)
    if a.ref:
        prow = full_rows(parent_split(a.split))
        full = list(prow)                                         # partner rule of fc_score_r3 cmd_fc, full split
        partner = {k: full[(i + len(full) // 2) % len(full)] for i, k in enumerate(full)}
        f = {'gt': lambda k: [truth.heights(rows[k])], 'empty': lambda k: [np.zeros((F.g.N, F.g.N))],
             'swap': lambda k: [truth.heights(prow[partner[k]])]}[a.ref]
        return a.ref, 1, f, [], a.ref
    K, missing = checked(a)
    sub = S.Submission(a.source)
    if a.no_check or a.allow_missing:                             # strict check passed -> nothing is missing
        missing = sorted(set(rows) - set(sub.idx))
    return S.tag_of(a.source), K, lambda k: sub.get(k), missing, a.source


def hist_median(cnt):
    """np.median of integer values given as counts (cnt[v] copies of v)."""
    n = int(cnt.sum())
    if n == 0:
        return 0.0
    cs = np.cumsum(cnt)
    at = lambda i: int(np.searchsorted(cs, i, side='right'))     # noqa: E731  value of the i-th sorted element
    return float(at(n // 2)) if n % 2 else (at(n // 2 - 1) + at(n // 2)) / 2


def city_medians(parent):
    """city -> pixel-level np.median of clip(truth, 0, 255) over its building pixels (> 0.5 m) in every tile of the
    FULL parent split (+ tile / pixel counts). Integer truth (uint8 m): exact histogram median."""
    t, hist, flo, n = S.Truth(), {}, defaultdict(list), Counter()
    for r in full_rows(parent).values():
        h = np.clip(t.heights(r), 0, F3.H_MAX)
        v, c = h[h > OCC_THR_M], r['city']
        n[c] += 1
        if np.issubdtype(v.dtype, np.integer):
            hist[c] = hist.get(c, 0) + np.bincount(v.astype(np.int64), minlength=F3.H_MAX + 1)
        else:
            flo[c].append(v.astype(np.float64))
    out = {}
    for c in sorted(n):
        assert not (c in hist and c in flo), f'{c}: mixed height dtypes'
        if c in flo:
            v = np.concatenate(flo[c])
            out[c] = dict(median_m=float(np.median(v)) if len(v) else 0.0, n_tiles=n[c], n_bldg_px=int(len(v)))
        else:
            out[c] = dict(median_m=hist_median(hist[c]), n_tiles=n[c], n_bldg_px=int(hist[c].sum()))
    return out


def buildings(h):
    """-> (labels int [256,256], n): 4-connected components of clip(h, 0, 255) > 0.5 m (scipy.ndimage.label with
    its default cross structure; components numbered in raster order of their first pixel)."""
    from scipy import ndimage
    lab, n = ndimage.label(np.clip(np.asarray(h, np.float64), 0, F3.H_MAX) > OCC_THR_M)
    return lab, int(n)


def building_medians(h, lab, n):
    """-> float64 [n]: np.median of clip(h, 0, 255) over each building's pixels."""
    hc = np.clip(np.asarray(h, np.float64), 0, F3.H_MAX).ravel()
    lr = lab.ravel()
    order = np.argsort(lr, kind='stable')
    b = np.cumsum(np.bincount(lr, minlength=n + 1))
    v = hc[order]
    return np.array([np.median(v[b[i - 1]:b[i]]) for i in range(1, n + 1)], np.float64)


def footprint_ref(kind, key, h):
    """kind shuffled | bldgmedian, true heights h -> (heights [256,256] m, stats)."""
    lab, n = buildings(h)
    med = building_medians(h, lab, n)
    perm = np.arange(n)
    if kind == 'shuffled' and n >= 2:
        perm = np.random.default_rng([SHUFFLE_SEED, zlib.crc32(key.encode())]).permutation(n)
    new = med[perm]
    out = np.zeros(lab.shape, np.float64)
    out[lab > 0] = new[lab[lab > 0] - 1]
    return out, dict(n_buildings=n, n_unchanged=int((new == med).sum()), n_fixed_points=int((perm == np.arange(n)).sum()))


def footprint_source(a, rows, truth):
    """--ref flat | shuffled | bldgmedian -> (key -> [heights], [], source description incl. the rule's numbers)."""
    if a.ref == 'flat':
        med = city_medians(parent_split(a.split))
        desc = dict(ref='flat', parent_split=parent_split(a.split), city_medians=med,
                    rule='building pixels (clip(truth, 0, 255) > 0.5 m) at the city median, others 0')

        def f(k):
            h = np.clip(truth.heights(rows[k]).astype(np.float64), 0, F3.H_MAX)
            return [np.where(h > OCC_THR_M, med[rows[k]['city']]['median_m'], 0.0)]
        return f, [], desc
    stats = {k: footprint_ref(a.ref, k, truth.heights(r))[1] for k, r in rows.items()}
    desc = dict(ref=a.ref, rule='4-connected buildings of clip(truth) > 0.5 m (scipy.ndimage.label), flat roofs at '
                + ('the median of building perm[i], perm = default_rng([20261015, crc32(scene_key)]).permutation(n), '
                   'tiles with < 2 buildings at their own medians' if a.ref == 'shuffled' else 'their own median'),
                n_items=len(stats), n_buildings=sum(x['n_buildings'] for x in stats.values()),
                n_unchanged=sum(x['n_unchanged'] for x in stats.values()), items=stats)
    return lambda k: [footprint_ref(a.ref, k, truth.heights(rows[k]))[0]], [], desc


def scored_items(a, rows, missing):
    keys = [k for k in rows if k not in set(missing)]
    if getattr(a, 'keys', None):                                   # tests only
        keys = [k for k in keys if k in set(a.keys)]
    return keys[:a.max_items] if a.max_items else keys


# ---------------------------------------------------------------- fc
def cmd_fc(a):
    rows = index_rows(a.split)
    ref, truth = S.Reference(), S.Truth()
    tag, K, get, missing, desc = sources_for(a, rows, truth)
    if K > F3.K:
        sys.exit(f'FC of a K = {K} submission is not registered (appendix 12: K > 16 is CRPS only)')
    keys = scored_items(a, rows, missing)
    by_chunk = defaultdict(list)                     # = fc_score_r3 cmd_fc: contiguous chunk groups per worker
    for k in keys:
        by_chunk[ref.chunk(rows[k])].append(k)
    chunks = sorted({ref.chunk(r) for r in rows.values()})     # the FULL split's chunks (appendix 12); = fc_score_r3
    mine = [k for j, c in enumerate(chunks) if j % a.nworkers == a.worker for k in by_chunk.get(c, [])]
    out = Path(a.out)
    sim, tag0 = None, tag
    for txk in a.tx_k or [None]:                  # None = test_tx_k (the default, unchanged path)
        if txk is not None and not 1 <= txk <= 100:
            sys.exit(f'--tx-k {txk}: TX ids are 1..100')
        tag = tag0 if txk is None else f'{tag0}__tx{txk}'
        extra = {} if txk is None else dict(tx_k=txk, tx_rule='S5x map and TX of (tile, tx_k) instead of test_tx_k; '
                                            'FC item lists (fc_main_ok ...) are built on test_tx_k and do not apply')
        write_meta(out, f'fc_{a.split}_{tag}_w{a.worker:03d}.meta.json', source=desc, split=a.split, K=K,
                   worker=a.worker, nworkers=a.nworkers, n_items=len(mine), missing=missing,
                   manifest_sha256=None if a.ref else S.manifest_sha(a.source),
                   test=bool(a.no_check or a.max_items or a.keys), **extra)
        fn = out / f'fc_{a.split}_{tag}_w{a.worker:03d}.jsonl'
        done = {(x['scene_key'], x['k']) for x in map(json.loads, open(fn))} if fn.exists() else set()
        if sim is None:
            sim = F.R.Sim(a.threads, f'{a.tmp}/fc_r3_{os.getpid()}')  # fc_score_r3's scratch name (fc_run.finish removes it)
        items = [(k, rows[k] if txk is None else dict(rows[k], test_tx_k=txk)) for k in mine]
        with open(fn, 'a') as log:
            S.fc_rows(sim, ref, truth, items, lambda k: (tag, get(k)), log, done, a.split)


# ---------------------------------------------------------------- crps
def cmd_crps(a):
    import torch
    sys.path.insert(0, str(PHYS.parent / 'training'))
    from common import HEIGHT_SCALE_M
    from final_eval import pit_and_interval
    from metrics_torch import scene_metrics
    assert HEIGHT_SCALE_M == F3.H_MAX, HEIGHT_SCALE_M
    rows, truth = index_rows(a.split), S.Truth()
    tag, K, get, missing, desc = sources_for(a, rows, truth)
    if a.view:                                   # light items of a full-split submission (fairness rule)
        if LIGHT_SPLITS.get(a.view) != a.split:
            sys.exit(f'--view {a.view} needs --split {LIGHT_SPLITS.get(a.view)}')
        rows = {k: rows[k] for k in index_rows(a.view)}
        missing = [k for k in missing if k in rows]
    kk = min(a.first_k or K, K)
    if a.first_k and a.first_k > K:
        sys.exit(f'--first-k {a.first_k} > K {K}')
    ks = tuple(sorted({k for k in S.CRPS_KS + (CURVE_KS if kk > F3.K else ()) if k < kk} | {kk}))
    # (1, 4, 5, 8) / (1, 4, 5, 16) / K 64: (1, 2, 4, 5, 8, 16, 32, 64); refs (1,)
    lab = label(a.view or a.split, kk)
    rng = np.random.default_rng(S.PIT_SEED)    # PIT tie rule of fc_score_r3: one stream, items in scene_key order
    out = Path(a.out)
    name = f'crps_{lab}_{tag}'
    write_meta(out, f'{name}.meta.json', source=desc, split=a.split, view=a.view, K=K, first_k=kk, ks=list(ks),
               label=lab, missing=missing, pit_rule=f'default_rng({S.PIT_SEED}), items in sorted scene_key order of '
               'the scored items, pit_and_interval at k = first_k', manifest_sha256=None if a.ref else
               S.manifest_sha(a.source), test=bool(a.no_check or a.max_items or a.keys))
    tmp = out / f'.{name}.jsonl.tmp'
    with open(tmp, 'w') as f:
        for key in scored_items(a, rows, missing):
            r = rows[key]
            h = torch.from_numpy(np.asarray(get(key), np.float64)[:kk] / F3.H_MAX)[:, None]
            raw = torch.from_numpy(truth.heights(r).astype(np.float64))
            m = scene_metrics(h, raw, ks=ks)
            m[kk].update(pit_and_interval(h, raw, rng))
            f.write(json.dumps(dict(split=lab, source=tag, scene_key=key, tx=int(r['test_tx_k']), K=kk,
                                    metrics={str(k): v for k, v in m.items()})) + '\n')
    os.replace(tmp, out / f'{name}.jsonl')


# ---------------------------------------------------------------- crpsblk
def block_dist(mask):
    """distance (px = m) from each 16 x 16 block centre (16 b + 7.5) to the nearest pixel centre of mask; inf if empty."""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return np.full((F.g.N // BLK, F.g.N // BLK), np.inf)
    c = np.arange(F.g.N // BLK) * BLK + (BLK - 1) / 2
    dy, dx = (c[:, None] - ys[None]) ** 2, (c[:, None] - xs[None]) ** 2      # [16, P]
    return np.sqrt((dy[:, None, :] + dx[None, :, :]).min(-1))


def block_frac(m):
    return np.asarray(m, np.float64).reshape(F.g.N // BLK, BLK, F.g.N // BLK, BLK).mean((1, 3))


class GivenMask:
    """Given-route mask of an item: variants = the variant's condition mask (data/v2_eval_variants_r3
    <split>_mask.npy, packbits); otherwise fc_score_r3.Truth.regions 'given' (drives 0-3 OR, as the FC given column)."""

    def __init__(self, split, truth):
        self.truth, self.v = truth, None
        if split.startswith('id_light__'):
            m = json.loads((F3.VARIANTS / f'{split}_meta.json').read_text())
            self.pos = {k: i for i, k in enumerate(m['scene_keys'])}
            self.v = np.load(F3.VARIANTS / f'{split}_mask.npy')
        self.source = 'variant mask npy' if self.v is not None else 'Truth.regions given (drives 0-3)'

    def get(self, key, r, regions):
        if self.v is None:
            return regions['given']
        return np.unpackbits(self.v[self.pos[key]], axis=-1).reshape(F.g.N, F.g.N).astype(bool)


def cmd_crpsblk(a):
    import torch
    sys.path.insert(0, str(PHYS.parent / 'training'))
    from common import HEIGHT_SCALE_M
    from metrics_torch import block_means, empirical_crps, scene_metrics
    assert HEIGHT_SCALE_M == F3.H_MAX, HEIGHT_SCALE_M
    rows, truth = index_rows(a.split), S.Truth()
    tag, K, get, missing, desc = sources_for(a, rows, truth)
    if a.view:                                   # as crps
        if LIGHT_SPLITS.get(a.view) != a.split:
            sys.exit(f'--view {a.view} needs --split {LIGHT_SPLITS.get(a.view)}')
        rows = {k: rows[k] for k in index_rows(a.view)}
        missing = [k for k in missing if k in rows]
    kk = min(a.first_k or K, K)
    if a.first_k and a.first_k > K:
        sys.exit(f'--first-k {a.first_k} > K {K}')
    lab = label(a.view or a.split, kk)
    gm = GivenMask(a.split, truth)
    keys, tx, blk, mean, bf, dist, hf, worst = [], [], [], [], [], [], [], 0.0
    for key in scored_items(a, rows, missing):
        r = rows[key]
        h = torch.from_numpy(np.asarray(get(key), np.float64)[:kk] / F3.H_MAX)[:, None]     # as crps
        raw = torch.from_numpy(truth.heights(r).astype(np.float64))
        b = empirical_crps(block_means(h[:, 0].double() * HEIGHT_SCALE_M),
                           block_means(raw.double().clamp(0, HEIGHT_SCALE_M))).numpy()       # [256] = scene_metrics'
        ref_mean = scene_metrics(h, raw, ks=(kk,))[kk]['crps_block_mean_m']
        worst = max(worst, abs(float(b.mean()) - ref_mean))
        reg = truth.regions(r)
        t = np.clip(raw.numpy(), 0, F3.H_MAX) > OCC_THR_M
        keys.append(key)
        tx.append(int(r['test_tx_k']))
        blk.append(b.reshape(F.g.N // BLK, F.g.N // BLK))
        mean.append(ref_mean)
        bf.append(block_frac(t))
        dist.append(block_dist(gm.get(key, r, reg)))
        hf.append(block_frac(reg['heldout']))
    if worst > 1e-9:
        sys.exit(f'block CRPS mean differs from scene_metrics by {worst}')
    out = Path(a.out)
    name = f'crpsblk_{lab}_{tag}'
    write_meta(out, f'{name}.meta.json', source=desc, split=a.split, view=a.view, K=K, first_k=kk, label=lab,
               missing=missing, n_items=len(keys), max_abs_diff_vs_scene_metrics=worst, given_mask=gm.source,
               grid='16 x 16 blocks of 16 px, row-major [by, bx] (metrics_torch.block_means); centre 16 b + 7.5 px',
               fields=dict(block_crps_m='f64 empirical_crps of block means (K^2), m', crps_block_mean_m='f64 item mean',
                           bldg_frac='f32 share of true building pixels (> 0.5 m)', has_bldg='bldg_frac > 0',
                           dist_given_m='f32 block centre to nearest given pixel centre, m (inf: no given pixel)',
                           heldout_frac='f32 share of heldout_street_g4 pixels (drives 0-3 definition)'),
               manifest_sha256=None if a.ref else S.manifest_sha(a.source),
               test=bool(a.no_check or a.max_items or a.keys))
    z = lambda x, dt: np.asarray(x, dt).reshape(len(keys), F.g.N // BLK, F.g.N // BLK)    # noqa: E731
    tmp = out / f'.{name}.tmp.npz'
    np.savez(tmp, scene_key=np.array(keys), tx=np.array(tx, np.int64), block_crps_m=z(blk, np.float64),
             crps_block_mean_m=np.array(mean, np.float64), bldg_frac=z(bf, np.float32), has_bldg=z(bf, np.float64) > 0,
             dist_given_m=z(dist, np.float32), heldout_frac=z(hf, np.float32))
    os.replace(tmp, out / f'{name}.npz')


# ---------------------------------------------------------------- occ
def occ_values(h, truth_m):
    """h [K,H,W] m, truth [H,W] m -> per-draw IoU, F1 (Dice), predicted occupied px; union 0 -> 1 (both)."""
    t = np.clip(np.asarray(truth_m, np.float64), 0, F3.H_MAX) > OCC_THR_M
    p = np.asarray(h, np.float64) > OCC_THR_M
    inter = (p & t).sum((1, 2)).astype(np.float64)
    union = (p | t).sum((1, 2)).astype(np.float64)
    tot = p.sum((1, 2)).astype(np.float64) + t.sum()
    iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    f1 = np.where(tot > 0, 2 * inter / np.maximum(tot, 1), 1.0)
    return iou.tolist(), f1.tolist(), p.sum((1, 2)).astype(int).tolist(), int(t.sum())


def cmd_occ(a):
    rows, truth = index_rows(a.split), S.Truth()
    tag, K, get, missing, desc = sources_for(a, rows, truth)
    out = Path(a.out)
    name = f'occ_{a.split}_{tag}'
    write_meta(out, f'{name}.meta.json', source=desc, split=a.split, K=K, missing=missing,
               rule=f'pred h > {OCC_THR_M} m, true clip(h, 0, 255) > {OCC_THR_M} m; IoU, F1 per draw, 1 if union empty',
               manifest_sha256=None if a.ref else S.manifest_sha(a.source),
               test=bool(a.no_check or a.max_items or a.keys))
    tmp = out / f'.{name}.jsonl.tmp'
    with open(tmp, 'w') as f:
        for key in scored_items(a, rows, missing):
            r = rows[key]
            iou, f1, npred, ntrue = occ_values(np.asarray(get(key)), truth.heights(r))
            f.write(json.dumps(dict(split=a.split, source=tag, scene_key=key, tx=int(r['test_tx_k']), K=len(iou),
                                    iou=iou, f1=f1, pred_px=npred, true_px=ntrue)) + '\n')
    os.replace(tmp, out / f'{name}.jsonl')


# ---------------------------------------------------------------- summarize
def parse_views(views):
    out = []
    for v in views or []:
        s, _, k = v.partition('@k')
        if s not in LIGHT_SPLITS or not k.isdigit():
            sys.exit(f'--view {v}: need <light split>@k<k>, e.g. id_light200@k8')
        out.append((s, int(k)))
    return out


def relabel(rows, views, kfield):
    """FC / occ rows -> (rows with their group label, duplicates dropped). Light-split rows: '<split>@k<K>' (K = draws
    per item of the (split, source) group). Views '<light>@k<k>': rows of the light items with draws < k, taken from
    the full parent split and from light-split groups with K > k. A (label, source, scene_key, k) seen twice (e.g. a
    reference row scored on both id_test and id_light200) is kept once, native rows first; the drop count is reported."""
    kmax = defaultdict(int)
    for x in rows:
        kmax[x['split'], x['source']] = max(kmax[x['split'], x['source']], kfield(x))
    out, dup = {}, 0

    def add(y):
        nonlocal dup
        key = (y['split'], y['source'], y['scene_key'], y.get('k'))
        if key in out:
            dup += 1
        else:
            out[key] = y
    for x in rows:
        add(dict(x, split=label(x['split'], kmax[x['split'], x['source']])))
    for s, k in views:
        keys = set(expected(s))
        for x in rows:
            K = kmax[x['split'], x['source']]
            if x['scene_key'] not in keys or x['split'] not in (s, LIGHT_SPLITS[s]) or (x['split'] == s and K <= k):
                continue
            lab = label(s, min(k, K))
            if 'iou' in x:
                add(dict(x, split=lab, iou=x['iou'][:k], f1=x['f1'][:k], pred_px=x['pred_px'][:k], K=min(k, x['K'])))
            elif x['k'] < k:
                add(dict(x, split=lab))
    return list(out.values()), dup


def base_split(lab):
    return lab.split('@k')[0]


def coverage(lab, keys_scored, lst=None, lists=None):
    exp = set(expected(base_split(lab)))
    if lst:
        exp &= lists[lst]
    miss = sorted(exp - set(keys_scored))
    return dict(n_expected=len(exp), n_scored=len(set(keys_scored) & exp), n_missing=len(miss), missing=miss[:20])


def v2plus_lists():
    """-> ({fc_*_ok: set of scene keys}, sha256) of the v2+ FC item lists (`lists` output); exits unless they are bound
    to the v2+ index (c65323ca) and the locked builder fc_main_ok_r3.py (95496a03) and cover exactly the 2,592 items."""
    p = V2PLUS_LISTS
    if not p.exists():
        sys.exit(f'{V2PLUS} FC rows need the v2+ FC item lists (score_r3_extra.py lists): {p} not found '
                 '(--v2plus-lists / R2M_V2PLUS_LISTS)')
    b = p.read_bytes()
    d = json.loads(b)
    if d.get('index_sha256') != V2PLUS_SHA or d.get('code_sha256') != FC_MAIN_OK_SHA:
        sys.exit(f'{p}: index_sha256 {str(d.get("index_sha256"))[:8]} / code_sha256 {str(d.get("code_sha256"))[:8]} '
                 f'!= v2+ index {V2PLUS_SHA[:8]} / fc_main_ok_r3 {FC_MAIN_OK_SHA[:8]}')
    if (d.get('built_by') or {}).get('sample_of_first_chunks') or \
            sorted(t['scene_key'] for t in d['tiles']) != sorted(expected(V2PLUS)):
        sys.exit(f'{p}: tiles are not the {V2PLUS_N} {V2PLUS} items')
    return {k: set(v) for k, v in d.items() if k.startswith('fc_') and k.endswith('_ok')}, hashlib.sha256(b).hexdigest()


def finite(v):
    return v is not None and not isinstance(v, bool) and isinstance(v, (int, float)) and bool(np.isfinite(v))


def add_valid(res, cell, items):
    """items [(item, value or None)] of one flat cell, in the order its existing CI uses -> <cell>_valid (mean over the
    items with a finite value), <cell>_ci95_valid (fc_eval.boot = make_tables.boot) and <cell>_n_valid, only when some
    item has no finite value."""
    bad = [k for k, v in items if not finite(v)]
    if not bad:
        return
    good = [float(v) for _, v in items if finite(v)]
    mean, ci = F.boot(good) if good else (None, None)
    res['flat'][f'{cell}_valid'], res['flat'][f'{cell}_ci95_valid'], res['flat'][f'{cell}_n_valid'] = mean, ci, len(good)
    res['valid'][cell] = dict(n_items=len(items), n_valid=len(good), n_invalid=len(bad),
                              invalid_items=[str(k) for k in bad[:20]])


def fc_items(rows, col, keep=None):
    """FC rows of one group -> [((scene_key, tx), per-item mean over draws or None)] sorted as fc_eval.aggregate;
    None when a draw is None or not finite (fc_eval.aggregate drops only the None ones)."""
    items = defaultdict(list)
    for x in rows:
        if keep is None or x['scene_key'] in keep:
            items[x['scene_key'], x['tx']].append(x.get(col))
    return [(k, float(np.mean(v)) if all(finite(y) for y in v) else None) for k, v in sorted(items.items())]


def cmd_summarize(a):
    sys.path.insert(0, str(PHYS.parent / 'training'))
    lists = {k: set(v) for k, v in json.loads(S.LISTS.read_text()).items() if k.startswith('fc_') and k.endswith('_ok')}
    views = parse_views(a.view)
    fc, crps, occ = [], [], []
    for d in a.out:
        for pat, acc in (('fc_*.jsonl', fc), ('crps_*.jsonl', crps), ('occ_*.jsonl', occ)):
            for f in sorted(Path(d).glob(pat)):
                acc += [json.loads(line) for line in open(f)]
    fc, dup_fc = relabel(fc, views, lambda x: x['k'] + 1)
    occ, dup_occ = relabel(occ, views, lambda x: x['K'])
    partial, draws = [], defaultdict(lambda: defaultdict(set))     # every item K draws (appendix 12)
    for x in fc:
        draws[x['split'], x['source']][x['scene_key'], x['tx']].add(x['k'])
    for (sp_, src_), items in sorted(draws.items()):
        K = max(max(v) for v in items.values()) + 1
        n = sum(v != set(range(K)) for v in items.values())
        if n:
            partial.append(f'fc {sp_}/{src_}: {n} of {len(items)} items without draws 0..{K - 1}')
    occ_k = defaultdict(Counter)
    for x in occ:
        occ_k[x['split'], x['source']][len(x['iou'])] += 1
    for (sp_, src_), Ks in sorted(occ_k.items()):
        if len(Ks) > 1:
            partial.append(f'occ {sp_}/{src_}: draws per item {dict(Ks)}')
    if partial and not a.allow_partial:
        sys.exit('items short of K draws (give --allow-partial to summarize anyway):\n' + '\n'.join(partial[:20]))
    uniq = {(x['split'], x['source'], x['scene_key']): x for x in reversed(crps)}     # first occurrence kept
    dup_crps, crps = len(crps) - len(uniq), list(uniq.values())
    v2p_sha = None
    if any(base_split(x['split']) == V2PLUS for x in fc):  # v2+ lists united with the r3 lists (disjoint scene keys)
        v2l, v2p_sha = v2plus_lists()
        if set(v2l) != set(lists) or set().union(*lists.values()) & set(expected(V2PLUS)):
            sys.exit('v2+ FC item lists: columns differ from the r3 lists or scene keys overlap them')
        lists = {k: lists[k] | v2l[k] for k in lists}
    res = dict(fc=S.summarize_fc(fc, lists) if fc else {}, crps={}, occ={}, flat={}, coverage={},
               duplicates_dropped=dict(fc=dup_fc, crps=dup_crps, occ=dup_occ),
               code_sha256=code_sha(), lists_sha256=F3.sha256(S.LISTS), light_subset_sha256=F3.sha256(LIGHT),
               views=a.view or [], valid={}, partial=partial)
    if v2p_sha:
        res.update(v2plus_lists=str(V2PLUS_LISTS), v2plus_lists_sha256=v2p_sha, v2plus_index_sha256=V2PLUS_SHA)
    flat, cov = res['flat'], res['coverage']
    fc_by = defaultdict(list)
    for x in fc:
        fc_by[f"{x['split']}/{x['source']}"].append(x)
    fc_keys = defaultdict(set)
    for x in fc:
        fc_keys[f"{x['split']}/{x['source']}"].add(x['scene_key'])
    for grp, g in res['fc'].items():                      # flat keys as fc_score_r3: <label>/<run>__<cond>/<column>
        lab, cond = grp.split('/')[0], grp.rsplit('__', 1)[-1]
        regions = [('full', None)] if (base_split(lab).startswith('id_light__') and base_split(lab) != CONTROL_205) \
            or re.search(r'__tx\d+$', grp) \
            else S.REGIONS                                 # held-out / given FC undefined off drives 0-3 clean
        for region, lst in regions:
            v = g.get(f'{region}_union', {})              # absent when no scored item is on the region's list
            flat[f'{grp}/fc_{region}_union'] = v.get('fc_db')
            flat[f'{grp}/fc_{region}_union_ci95'] = v.get('ci95')
            c = coverage(lab, fc_keys[grp], lst, lists)
            its = fc_items(fc_by[grp], f'fc_{region}_union', lists[lst] if lst else None)
            c['null_items'] = sum(x is None for _, x in its)   # None or NaN / inf draw (appendix 12; aggregate: None)
            cov[f'{grp}/fc_{region}_union'] = c
            flat[f'{grp}/fc_{region}_union_n'] = c['n_scored'] - c['null_items']
            flat[f'{grp}/fc_{region}_union_left_out'] = c['n_missing'] + c['null_items']
            add_valid(res, f'{grp}/fc_{region}_union', its)
        if ('heldout', 'fc_main_ok') in regions:
            flat[f'{grp}/fc_heldout_union_{cond}'] = g.get('heldout_union', {}).get('fc_db')
    if crps:
        from evaluation import aggregate
        groups = defaultdict(list)
        for x in crps:
            groups[f"{x['split']}/{x['source']}"].append(x)
        for grp, xs in sorted(groups.items()):
            xs = sorted(xs, key=lambda x: x['scene_key'])
            Ks = {x['K'] for x in xs}
            assert len(Ks) == 1, f'{grp}: mixed K {Ks}'
            K = Ks.pop()
            ks = sorted({int(k) for x in xs for k in x['metrics']})
            g = res['crps'][grp] = {str(k): aggregate([dict(scene_key=x['scene_key'], metrics={str(k): {
                f: v for f, v in x['metrics'][str(k)].items() if not isinstance(v, list)}}) for x in xs], k)
                for k in ks}
            for h in ('pit_hist', 'pit_hist_bldg'):
                if h in xs[0]['metrics'][str(K)]:
                    g[str(K)][f'{h}_total'] = np.sum([x['metrics'][str(K)][h] for x in xs], 0).tolist()
            g['K'] = K
            g['crps_block_mean_m_ci95'] = F.boot([x['metrics'][str(K)]['crps_block_mean_m'] for x in xs])[1]
            s = g[str(K)]
            for f in ('crps_block_mean_m', 'energy_block_m', 'pixel_mean_mae_m', 'block_q05_q95_coverage_bldg',
                      'block_q05_q95_width_bldg_m', 'block_cov_empty_tol05', 'block_cov_tol05'):
                flat[f'{grp}/{f}'] = s.get(f)
            flat[f'{grp}/crps_block_mean_m_ci95'] = g['crps_block_mean_m_ci95']
            flat[f'{grp}/K'] = K
            c = cov[f'{grp}/crps'] = coverage(grp.split('/')[0], [x['scene_key'] for x in xs])
            flat[f'{grp}/crps_n'], flat[f'{grp}/crps_left_out'] = c['n_scored'], c['n_missing']
            for f in ('crps_block_mean_m', 'energy_block_m', 'pixel_mean_mae_m', 'block_q05_q95_coverage_bldg',
                      'block_q05_q95_width_bldg_m', 'block_cov_empty_tol05', 'block_cov_tol05'):
                if any(f in x['metrics'][str(K)] for x in xs):
                    add_valid(res, f'{grp}/{f}', [(x['scene_key'], x['metrics'][str(K)].get(f)) for x in xs])
    groups = defaultdict(list)
    for x in occ:
        groups[f"{x['split']}/{x['source']}"].append(x)
    for grp, xs in sorted(groups.items()):
        xs = sorted(xs, key=lambda x: x['scene_key'])
        o = res['occ'][grp] = dict(n_items=len(xs), n_samples=sum(len(x['iou']) for x in xs),
                                   K=sorted({len(x['iou']) for x in xs}))
        for m in ('iou', 'f1'):
            per = [float(np.mean(x[m])) for x in xs]
            mean, ci = F.boot(per)
            o[m] = dict(mean=mean, ci95=ci, within_item_sd=float(np.mean([np.std(x[m]) for x in xs])))
            flat[f'{grp}/occ_{m}'], flat[f'{grp}/occ_{m}_ci95'] = mean, ci
            add_valid(res, f'{grp}/occ_{m}', [(x['scene_key'], float(np.mean(x[m])) if all(finite(y) for y in x[m])
                                               else None) for x in xs])
        c = cov[f'{grp}/occ'] = coverage(grp.split('/')[0], [x['scene_key'] for x in xs])
        flat[f'{grp}/occ_n'], flat[f'{grp}/occ_left_out'] = c['n_scored'], c['n_missing']
    tmp = Path(a.json_out).with_suffix('.tmp')
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, a.json_out)
    if not a.quiet:
        print(json.dumps(flat, indent=1))


# ---------------------------------------------------------------- lists (v2+ FC item lists)
def fc_main_ok():
    """physics/fc_main_ok_r3.py: the locked builder of the r3 FC item lists (95496a03 = fc_item_lists_r3.json's
    code_sha256), imported unchanged."""
    p = PHYS / 'fc_main_ok_r3.py'
    if F3.sha256(p) != FC_MAIN_OK_SHA:
        sys.exit(f'{p} is not the locked {FC_MAIN_OK_SHA[:8]}')
    import fc_main_ok_r3
    return fc_main_ok_r3


def _lists_work(job):
    import fc_main_ok_r3
    return job[0], fc_main_ok_r3.work(job)


def lists_jobs(M, rows):
    """{S5x chunk file: [index rows]} sorted, grouped exactly as fc_main_ok_r3.main (its s5x_chunks map; test / holdout
    rows)."""
    where = M.s5x_chunks()
    jobs = defaultdict(list)
    for r in rows:
        if r['split'] in ('test', 'holdout'):
            jobs[where[M.real(str(M.DATA_ROOT / r['files']['heights'])), r['tile_id']]].append(r)
    return dict(sorted(jobs.items()))


def lists_summary(rep):
    return dict(index_sha256=rep['index_sha256'][:8], n_tiles=len(rep['tiles']),
                heldout_ok=sum(bool(x['heldout_ok']) for x in rep['tiles']),
                **{k: len(rep[k]) for k in ('fc_main_ok', 'fc_buf10_ok', 'fc_given_ok')})


def cmd_lists(a):
    """fc_main_ok_r3.work per S5x chunk (pool of --workers, one checkpoint line per chunk), then main's assembly."""
    import multiprocessing as mp
    M = fc_main_ok()
    if a.index_rows == 'r3':
        idx = F3.INDEX
        rows = [json.loads(line) for line in open(idx)]
    else:
        idx = V2PLUS_INDEX
        rows = list(v2plus_rows().values())
    idx_sha = F3.sha256(idx)
    jobs = lists_jobs(M, rows)
    if a.max_chunks:
        jobs = dict(list(jobs.items())[:a.max_chunks])
    ck = Path(a.checkpoint) if a.checkpoint else Path(a.out).with_name(Path(a.out).name + '.ck.jsonl')
    done = {}
    if ck.exists():
        for line in open(ck):
            try:
                x = json.loads(line)
            except ValueError:                          # a cut last line of a killed run: that chunk is redone
                continue
            if x.get('index_sha256') == idx_sha and x.get('code_sha256') == FC_MAIN_OK_SHA:
                done[x['chunk']] = x['tiles']
    todo = [(c, rs) for c, rs in jobs.items() if c not in done]
    t0, stopped = time.time(), False
    if todo:
        with open(ck, 'a') as f, mp.get_context('fork').Pool(a.workers) as pool:
            for c, tiles in pool.imap_unordered(_lists_work, todo):
                done[c] = tiles
                f.write(json.dumps(dict(chunk=c, index_sha256=idx_sha, code_sha256=FC_MAIN_OK_SHA, tiles=tiles)) + '\n')
                f.flush()
                if a.budget_s and time.time() - t0 > a.budget_s and len(set(jobs) - set(done)):
                    stopped = True
                    break
    left = len(set(jobs) - set(done))
    print(json.dumps(dict(chunks=len(jobs), done=len(jobs) - left, left=left, sec=round(time.time() - t0, 1))),
          flush=True)
    if left:
        sys.exit(3 if stopped else 1)
    tiles = sorted((t for c in jobs for t in done[c]), key=lambda x: x['scene_key'])
    tot = defaultdict(lambda: defaultdict(int))                      # = fc_main_ok_r3.main
    for x in tiles:
        for key in (x['split'], f"{x['split']}/{x['city']}"):
            tot[key]['n'] += 1
            for f in ('heldout_ok', 'fc_main_ok', 'fc_buf10_ok', 'fc_given_ok'):
                tot[key][f] += bool(x[f])
    rep = dict(rule=M.__doc__.split('\n\n')[0], index=str(idx), index_sha256=idx_sha,
               code_sha256=F3.sha256(PHYS / 'fc_main_ok_r3.py'), min_nonfloor=M.MIN_NF,
               given_drives=list(range(M.GIVEN)), totals={k: dict(v) for k, v in sorted(tot.items())},
               fc_main_ok=[x['scene_key'] for x in tiles if x['fc_main_ok']],
               fc_buf10_ok=[x['scene_key'] for x in tiles if x['fc_buf10_ok']],
               fc_given_ok=[x['scene_key'] for x in tiles if x['fc_given_ok']], tiles=tiles,
               built_by=dict(tool='score_r3_extra.py lists', extra_code_sha256=code_sha(), chunks=len(jobs),
                             sample_of_first_chunks=a.max_chunks or None,
                             note='fc_main_ok_r3.work called unchanged per S5x chunk (rows grouped by its s5x_chunks '
                                  'as its main); totals / lists assembled as its main; checkpointed per chunk'))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f'.{out.name}.tmp')
    tmp.write_text(json.dumps(rep, indent=1))
    os.replace(tmp, out)
    print(json.dumps(lists_summary(rep)))


# ---------------------------------------------------------------- pack
def cmd_pack(a):
    """gptimg_bench decode output (sub/inverse_<setting>/fc_<group>_<i>.npz, group = id_test / ood_test) -> one
    submission dir + MANIFEST entry. Bytes are copied unchanged; check / scoring read the copy."""
    src, group = Path(a.from_dir), parent_split(a.split)
    files = sorted(src.glob(f'fc_{group}_*.npz'))
    if not files:
        sys.exit(f'no fc_{group}_*.npz in {src}')
    root = Path(a.preds_root) / a.run
    dst = root / a.cond / a.split
    if dst.exists() and any(dst.iterdir()):
        sys.exit(f'{dst} not empty')
    dst.mkdir(parents=True, exist_ok=True)
    man_p = root / 'MANIFEST.json'
    man = json.loads(man_p.read_text()) if man_p.exists() else dict(K=a.k, index_sha256=F3.sha256(F3.INDEX),
                                                                       shards={}, sources={})
    if man.get('K') != a.k or man.get('index_sha256') != F3.sha256(F3.INDEX):
        sys.exit(f'{man_p}: K {man.get("K")} / index sha differ from this pack (K {a.k})')
    for i, f in enumerate(files):
        z = np.load(f)
        n = len(z['scene_key'])
        out = dst / f'shard_{i:04d}.npz'
        shutil.copyfile(f, dst / f'.{out.name}.tmp.npz')
        os.replace(dst / f'.{out.name}.tmp.npz', out)
        man['shards'][f'{a.cond}/{a.split}/{out.name}'] = dict(sha256=F3.sha256(out), rows=n, from_file=str(f),
                                                                 from_sha256=F3.sha256(f))
    dec = src.parent.parent / 'decode' / f'{src.name}.json'
    man['sources'][f'{a.cond}/{a.split}'] = dict(from_dir=str(src), group=group, decode_json=str(dec),
                                                  decode_json_sha256=F3.sha256(dec) if dec.exists() else None,
                                                  packed=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                                  packer_sha256=F3.sha256(Path(__file__).resolve()))
    tmp = man_p.with_suffix('.tmp')
    tmp.write_text(json.dumps(man, indent=1))
    os.replace(tmp, man_p)
    print(json.dumps(dict(dst=str(dst), shards=len(files), K=a.k)))


def main():
    global V2PLUS_INDEX, V2PLUS_LISTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('check')
    p.add_argument('--source', required=True)
    p.add_argument('--split', required=True)
    p.add_argument('--manifest')
    p.add_argument('--k', type=int, help='expected K (refuse another MANIFEST K)')
    p.add_argument('--allow-missing', action='store_true')
    p.add_argument('--out')
    for name in ('fc', 'crps', 'occ', 'crpsblk'):
        p = sp.add_parser(name)
        g = p.add_mutually_exclusive_group(required=True)
        g.add_argument('--source')
        g.add_argument('--ref', choices=REFS)
        p.add_argument('--split', required=True)
        p.add_argument('--out', required=True)
        p.add_argument('--max-items', type=int)
        p.add_argument('--keys', nargs='+', help='tests only: score these scene_keys')
        p.add_argument('--allow-missing', action='store_true', help='score the items present; missing ones recorded')
        p.add_argument('--no-check', action='store_true', help='tests on fake submissions only')
        if name == 'fc':
            p.add_argument('--worker', type=int, default=0)
            p.add_argument('--nworkers', type=int, default=1)
            p.add_argument('--threads', type=int, default=8)
            p.add_argument('--tmp', default='/tmp')
            p.add_argument('--tx-k', type=int, nargs='+', help='TX ids (1..100) instead of test_tx_k; tag __tx<K>')
        if name in ('crps', 'crpsblk'):
            p.add_argument('--view', choices=list(LIGHT_SPLITS))
            p.add_argument('--first-k', type=int)
    p = sp.add_parser('summarize')
    p.add_argument('--out', nargs='+', required=True)
    p.add_argument('--json-out', required=True)
    p.add_argument('--allow-partial', action='store_true', help='summarize groups whose items lack draws (listed)')
    p.add_argument('--view', nargs='*')
    p.add_argument('--quiet', action='store_true')
    p = sp.add_parser('pack')
    p.add_argument('--from', dest='from_dir', required=True)
    p.add_argument('--split', required=True, choices=list(LIGHT_SPLITS))
    p.add_argument('--run', required=True)
    p.add_argument('--cond', required=True)
    p.add_argument('--preds-root', required=True)
    p.add_argument('--k', type=int, required=True)
    p = sp.add_parser('lists')
    p.add_argument('--out', required=True)
    p.add_argument('--checkpoint', help='per-chunk results (jsonl, resumed); default <out>.ck.jsonl')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--budget-s', type=float, help='stop taking new chunks after this many seconds (exit 3: rerun)')
    p.add_argument('--index-rows', choices=['v2plus', 'r3'], default='v2plus',
                   help='r3: the FREEZE_INDEX test / holdout rows (regression against fc_item_lists_r3.json)')
    p.add_argument('--max-chunks', type=int, help='first n chunks only (regression sample)')
    for p in sp.choices.values():
        p.add_argument('--v2plus-index', help=f'v2plus_test index (sha256 must be {V2PLUS_SHA[:8]}); default {V2PLUS_INDEX}')
        p.add_argument('--v2plus-lists', help=f'v2plus_test FC item lists (lists output); default {V2PLUS_LISTS}')
    a = ap.parse_args()
    V2PLUS_INDEX = Path(a.v2plus_index) if a.v2plus_index else V2PLUS_INDEX
    V2PLUS_LISTS = Path(a.v2plus_lists) if a.v2plus_lists else V2PLUS_LISTS
    if a.cmd in ('fc', 'crps', 'occ', 'crpsblk'):
        parent_split(a.split)
    dict(check=cmd_check, fc=cmd_fc, crps=cmd_crps, crpsblk=cmd_crpsblk, occ=cmd_occ, summarize=cmd_summarize,
         pack=cmd_pack, lists=cmd_lists)[a.cmd](a)


if __name__ == '__main__':
    main()
