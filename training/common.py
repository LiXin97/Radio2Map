"""Shared paths, hashing and provenance helpers for the training code."""
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parent
CODE_DIR = TRAINING_DIR.parent
PROJECT_ROOT = CODE_DIR.parent
DATASET_ROOT = PROJECT_ROOT / 'dataset_v1'
SPLIT_FILE = CODE_DIR / 'artifacts' / 'prospective_splits.json'
INDEX_FILE = PROJECT_ROOT / 'dataset_v1_index.json'
LEGACY_SRC = PROJECT_ROOT / 'legacy_src'   # backbone model file (not shipped)
SPLIT_NAMES = ('train', 'model_selection', 'calibration', 'id_test', 'ood_test')

# Power normalisation fixed by the execution protocol. The height scale (normalisation unit and truth cap) depends on the
# data version: v1 100 m as in the protocol (v1 results reproduce bit for bit), v2 255 m (heights_v2 are
# integer metres 0-255). Every v2 process sets R2M_DATA_VERSION=v2 before anything imports common; datasets refuses a
# cache of the other version (check_data_version), so a forgotten variable fails loudly instead of truncating at 100 m.
POWER_LOW_DBM, POWER_HIGH_DBM = -120, -70
HEIGHT_SCALE_BY_VERSION = {'v1': 100.0, 'v2': 255.0}
DATA_VERSION = os.environ.get('R2M_DATA_VERSION', 'v1')
if DATA_VERSION not in HEIGHT_SCALE_BY_VERSION:
    raise ValueError(f'R2M_DATA_VERSION={DATA_VERSION!r}; expected one of {sorted(HEIGHT_SCALE_BY_VERSION)}')
HEIGHT_SCALE_M = HEIGHT_SCALE_BY_VERSION[DATA_VERSION]


def cache_data_version(meta):
    """'v2' for a v2 benchmark cache (build_cache_v2.py, schema radio2map-v2bench-*), else 'v1' (incl. the v1
    multi-TX cache, schema radio2map-cache-v2)."""
    return 'v2' if str(meta.get('schema', '')).startswith('radio2map-v2bench') else 'v1'


def check_data_version(meta, what='cache'):
    v = cache_data_version(meta)
    if v != DATA_VERSION:
        raise ValueError(f'{what} is data version {v} but R2M_DATA_VERSION={DATA_VERSION} '
                         f'(HEIGHT_SCALE_M {HEIGHT_SCALE_M:g} m); run with R2M_DATA_VERSION={v}')


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj):
    return sha256_bytes(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode())


def config_sha256(cfg):
    """Hash of a run config excluding location-only fields (run_dir, data.cache_dir)."""
    c = json.loads(json.dumps(cfg))
    c.pop('run_dir', None)
    c.get('data', {}).pop('cache_dir', None)
    return sha256_json(c)


def load_splits(path=SPLIT_FILE):
    splits = json.loads(Path(path).read_text())
    sets = {name: set(splits[name]) for name in SPLIT_NAMES}
    total = sum(len(s) for s in sets.values())
    if total != len(set().union(*sets.values())):
        raise ValueError('prospective splits overlap')
    for name in SPLIT_NAMES:
        if len(sets[name]) != len(splits[name]):
            raise ValueError(f'duplicate scene inside split {name}')
    return splits


def load_index_pairs(path=INDEX_FILE, dedupe=True):
    """Return the (tx, trajectory) pairs of the single-TX/single-trajectory index.

    The file has 100 entries but only 93 distinct pairs; duplicates are removed
    (first occurrence order kept) unless dedupe=False.
    """
    entries = json.loads(Path(path).read_text())
    pairs = []
    for e in entries:
        if len(e['tx_indices']) != 1 or len(e['traj_indices']) != 1:
            raise ValueError('expected one TX and one trajectory per index entry')
        pair = (int(e['tx_indices'][0]), int(e['traj_indices'][0]))
        if dedupe and pair in pairs:
            continue
        pairs.append(pair)
    return pairs


def source_hashes(paths):
    return {str(Path(p).relative_to(PROJECT_ROOT)) if str(p).startswith(str(PROJECT_ROOT)) else str(p): sha256_file(p)
            for p in paths}


def code_hashes():
    files = sorted(TRAINING_DIR.glob('*.py')) + [LEGACY_SRC / 'model.py']
    return source_hashes(files)


def environment_info():
    info = dict(python=sys.version.split()[0], platform=platform.platform(), hostname=platform.node(),
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    try:
        import numpy
        info['numpy'] = numpy.__version__
    except ImportError:
        pass
    try:
        import torch
        info.update(torch=torch.__version__, torch_cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None)
        if torch.cuda.is_available():
            info['gpu'] = torch.cuda.get_device_name(0)
            info['gpu_count'] = torch.cuda.device_count()
            info['bf16_supported'] = torch.cuda.is_bf16_supported()
    except ImportError:
        pass
    try:
        info['driver'] = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                        capture_output=True, text=True, timeout=20).stdout.split('\n')[0].strip()
    except Exception:
        info['driver'] = None
    return info


def retry_io(fn, *args, tries=30, wait=30, **kw):
    """Run fn; on a transient storage error (EDQUOT 122 / EIO 5)
    wait and retry up to tries x wait seconds instead of killing a multi-day run. Other errors raise at once."""
    import time
    for i in range(tries):
        try:
            return fn(*args, **kw)
        except OSError as e:
            if e.errno not in (5, 122) or i == tries - 1:
                raise
            print(f'retry_io: {e!r}; retry {i + 1}/{tries - 1} in {wait}s', flush=True)
            time.sleep(wait)


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def write_json(path, obj):
    retry_io(_write_json, path, obj)


def _append_jsonl(path, obj):
    with open(path, 'a') as f:
        f.write(json.dumps(obj, allow_nan=False) + '\n')


def append_jsonl(path, obj):
    retry_io(_append_jsonl, path, obj)


def git_state():
    """Commit and dirty flag of the training-code repository (training)."""
    try:
        head = subprocess.run(['git', '-C', str(TRAINING_DIR), 'rev-parse', 'HEAD'], capture_output=True, text=True,
                              timeout=20).stdout.strip()
        dirty = subprocess.run(['git', '-C', str(TRAINING_DIR), 'status', '--porcelain'], capture_output=True, text=True,
                               timeout=20).stdout.strip()
        return dict(commit=head or None, dirty=bool(dirty), dirty_files=dirty.splitlines()[:50])
    except Exception as e:
        return dict(commit=None, error=repr(e))


def snapshot_code(dest):
    """Copy the training sources (and the legacy backbone file) next to a run."""
    import shutil
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for f in sorted(TRAINING_DIR.glob('*.py')) + sorted(TRAINING_DIR.glob('*.sh')) + [LEGACY_SRC / 'model.py']:
        shutil.copy2(f, dest / (('legacy_' if f.parent == LEGACY_SRC else '') + f.name))

