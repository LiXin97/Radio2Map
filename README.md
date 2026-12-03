# Radio2Map: Reading 3D Cities from Sparse Radio Measurements with an Image Editor

[![arXiv](https://img.shields.io/badge/arXiv-2612.03464-b31b1b.svg)](https://arxiv.org/abs/2612.03464)
[![Project Page](https://img.shields.io/badge/Project-lixin.ai%2FRadio2Map-blue.svg)](https://lixin.ai/Radio2Map)
[![OpenMaxwell](https://img.shields.io/badge/OpenMaxwell-openmaxwell.org-16325C.svg)](https://openmaxwell.org/)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

**Authors:** Xin Li, Yiyang Zhu, Chau Yuen  
**Affiliation:** Nanyang Technological University · [OpenMaxwell](https://openmaxwell.org/)  
**Paper:** [arXiv:2612.03464](https://arxiv.org/abs/2612.03464) · **Project Page:** [https://lixin.ai/Radio2Map](https://lixin.ai/Radio2Map)

---

This repository holds the code that evaluates Radio2Map-Bench and the code of the Radio2Map method.
It has 29 Python files and 4 data files; `MANIFEST_sha256.txt` lists the sha256 of every file.

- **Scoring** (`physics/`, 10 files). `physics/score_r3_extra.py` computes block CRPS, interval coverage, building
  occupancy IoU / F1 and per-block CRPS, checks a submission, and writes the summaries. It imports the scorers
  `physics/fc_score_r3.py`, `physics/fc_eval_r3.py`, `physics/fc_eval_v2.py` and `physics/fc_eval.py`.
  `physics/score_r3_more.py` re-scores by observability layer.
- **Final method** (`training/`, 19 files). `training/t12_edit.py` fine-tunes Qwen-Image-2.1 with LoRA through its
  image-editing interface, and samples and decodes. `training/t12_edit_cont.py` continues training,
  `training/t12_edit_test.py` writes K draws per test item in the format the scorers read, and `training/t12_edit_abl.py`
  holds the ablation options. `training/t12_lora.py` and `training/t12_g0.py` hold the shared LoRA code and the height color code.
- **Cache builders**: `training/build_cache_v2.py` (inverse training cache) and `training/fwd_v2_data.py` (forward cache and packs).
- **Data files**: `artifacts/light_subset_v2.json` (the light test subset), `reports/v2_freeze_check/r3/fc_item_lists_r3.json`
  (the tiles each FC column is computed on), `artifacts/prompt_template_v1.txt` (the text template the method renders) and
  `reports/t12/g0_luts.npz` (the color look-up tables of the height encoding).

This package does not include the model weights (the LoRA adapters), the baselines, the benchmark data, run outputs, or the
code that generated the benchmark (building heights, drive routes, ray tracing). The benchmark data are not in this package;
we will release them with the paper.

## Without the benchmark data

Three self-tests run from this package alone, on CPU:

```
export R2M_DATA_VERSION=v2
(cd training && python t12_edit_cont.py selftest)
(cd training && python t12_edit_abl.py selftest --tmp SCRATCH_DIR)
(cd physics  && python fc_eval_r3.py selftest)
```

## Requirements

Python 3.12. The table lists what the scoring commands and the method scripts load. Versions are those of our test
environment; "not recorded" means that the package is not in our test environment and the version used for the paper's runs
is not recorded in this package.

| Package | Version | License | Used by |
|---|---|---|---|
| numpy | 2.5.3 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | scoring and method |
| torch | 2.9.1 | BSD-3-Clause | scoring and method |
| tqdm | 4.70.1 | MPL-2.0 AND MIT | scoring and method |
| scipy | 1.18.1 | BSD-3-Clause | occ --ref flat and score_r3_more.py |
| diffusers | not recorded | Apache-2.0 | method (Qwen-Image-2.1 pipeline) |
| peft | not recorded | Apache-2.0 | method (LoRA) |
| Pillow | 12.3.0 | MIT-CMU | method |
| matplotlib | 3.11.2 | Matplotlib License (PSF-based) | t12_g0.py luts only (rebuilds g0_luts.npz) |
| Sionna RT, Mitsuba 3, Dr.Jit | not needed | Apache-2.0; BSD; BSD | ray-traced re-simulation only (fc, not runnable from this package) |

The method also needs the base model Qwen-Image-2.1 (revision `d26bb61231c349cf6b7896fa83353113880e1ba3`), under the Qwen research license.

## Data layout and environment variables

Place this package next to the `data/` directory of the benchmark release:

```
<root>/Radio2Map/          this repository
<root>/data/               the benchmark release (data/v2_freeze/FREEZE_INDEX.jsonl and the files its rows name)
<root>/sim_v2/             the S5x radio-map traces, released with the benchmark data; read only to rebuild the caches
```

| Variable | Meaning |
|---|---|
| `R2M_DATA_VERSION` | must be `v2` |
| `R2M_DATA_ROOT` | the directory that the `files` paths in `FREEZE_INDEX.jsonl` are relative to (default: the parent of `<root>`) |
| `R2M_ROOT` | project root used by `physics/gate2_sim.py` (default `.`) |

The scorers find `artifacts/` and `reports/` inside this package and the index under `<root>/data/`.

## Scoring a submission

A submission is one directory of npz shards with a `MANIFEST.json`; the docstring of `physics/fc_eval_r3.py` gives the format.
Run from the repository root:

```
export R2M_DATA_VERSION=v2 R2M_DATA_ROOT=<data root>
python physics/score_r3_extra.py check     --source SUB/id_test --split id_test --out check.json
python physics/score_r3_extra.py crps      --source SUB/id_test --split id_test --out OUT
python physics/score_r3_extra.py occ       --source SUB/id_test --split id_test --out OUT
python physics/score_r3_extra.py crpsblk   --source SUB/id_test --split id_test --out OUT
python physics/score_r3_extra.py summarize --out OUT --json-out summary.json
```

The FC columns (`fc`) and the FC item lists (`lists`) need the ray-tracing scene code, which is not in this package.

## Caches, training and sampling

Build every cache with the scripts of this package into a new directory. Do not reuse a cache that other code left behind:
the readers check only the data version (v1 or v2), not the cache's version string, so an old cache would be read silently.
`training/build_cache_v2.py` and `training/fwd_v2_data.py` also read the S5x radio-map traces under `<root>/sim_v2/`.
They skip every trace plan whose full path contains the word `smoke` (a filter for our own test runs), so do not place
`<root>` under a directory whose path contains `smoke`: the builders would then stop with "kept tiles have no S5x trace".
The route parameters of the paper's runs differ from the script defaults; pass them explicitly:

```
python training/build_cache_v2.py --index ../data/v2_freeze/FREEZE_INDEX.jsonl --out NEW_CACHE_DIR \
    --pool 16 --given 4 --draw-min 1 --draw-max 8 --draws 64 --draw-seed 20261012
python training/fwd_v2_data.py cache --index ../data/v2_freeze/FREEZE_INDEX.jsonl --out NEW_FWD_DIR
python training/fwd_v2_data.py pack  --index ../data/v2_freeze/FREEZE_INDEX.jsonl --out NEW_PACK_DIR --split model_selection
```

The configurations written by `t12_edit.py config` default to cache paths under `/tmp/` (`/tmp/r2m_cache/...`, `/tmp/r2m_fwd/...`);
point them to your new directories. The usage lines at the top of `training/t12_edit.py`, `training/t12_edit_cont.py` and
`training/t12_edit_test.py` list the training and sampling commands. The training settings are in the paper appendix.

## What we checked

All checks but the last two ran on CPU, from this package alone, against the original code and the registered files:

- On one submission of our model (`id_test`, 1,520 tiles, 16 draws per tile), `crps`, `occ`, `crpsblk`, `check` and
  `summarize` give outputs bit-identical to those of the original code. The only exception is the `code_sha256` field of
  `check` and `summarize`, which records the hashes of the scorer files.
- While scoring, the commands open no file of our original code tree; from it they read only the submission and the
  benchmark data.
- The scorers, the method scripts and the cache builders import from this package alone; a planted copy of an original file
  on the path is detected.
- The self-tests of `training/t12_edit_cont.py`, `training/t12_edit_abl.py` and `physics/fc_eval_r3.py` pass.
- We rebuilt the `model_selection` split with `training/build_cache_v2.py` and `training/fwd_v2_data.py pack` and compared it
  with the copies we recorded for the paper's runs: the four arrays of the inverse cache have the sha256 recorded in the cache
  metadata, and the two forward packs are byte-identical.
- Sampling end to end: on one GPU node, the code of this package redrew the first four `id_test` tiles with Qwen-Image-2.1
  (the revision above) and the paper's LoRA (16 draws each, the paper's seeds, 50 sampling steps). The outputs are
  bit-identical to the predictions behind the paper's numbers, and the packaged scorer reproduces their stored per-tile
  CRPS exactly.
- We also ran one step of continued training with `training/t12_edit_cont.py` on 8 GPUs; the loss was finite and a
  checkpoint was written.

Not checked: training end to end beyond one step (this needs GPUs, the base model and the caches), a rebuild of the
`train` split of the inverse cache, and the forward training cache (`training/fwd_v2_data.py cache`).

## Notes on reading the code

- Comments refer to internal specification documents by description (for example "the FC evaluation specification,
  section 4"). Seven strings in the code name such a document, and some are written into the outputs. These documents
  hold the rules we registered before each run and are not in this package. Only `training/t12_g0.py run` opens one (to
  record its sha256); the final method does not call it.
- Two scorers refuse to run when a file they lock has another sha256: `physics/score_r3_extra.py` locks
  `physics/fc_score_r3.py` and `physics/fc_eval_r3.py`, and `physics/score_r3_more.py` locks `physics/score_r3_extra.py` and
  `physics/fc_score_r3.py`. The lock values are the sha256 of the files in this package: `physics/fc_score_r3.py` `4cb6000dcc86`, `physics/fc_eval_r3.py`
  `f3ecd766db40`, `physics/score_r3_extra.py` `7bb142da28a3`.
  If you edit a locked file, update the value in the file that locks it.
- `environment_info()` and `git_state()` in `training/common.py` never raise. Without `nvidia-smi` the driver is recorded as
  `None`; outside a git repository the commit is `None`; without `git` an `error` field is recorded.
- `code_hashes()` and `snapshot_code()` in `training/common.py` read an earlier backbone file that is not in this package and raise
  `FileNotFoundError`. Only the `Trainer` of `training/train.py` calls them; the final method does not.
- Some functions import modules that are not in this package (the ray-tracing scene code, baseline code). The commands above never
  reach them: they run only for `fc` and `lists`, in `training/train.py`'s `Trainer`, or with options the final method does not use.

## Release-only changes

This package differs from the code that produced the paper's numbers in the points below; 28 of the 29 Python files
are changed, and the 4 data files are byte-identical to the run version. The numbers in the paper were produced with the
code before these changes. The checks above were run on this package.

1. **Names.** Some identifiers, schema strings and directory names were renamed.
2. **Paths.** Absolute paths on our machines were replaced: the data root is read from `R2M_DATA_ROOT`, the project root of
   `physics/gate2_sim.py` from `R2M_ROOT`, and the other paths are relative to the package.
3. **Unused imports.** 7 top-level import lines of baseline code were removed from `training/final_eval.py`,
   `training/train.py` and `training/forward_v1resim.py`; the names they imported are used only on baseline paths.
4. **Lock values.** The 4 lock values of the scorers were set to the sha256 of the files in this package (see above), and
   `fc_score_r3.code_sha()` no longer hashes a smoke-test module that is not in this package.
5. **Comments.** Internal names, ledger references and machine paths were removed from comments and docstrings.

## Citation

If you find this work useful, please cite:

```bibtex
@article{li2026radio2map,
  title   = {Radio2Map: Reading 3D Cities from Sparse Radio Measurements with an Image Editor},
  author  = {Li, Xin and Zhu, Yiyang and Yuen, Chau},
  journal = {arXiv preprint arXiv:2612.03464},
  year    = {2026}
}
```

## License

Our code is released under the Apache License 2.0 (`LICENSE`). Third-party material and the terms of the data files are listed
in `NOTICE`.
