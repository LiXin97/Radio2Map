"""T12 continued training of the v2 main runs (T12 continuation specification, C / D).

Imports the locked t12_edit.py and never changes it. A config with a 'continue' block (written by `config`) differs
from its source main-run config only in: run_dir (new root runs/t12_edit_r3_cont/), optim.total_updates (source +
'updates'), the 'continue' block, and for arm D the batch mix (forward 64 / inverse 32, global batch unchanged 96).
What the block changes, and nothing else:
  * init (fresh run dir only, i.e. no latest.pt): live LoRA weights AND the EMA <- the source's selected EMA
    (ema_step_0160000.pt, sha256 checked; its step and config_sha256 must be the source's); step <- from_step (160000),
    so lr / EMA decay / noise seed / D4 draw / epoch samplers continue from the absolute step; AdamW is NEW (same
    hyper-parameters, moments not restored); best <- the source's best_selection_<dir>.json (both must be step 160000
    with that EMA's sha), the EMA file is copied to <run_dir>/checkpoints/ema_step_0160000.pt and both
    best_selection_<dir>.json are written there, so the selection candidates are the 160000 start plus every new
    round (168000, 176000, ..., total; t12_edit selection rule unchanged);
  * lr: linear warmup over 'warmup_updates' (2000) from 0 to 'peak_lr' (3e-5), then cosine to 'min_lr' (1e-6) at
    total_updates (240000), as a function of the absolute step (t12_edit.lr_at is replaced for such configs only;
    any config without the block gets train.lr_at itself).
A run dir with a latest.pt resumes through t12_edit as always (its config sha is the continue config's).

  t12_edit_cont.py config --arm C|D --source configs/t12_edit/v2main/s42.json --out configs/t12_edit/v2cont/C_s42.json
  t12_edit_cont.py latents | loadcheck ...                      # t12_edit's own commands, unchanged
  t12_edit_cont.py train --config CFG --run-dir RD --init-ema LOCAL_COPY_OF_ema_step_0160000.pt [t12_edit train options]
  t12_edit_cont.py selftest                                     # CPU, no data, no model
  t12_edit_cont.py decide --c RUN_DIR_C_s42 --d RUN_DIR_D_s42   # pre-registered C / D rule, prints the verdict only
Every v2 process needs R2M_DATA_VERSION=v2 in the environment before start (t12_edit.check_data_env).
"""
import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t12_edit as E  # noqa: E402  (locked; imported only)
from common import config_sha256, sha256_file, write_json  # noqa: E402

CODE = HERE.parent
SPEC = CODE / 'reports' / 't12' / 'T12_CONTINUE_SPEC_2026-10-16.md'
FROM_STEP, UPDATES, WARMUP, PEAK_LR, MIN_LR = 160000, 80000, 2000, 3e-5, 1e-6
MIX_D = {'forward': 64, 'inverse': 32}
FWD_GAIN, INV_SLACK = 0.97, 1.01          # decide: D iff fwd_D <= 0.97 fwd_C and inv_D <= 1.01 inv_C
_ORIG_LR = E.lr_at


def cont_lr(step, cfg):
    c = cfg['continue']
    s = step - c['from_step']
    w = c['warmup_updates']
    if s < w:
        return c['peak_lr'] * (s + 1) / w
    frac = (s - w) / max(1, cfg['optim']['total_updates'] - c['from_step'] - w)
    return c['min_lr'] + 0.5 * (c['peak_lr'] - c['min_lr']) * (1 + math.cos(math.pi * min(1.0, frac)))


def lr_at(step, cfg):
    return cont_lr(step, cfg) if 'continue' in cfg else _ORIG_LR(step, cfg)


E.lr_at = lr_at          # t12_edit.EditTrainer.train_step looks lr_at up in its module at call time


def init_from_source(params, ema, cfg, init_path, run_dir, device, write_files):
    """params: [(name, tensor)], ema: [tensor] (EditTrainer.params / .ema). Returns (step, best)."""
    c = cfg['continue']
    if sha256_file(init_path) != c['init_ema_sha256']:
        raise RuntimeError(f'{init_path}: sha256 != continue.init_ema_sha256')
    ck = torch.load(init_path, map_location=device, weights_only=False)
    if int(ck['step']) != c['from_step'] or ck.get('config_sha256') != c['source_config_sha256']:
        raise RuntimeError(f"{init_path}: step {ck['step']} / config {ck.get('config_sha256')} != the source's")
    names = [n for n, _ in params]
    if sorted(names) != sorted(ck['ema']):
        raise RuntimeError(f'{init_path}: EMA tensors differ from the trainable parameters')
    with torch.no_grad():
        for (n, p), e in zip(params, ema):
            p.copy_(ck['ema'][n])
            e.copy_(ck['ema'][n])
    best = {}
    for d, spec in c['source_best'].items():
        if sha256_file(spec['path']) != spec['sha256']:
            raise RuntimeError(f"{spec['path']}: sha256 != continue.source_best.{d}.sha256")
        b = json.loads(Path(spec['path']).read_text())
        if int(b['step']) != c['from_step'] or b['ema_checkpoint_sha256'] != c['init_ema_sha256']:
            raise RuntimeError(f"{spec['path']}: best is not the step-{c['from_step']} EMA being continued")
        best[d] = b
    if write_files:
        ck_dir = Path(run_dir) / 'checkpoints'
        ck_dir.mkdir(parents=True, exist_ok=True)
        dst = ck_dir / f"ema_step_{c['from_step']:07d}.pt"
        tmp = dst.with_suffix('.pt.tmp')
        shutil.copyfile(init_path, tmp)
        tmp.replace(dst)
        if sha256_file(dst) != c['init_ema_sha256']:
            raise RuntimeError(f'{dst}: copy sha256 mismatch')
        for d, b in best.items():
            write_json(Path(run_dir) / f'best_selection_{d}.json', b)
        write_json(Path(run_dir) / 'continue_init.json', dict(
            from_step=c['from_step'], init_ema=c['init_ema'], init_ema_sha256=c['init_ema_sha256'],
            source_config=c['source_config'], source_config_sha256=c['source_config_sha256'],
            best={d: dict(step=b['step'], ema_checkpoint=b['ema_checkpoint']) for d, b in best.items()},
            optimizer='new AdamW (moments not restored)'))
    return c['from_step'], best


class ContTrainer(E.EditTrainer):
    def __init__(self, cfg, run_dir, init_ema, max_scenes=None):
        super().__init__(cfg, run_dir, max_scenes=max_scenes)
        if self.step == 0:                       # fresh run dir: no latest.pt was found by t12_edit
            if not init_ema:
                raise RuntimeError('fresh continue run needs --init-ema')
            self.step, self.best = init_from_source(self.params, self.ema, cfg, init_ema, run_dir, self.device,
                                                    write_files=self.node_main)
            if self.is_main:
                print(f"[continue] arm {cfg['continue']['arm']}: init from {cfg['continue']['init_ema']} at step "
                      f'{self.step}, new AdamW, lr warmup {cfg["continue"]["warmup_updates"]} -> '
                      f'{cfg["continue"]["peak_lr"]}, cosine to {cfg["continue"]["min_lr"]} at '
                      f"{cfg['optim']['total_updates']}", flush=True)
        elif self.step < cfg['continue']['from_step']:
            raise RuntimeError(f"resumed step {self.step} < from_step {cfg['continue']['from_step']}")


# ----------------------------------------------------------------------------- commands
def make_config(src_path, arm):
    src = json.loads(Path(src_path).read_text())
    if 'continue' in src or src['optim']['total_updates'] != FROM_STEP:
        raise ValueError(f'{src_path}: not a {FROM_STEP}-update main-run config')
    sd = Path(src['run_dir'])
    ema = sd / 'checkpoints' / f'ema_step_{FROM_STEP:07d}.pt'
    cfg = json.loads(json.dumps(src))
    tag = Path(src_path).stem
    cfg['run_dir'] = str(CODE / 'runs' / 't12_edit_r3_cont' / sd.parent.name / f'{arm}_{tag}')
    cfg['optim']['total_updates'] = FROM_STEP + UPDATES
    if arm == 'D':
        if sum(MIX_D.values()) != cfg['optim']['global_batch']:
            raise ValueError('D mix must keep the global batch')
        cfg['mix'] = dict(MIX_D)
    cfg['continue'] = dict(
        arm=arm, spec=str(SPEC), from_step=FROM_STEP, updates=UPDATES, warmup_updates=WARMUP, peak_lr=PEAK_LR,
        min_lr=MIN_LR, optimizer='new AdamW, same hyper-parameters, moments not restored',
        source_config=str(Path(src_path).resolve()), source_config_file_sha256=sha256_file(src_path),
        source_config_sha256=config_sha256(src), source_run_dir=str(sd),
        init_ema=str(ema), init_ema_sha256=sha256_file(ema),
        source_best={d: dict(path=str(sd / f'best_selection_{d}.json'),
                             sha256=sha256_file(sd / f'best_selection_{d}.json')) for d in src['directions']})
    for d, spec in cfg['continue']['source_best'].items():
        b = json.loads(Path(spec['path']).read_text())
        if int(b['step']) != FROM_STEP or b['ema_checkpoint_sha256'] != cfg['continue']['init_ema_sha256']:
            raise ValueError(f"{spec['path']}: selected step {b['step']} is not the {FROM_STEP} EMA")
    return cfg


def cmd_config(a):
    cfg = make_config(a.source, a.arm)
    write_json(Path(a.out), cfg)
    print(json.dumps(dict(out=a.out, config_sha256=config_sha256(cfg), run_dir=cfg['run_dir'],
                          file_sha256=sha256_file(a.out))))


def cmd_train(a):
    cfg = json.loads(Path(a.config).read_text())
    if 'continue' not in cfg:
        raise SystemExit('not a continue config')
    if a.log_every:
        cfg['log_every'] = a.log_every
    run_dir = Path(a.run_dir or cfg['run_dir'])
    tr = ContTrainer(cfg, run_dir, a.init_ema, max_scenes=a.max_scenes)
    tr.no_save, tr.select_at_end = a.no_save, a.select_at_end
    if tr.node_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        write_json(run_dir / 'config.json', cfg)
    tr.fit(a.max_steps)


def cmd_decide(a):
    """Pre-registered (spec section 'decision'): per direction the selected value of each run (best_selection_<dir>.json
    primary: forward rmse_out_union, inverse crps_block_mean_m at K 16, model_selection split); D iff
    fwd_D <= 0.97 fwd_C and inv_D <= 1.01 inv_C, else C. Both runs must be done at the same total. Verdict only."""
    v = {}
    for arm, rd in (('C', Path(a.c)), ('D', Path(a.d))):
        st = json.loads((rd / 'STATUS.json').read_text())
        cfg = json.loads((rd / 'config.json').read_text())
        if st.get('state') != 'done' or st.get('step') != cfg['optim']['total_updates'] or cfg['continue']['arm'] != arm:
            raise SystemExit(f'{rd}: not a finished arm-{arm} continue run (state {st.get("state")}, step {st.get("step")})')
        v[arm] = {d: json.loads((rd / f'best_selection_{d}.json').read_text())['primary'] for d in ('forward', 'inverse')}
    fwd_ok = v['D']['forward'] <= FWD_GAIN * v['C']['forward']
    inv_ok = v['D']['inverse'] <= INV_SLACK * v['C']['inverse']
    print(f"VERDICT {'D' if fwd_ok and inv_ok else 'C'} (forward >= 3 % better: {fwd_ok}; inverse within 1 %: {inv_ok})")


def cmd_selftest(a):
    ok = True

    def rep(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'} {name}", flush=True)
    src = dict(optim=dict(lr=1e-4, min_lr=1e-6, warmup_updates=0, total_updates=FROM_STEP, global_batch=96),
               mix=dict(forward=48, inverse=48), directions=['forward', 'inverse'], run_dir='/x/seed_42')
    rep('no continue block: lr_at == train.lr_at bit for bit (0..160000 every 997)',
        all(lr_at(s, src) == _ORIG_LR(s, src) for s in range(0, FROM_STEP + 1, 997)))
    cfg = json.loads(json.dumps(src))
    cfg['optim']['total_updates'] = FROM_STEP + UPDATES
    cfg['continue'] = dict(from_step=FROM_STEP, warmup_updates=WARMUP, peak_lr=PEAK_LR, min_lr=MIN_LR)
    rep('lr(160000) = peak / 2000', abs(lr_at(FROM_STEP, cfg) - PEAK_LR / WARMUP) < 1e-18)
    rep('lr(161999) = peak, lr(162000) = peak', lr_at(FROM_STEP + WARMUP - 1, cfg) == PEAK_LR
        and abs(lr_at(FROM_STEP + WARMUP, cfg) - PEAK_LR) < 1e-18)
    rep('lr(201000) = (peak + min) / 2', abs(lr_at(FROM_STEP + WARMUP + 39000, cfg) - (PEAK_LR + MIN_LR) / 2) < 1e-15)
    rep('lr(240000) = min_lr, lr monotone after warmup',
        abs(lr_at(FROM_STEP + UPDATES, cfg) - MIN_LR) < 1e-18
        and all(lr_at(s, cfg) >= lr_at(s + 500, cfg) for s in range(FROM_STEP + WARMUP, FROM_STEP + UPDATES, 500)))
    rep('t12_edit.lr_at is the wrapper', E.lr_at is lr_at)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        names = ['a.lora_A', 'a.lora_B', 'b.lora_A']
        ema_src = {n: torch.randn(3, 4) for n in names}
        src_sha = config_sha256(src)
        torch.save(dict(schema='x', step=FROM_STEP, config_sha256=src_sha, ema=ema_src), td / 'ema.pt')
        esha = sha256_file(td / 'ema.pt')
        sb = {}
        for d in ('forward', 'inverse'):
            write_json(td / f'best_{d}.json', dict(step=FROM_STEP, primary=1.0, ema_checkpoint=
                       'checkpoints/ema_step_0160000.pt', ema_checkpoint_sha256=esha))
            sb[d] = dict(path=str(td / f'best_{d}.json'), sha256=sha256_file(td / f'best_{d}.json'))
        cfg['continue'].update(arm='C', init_ema=str(td / 'ema.pt'), init_ema_sha256=esha, source_config_sha256=src_sha,
                               source_config='src.json', source_best=sb)
        params = [(n, torch.zeros(3, 4)) for n in names]
        ema = [torch.zeros(3, 4) for _ in names]
        step, best = init_from_source(params, ema, cfg, td / 'ema.pt', td / 'run', 'cpu', write_files=True)
        rep('init: step = 160000, live weights and EMA = source EMA',
            step == FROM_STEP and all(torch.equal(p, ema_src[n]) and torch.equal(e, ema_src[n])
                                      for (n, p), e in zip(params, ema)))
        rep('init: best = source best for both directions, files written, EMA copy sha equal',
            set(best) == {'forward', 'inverse'} and all(b['step'] == FROM_STEP for b in best.values())
            and all((td / 'run' / f'best_selection_{d}.json').exists() for d in best)
            and sha256_file(td / 'run' / 'checkpoints' / 'ema_step_0160000.pt') == esha)
        bad = json.loads(json.dumps(cfg))
        bad['continue']['source_config_sha256'] = '0' * 64
        try:
            init_from_source(params, ema, bad, td / 'ema.pt', td / 'r2', 'cpu', write_files=False)
            rep('init refuses a source EMA of another config', False)
        except RuntimeError:
            rep('init refuses a source EMA of another config', True)
        bad = json.loads(json.dumps(cfg))
        bad['continue']['init_ema_sha256'] = '0' * 64
        try:
            init_from_source(params, ema, bad, td / 'ema.pt', td / 'r3', 'cpu', write_files=False)
            rep('init refuses an EMA file with another sha256', False)
        except RuntimeError:
            rep('init refuses an EMA file with another sha256', True)
        rep('continue config sha != source config sha (t12_edit.load refuses the source latest.pt)',
            config_sha256(cfg) != src_sha)
        d = json.loads(json.dumps(cfg))
        d['mix'] = dict(MIX_D)
        rep('D mix: 64 + 32 = global batch 96, both divisible by 16 ranks',
            sum(d['mix'].values()) == 96 and all(v % 16 == 0 for v in d['mix'].values()))
        for arm, f, i in (('C', 5.0, 3.0), ('D', 4.85, 3.03)):
            rd = td / arm
            rd.mkdir()
            c = json.loads(json.dumps(cfg))
            c['continue']['arm'] = arm
            write_json(rd / 'config.json', c)
            write_json(rd / 'STATUS.json', dict(state='done', step=FROM_STEP + UPDATES))
            write_json(rd / 'best_selection_forward.json', dict(primary=f))
            write_json(rd / 'best_selection_inverse.json', dict(primary=i))
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cmd_decide(argparse.Namespace(c=str(td / 'C'), d=str(td / 'D')))
        rep('decide: fwd 3 % better and inv +1 % -> D', buf.getvalue().startswith('VERDICT D'))
        write_json(td / 'D' / 'best_selection_inverse.json', dict(primary=3.031))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cmd_decide(argparse.Namespace(c=str(td / 'C'), d=str(td / 'D')))
        rep('decide: inv +1.03 % -> C', buf.getvalue().startswith('VERDICT C'))
    print(f"{'PASS' if ok else 'FAIL'} t12_edit_cont selftest overall", flush=True)
    return ok


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ('latents', 'loadcheck'):
        return E.main()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('config')
    p.add_argument('--arm', required=True, choices=['C', 'D'])
    p.add_argument('--source', required=True)
    p.add_argument('--out', required=True)
    p = sub.add_parser('train')
    p.add_argument('--config', required=True)
    p.add_argument('--run-dir')
    p.add_argument('--init-ema', help='node-local copy of continue.init_ema (sha256 checked); needed for a fresh run dir')
    p.add_argument('--max-steps', type=int)
    p.add_argument('--max-scenes', type=int)
    p.add_argument('--log-every', type=int)
    p.add_argument('--no-save', action='store_true')
    p.add_argument('--select-at-end', action='store_true')
    p = sub.add_parser('decide')
    p.add_argument('--c', required=True)
    p.add_argument('--d', required=True)
    sub.add_parser('selftest')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if cmd_selftest(a) else 1)
    dict(config=cmd_config, train=cmd_train, decide=cmd_decide)[a.cmd](a)


if __name__ == '__main__':
    main()
