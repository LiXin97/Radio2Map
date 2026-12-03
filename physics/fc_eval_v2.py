"""FC evaluation on v2 routes r3 (amendment 1 of the locked
FC evaluation specification). The locked physics/fc_eval.py is imported, not modified: simulation (to_int_m,
SETTING / SPT, FC_SEED, gate-2 scene), clipping, MIN_POINTS, aggregate / bootstrap all come from it. New here:

  fc_values_sets(sim_db, P, sets)  fc_eval.fc_values over any named point sets {name: bool [256,256]} (same nf / union /
                                   all point rules, floor F1, floor fraction; columns fc_<name>_<var>, floor_*_<name>)
  r3_regions(h_true, drive_masks, held, given=4) -> {heldout: heldout_street_g<given>, full: outdoor (true heights == 0),
                                   heldout10: heldout_buf10_g<given> (when delivered), given: OR of drives 0..given-1}
                                   (16-drive pool, 4 given, test = drives 0-3; the density curve 1 / 2 / 4 drives
                                   is scored on heldout_street_g4 = the main region)
  regress                          regression check (amendment section 6): fc_values_sets with the old route sets equals
                                   fc_eval.fc_values bit for bit on v1 re-simulation rows

usage (CPU): python3.12 -s physics/fc_eval_v2.py regress --out OUT.json [--n 40]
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



def fc_values_sets(sim_db, P, sets):
    """fc_eval.fc_values for named point sets (dict name -> bool mask); identical arithmetic."""
    s = np.clip(sim_db, F.g.FLOOR, F.g.CEIL)
    pf, sf = P <= F.g.FLOOR, s <= F.g.FLOOR
    out = {}
    for name, S in sets.items():
        for var, T in (('nf', S & ~pf), ('union', S & ~(pf & sf)), ('all', S)):
            n = int(T.sum())
            out[f'n_{name}_{var}'] = n
            out[f'fc_{name}_{var}'] = float(np.median(np.abs(s[T] - P[T]))) if n >= F.MIN_POINTS else None
        tp, fp, fn = int((S & pf & sf).sum()), int((S & ~pf & sf).sum()), int((S & pf & ~sf).sum())
        out[f'floor_f1_{name}'] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
        out[f'floor_frac_{name}'] = float(pf[S].mean()) if S.any() else None
    return out


def unpack(a):
    return np.unpackbits(np.asarray(a), axis=-1)[..., :F.g.N].astype(bool)


def r3_regions(h_true, drive_masks, held, given=4):
    """drive_masks: bool [>=given,256,256] (observation_mask of drive 0..); held: {array name: packed [256,32]}."""
    out = {'heldout': unpack(held[f'heldout_street_g{given}']), 'full': np.asarray(h_true) == 0}
    if f'heldout_buf10_g{given}' in held:
        out['heldout10'] = unpack(held[f'heldout_buf10_g{given}'])
    out['given'] = np.logical_or.reduce(drive_masks[:given])
    return out


def cmd_regress(a):
    keys = F.split_keys('id_test')[:a.n]
    ref = F.V1Resim()
    rng = np.random.default_rng(20261012)
    rows, bad = [], []
    for i, key in enumerate(keys):
        P = ref.get(key, F.COND_TX)['P']
        other = ref.get(keys[(i + len(keys) // 2) % len(keys)], F.COND_TX)['P']
        main, given = F.route_sets(key)
        for tag, sim in (('gt', P), ('noise', P + rng.normal(0, 3, P.shape)), ('swap', other), ('empty_floor', P * 0 - 130)):
            old = F.fc_values(sim, P, (main, given))
            new = fc_values_sets(sim, P, {'main': main, 'given': given})
            same = json.dumps(old, sort_keys=True) == json.dumps(new, sort_keys=True)
            rows.append(dict(key=key, sim=tag, identical=same))
            if not same:
                bad.append(dict(key=key, sim=tag, old=old, new=new))
    sha = {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ('fc_eval.py', 'fc_eval_v2.py')}
    rep = dict(spec='reports/FC_EVAL_SPEC_AMENDMENT_1_2026-10-12.md section 6', n_rows=len(rows),
               n_identical=sum(r['identical'] for r in rows), ok=not bad, mismatches=bad[:10], code_sha256=sha)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ('n_rows', 'n_identical', 'ok')}))
    sys.exit(0 if rep['ok'] else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    r = sp.add_parser('regress')
    r.add_argument('--out', required=True)
    r.add_argument('--n', type=int, default=40)
    a = ap.parse_args()
    {'regress': cmd_regress}[a.cmd](a)


if __name__ == '__main__':
    main()
