"""Loader for the benchmark text-prompt template artifacts/prompt_template_<data version>.txt (benchmark definition).

Shared by GPT Image 2 and the base-model LoRA rows, so
every text-conditioned model sees the same wording.

  from prompt_template import render
  render('inverse_power_zeroshot', coverage=pct(M), n_tx=1, h_max=100)               # turbo (default)
  render('inverse_power_zeroshot', encoding='h5', coverage=..., n_tx=1, legend_hex=hexs(palette))
  render('forward_zeroshot', legend_hex=..., tx_row=196, tx_col=53, tx_height=25, tx_type='macro', tx_marker='<colour name>')
  render(['inverse_task', 'known_city', ...], ...)          # explicit section list
"""
from pathlib import Path

import numpy as np

ART = Path(__file__).resolve().parent.parent / 'artifacts'

# named prompt = ordered sections; 'known_city' is appended only in the separate known-city setting
SETS = {
    'inverse_power_zeroshot': ['inverse_task', 'inverse_layout_zeroshot', 'inverse_measure_power', 'inverse_output'],
    'inverse_power_fewshot': ['inverse_task', 'inverse_layout_fewshot', 'inverse_measure_power', 'inverse_output'],
    'inverse_posonly_zeroshot': ['inverse_task', 'inverse_layout_zeroshot', 'inverse_measure_posonly', 'inverse_output'],
    'forward_zeroshot': ['forward_task', 'forward_layout_zeroshot', 'forward_input', 'forward_output'],
    'forward_fewshot': ['forward_task', 'forward_layout_fewshot', 'forward_input', 'forward_output'],
    'lora_inverse': ['lora_inverse'],
    'lora_inverse_posonly': ['lora_inverse_posonly'],
    'lora_forward': ['lora_forward'],
}


def load(version='v1'):
    """-> {section: text}; '#' lines are comments, a section's lines are joined with single spaces."""
    sec, cur = {}, None
    for line in (ART / f'prompt_template_{version}.txt').read_text().splitlines():
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        if s.startswith('[') and s.endswith(']'):
            cur = s[1:-1]
            sec[cur] = []
        else:
            sec[cur].append(s)
    return {k: ' '.join(v) for k, v in sec.items()}


def render(name, version='v1', known_city=False, encoding='turbo', **kw):
    """encoding 'turbo' (benchmark interface, G0 H2; revision 1) swaps each section that has a *_turbo variant;
    'h5' keeps the floor-palette sections (smoke control only)."""
    parts = SETS[name] if isinstance(name, str) else list(name)
    if known_city:
        parts = [*parts, 'known_city']
    t = load(version)
    if encoding == 'turbo':
        parts = [f'{p}_turbo' if f'{p}_turbo' in t else p for p in parts]
    elif encoding != 'h5':
        raise ValueError(encoding)
    return ' '.join(t[p].format(**kw) for p in parts)


def coverage_pct(mask):
    """Measured share of pixels from the condition mask, rounded to 1 %."""
    return int(round(float(np.asarray(mask, bool).mean()) * 100))


def legend_hex(palette):
    return ', '.join(f'#{"".join(f"{int(round(c * 255)):02X}" for c in palette[n])}='
                     + ('ground' if n == 0 else f'{n}F') for n in range(len(palette)))


def turbo_anchors(lut, lo, hi, unit, n=5, scale='linear'):
    """'#30123B = 0 m, ... ' : hex colours of the locked LUT at n evenly spaced colour positions f (prompt {*_anchors}).
    scale 'linear': labelled lo + f (hi - lo) (v1 text); 'sqrt' (v2 heights, G0 amendment 3 S255: colour position =
    sqrt(h / hi)): labelled lo + f^2 (hi - lo), rounded to 0.1 (0, 15.9, 63.8, 143.4, 255 m for 0..255)."""
    if scale not in ('linear', 'sqrt'):
        raise ValueError(scale)
    out = []
    for f in np.linspace(0, 1, n):
        c = lut[int(round(f * (len(lut) - 1)))]
        if scale == 'linear':
            v = lo + f * (hi - lo)
            lab = f'{v:g}'
        else:
            v = lo + f ** 2 * (hi - lo)
            lab = f'{round(v, 1):g}'
        out.append('#' + ''.join(f'{int(round(x * 255)):02X}' for x in c) + f' = {lab} {unit}')
    return ', '.join(out)
