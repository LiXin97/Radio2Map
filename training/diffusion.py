"""Gaussian diffusion objective and samplers for the prospective runs.

Differences from an earlier implementation of this module (the historical code is
kept unchanged; `ddim_sample(..., convention='legacy')` reproduces it):

1. DDIM terminal step. The historical sampler used `t_prev = 0` both as the last
   real timestep and as the clean terminal (alpha_prev forced to 1 whenever
   t_prev == 0). The step into t=0 therefore already jumped to the clean x0
   estimate, and the final t=0 iteration then re-noised/denoised an already
   clean image: one wasted network call and the wrong boundary. Here the
   terminal is an explicit sentinel (-1, alpha_bar = 1); each of the `steps`
   timesteps costs exactly one network evaluation (NFE = steps).
2. Noise shape follows the model's output channels (1 for height, 2 for a
   joint [B,H] target) instead of a hard-coded single channel.
3. One explicit clip/eps convention ('clipped_x0'): x0 is predicted, clipped to
   `clip_range`, and eps is recomputed from the clipped x0, for both
   objectives. The historical code used the raw model eps for pred_noise and
   the eps from the *unclipped* x0 for pred_x0.
4. The time schedule stays a tensor; progress bars wrap a separate iterator.
5. Sampling noise comes from caller-provided generators, so selection/eval
   draws never touch the training RNG streams.
"""
import math

import torch
import torch.nn.functional as F

OBJECTIVES = ('pred_x0', 'pred_noise', 'pred_v')
DATA_SCALES = ('unit', 'symmetric')   # unit: model space = H in [0,1]; symmetric: model space = 2H-1 in [-1,1]
LOSSES = ('l1', 'l2')
CONVENTIONS = ('clipped_x0', 'model_eps', 'noclip', 'legacy')
# clipped_x0 : clip x0, recompute eps from the clipped x0 (diffusers use_clipped_model_output=True)
# model_eps  : clip x0 for the x0 term, direction uses the model's own eps (eps implied by the
#              unclipped x0 for pred_x0); diffusers' default; corrected terminal
# noclip     : no intermediate clipping; only the returned sample is clipped
# legacy     : historical sampler (model_eps + historical terminal handling)


def cosine_alphas_cumprod(timesteps, s=0.008):
    """Same construction as the historical cosine_beta_schedule (betas clipped at 0.999)."""
    x = torch.linspace(0, timesteps, timesteps + 1, dtype=torch.float64)
    ac = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    ac = ac / ac[0]
    betas = torch.clip(1 - (ac[1:] / ac[:-1]), 0, 0.999)
    return torch.cumprod(1.0 - betas, dim=0)


def ddim_timesteps(timesteps, steps, t_max=None):
    """Historical schedule: torch.linspace(T-1, 0, S) cast to long (kept for comparability).

    t_max < T-1 starts the reverse process at an earlier timestep (x_T noise is used as x_{t_max}).
    """
    return torch.linspace(timesteps - 1 if t_max is None else t_max, 0, steps, dtype=torch.long)


class Diffusion(torch.nn.Module):
    def __init__(self, timesteps=1000, objective='pred_x0', loss_type='l1', clip_range=(0.0, 1.0),
                 schedule='cosine', data_scale='unit', loss_weight_gamma=0.0):
        super().__init__()
        if objective not in OBJECTIVES or loss_type not in LOSSES or schedule != 'cosine' or data_scale not in DATA_SCALES:
            raise ValueError((objective, loss_type, schedule, data_scale))
        self.timesteps, self.objective, self.loss_type = timesteps, objective, loss_type
        self.data_scale = data_scale
        self.clip_range = tuple(float(v) for v in clip_range) if clip_range is not None else None
        ac = cosine_alphas_cumprod(timesteps)
        # float64 master copy; float32 used on device for training (matches the historical buffers)
        self.register_buffer('alphas_cumprod64', ac, persistent=False)
        self.register_buffer('sqrt_ac', ac.sqrt().float(), persistent=False)
        self.register_buffer('sqrt_1m_ac', (1 - ac).sqrt().float(), persistent=False)
        # Noise-level loss weight: w(t) = (1+SNR)^gamma / E_t[(1+SNR)^gamma], with
        # SNR = abar/(1-abar) and E over the training t distribution (uniform on 0..T-1); a fixed constant, not a
        # batch mean. In x0 space the v loss is (1+SNR)||x0_hat-x0||^2, so gamma=+1 on pred_x0 is v-equivalent and
        # gamma=-1 on pred_v is x0-equivalent. gamma=0 leaves the loss untouched (no multiply).
        self.loss_weight_gamma = float(loss_weight_gamma)
        w = (1.0 / (1 - ac)) ** self.loss_weight_gamma
        self.loss_weight_norm = float(w.mean())
        self.register_buffer('loss_w', (w / w.mean()).float(), persistent=False)

    def describe(self):
        return dict(timesteps=self.timesteps, schedule='cosine(s=0.008), betas clipped to 0.999',
                    objective=self.objective, loss_type=self.loss_type, clip_range=self.clip_range,
                    data_scale=self.data_scale, loss_weight_gamma=self.loss_weight_gamma,
                    loss_weight_norm=self.loss_weight_norm if self.loss_weight_gamma else None)

    def to_model(self, x):
        return 2 * x - 1 if self.data_scale == 'symmetric' else x

    def from_model(self, x):
        return (x + 1) / 2 if self.data_scale == 'symmetric' else x

    def q_sample(self, x0, t, noise):
        shape = (-1,) + (1,) * (x0.ndim - 1)
        return self.sqrt_ac[t].view(shape) * x0 + self.sqrt_1m_ac[t].view(shape) * noise

    def training_loss(self, model, x0, cond, t, noise):
        """Per-sample loss [B]; the model is called once on (x_t, t, cond)."""
        x0 = self.to_model(x0)
        x_t = self.q_sample(x0, t, noise)
        out = model(x_t, t, cond)
        if self.objective == 'pred_x0':
            target = x0
        elif self.objective == 'pred_noise':
            target = noise
        else:   # v = sqrt(abar) eps - sqrt(1-abar) x0  (well defined at abar = 0)
            shape = (-1,) + (1,) * (x0.ndim - 1)
            target = self.sqrt_ac[t].view(shape) * noise - self.sqrt_1m_ac[t].view(shape) * x0
        out = out.float()
        err = (out - target).abs() if self.loss_type == 'l1' else (out - target) ** 2
        if self.loss_weight_gamma:
            return err.flatten(1).mean(1) * self.loss_w[t]
        return err.flatten(1).mean(1)

    # ------------------------------------------------------------------ sampling
    def _x0_eps(self, out, x, a, convention):
        """Return (clipped x0, eps used for the DDIM direction)."""
        sa, s1a = a.sqrt(), (1 - a).sqrt()
        if self.objective == 'pred_x0':
            x0_raw = out
            eps_model = (x - sa * x0_raw) / s1a
        elif self.objective == 'pred_noise':
            eps_model = out
            x0_raw = (x - s1a * out) / sa
        else:   # pred_v
            x0_raw = sa * x - s1a * out
            eps_model = s1a * x + sa * out
        if convention == 'noclip' or self.clip_range is None:
            return x0_raw, eps_model
        x0 = x0_raw.clamp(*self.clip_range)
        if convention == 'clipped_x0':
            eps = (x - sa * x0) / s1a
        else:  # model_eps / legacy: eps from the model / unclipped x0
            eps = eps_model
        return x0, eps

    @torch.no_grad()
    def ddim_sample(self, model, cond, noise, steps=50, eta=0.0, convention='clipped_x0', generator=None,
                    progress=False, out_dtype=torch.float32, t_max=None):
        """DDIM from x_T = noise [B,C,H,W]. Returns (x0 samples, info dict).

        convention='clipped_x0' is the corrected sampler; 'legacy' reproduces the
        historical DDIMSampler (terminal handling and eps convention) for
        comparison only. Arithmetic of the update is in float64 per step.
        """
        if convention not in CONVENTIONS:
            raise ValueError(convention)
        ts = ddim_timesteps(self.timesteps, steps, t_max).tolist()
        ac = self.alphas_cumprod64
        x = noise.to(torch.float64)
        if t_max is not None:     # start from the marginal scale of x_{t_max} (unit variance up to 1-abar)
            x = x * torch.sqrt(1 - ac[ts[0]])
        b = x.shape[0]
        nfe = 0
        order = range(len(ts))
        if progress:
            from tqdm import tqdm
            order = tqdm(order, total=len(ts))
        for i in order:
            t = ts[i]
            if convention == 'legacy':
                t_prev = ts[i + 1] if i + 1 < len(ts) else 0
                a_prev = ac[t_prev] if t_prev > 0 else torch.ones((), dtype=torch.float64, device=ac.device)
            else:
                t_prev = ts[i + 1] if i + 1 < len(ts) else -1
                a_prev = ac[t_prev] if t_prev >= 0 else torch.ones((), dtype=torch.float64, device=ac.device)
            a = ac[t]
            t_tensor = torch.full((b,), t, device=x.device, dtype=torch.long)
            out = model(x.to(out_dtype), t_tensor, cond).to(torch.float64)
            nfe += 1
            x0, eps = self._x0_eps(out, x, a, convention)
            sigma = eta * torch.sqrt((1 - a_prev) / (1 - a) * (1 - a / a_prev))
            direction = torch.sqrt(torch.clamp(1 - a_prev - sigma ** 2, min=0.0)) * eps
            x = a_prev.sqrt() * x0 + direction
            if eta > 0 and float(sigma) > 0:
                z = torch.randn(x.shape, generator=generator, device=x.device, dtype=torch.float32)
                x = x + sigma * z.to(torch.float64)
        if convention == 'noclip' and self.clip_range is not None:
            x = x.clamp(*self.clip_range)
        x = self.from_model(x)
        info = dict(sampler='ddim', steps=steps, eta=float(eta), convention=convention, nfe=nfe, t_max=ts[0],
                    timesteps=ts, terminal='explicit sentinel -1 (alpha_bar=1)' if convention != 'legacy'
                    else 'legacy: t_prev==0 treated as clean terminal',
                    clip_range=self.clip_range)
        return x.float(), info

    @torch.no_grad()
    def ddpm_sample(self, model, cond, noise, generator=None):
        """Ancestral DDPM with the posterior q(x_{t-1}|x_t,x0) and clipped x0; NFE = T."""
        ac = self.alphas_cumprod64
        ac_prev = torch.cat([torch.ones(1, dtype=ac.dtype, device=ac.device), ac[:-1]])
        betas = 1 - ac / ac_prev
        x = noise.to(torch.float64)
        b = x.shape[0]
        for t in range(self.timesteps - 1, -1, -1):
            out = model(x.float(), torch.full((b,), t, device=x.device, dtype=torch.long), cond).to(torch.float64)
            x0, _ = self._x0_eps(out, x, ac[t], 'clipped_x0')
            c1 = betas[t] * ac_prev[t].sqrt() / (1 - ac[t])
            c2 = (1 - ac_prev[t]) * (1 - betas[t]).sqrt() / (1 - ac[t])
            mean = c1 * x0 + c2 * x
            if t > 0:
                var = betas[t] * (1 - ac_prev[t]) / (1 - ac[t])
                z = torch.randn(x.shape, generator=generator, device=x.device, dtype=torch.float32).to(torch.float64)
                x = mean + var.sqrt() * z
            else:
                x = mean
        return self.from_model(x).float(), dict(sampler='ddpm', steps=self.timesteps, nfe=self.timesteps, eta=1.0,
                               convention='clipped_x0', clip_range=self.clip_range)


def sample_noise(shape, seeds, device):
    """Initial noise, one generator per row: row i uses seed seeds[i] (reproducible per draw)."""
    out = torch.empty(shape, device=device)
    for i, s in enumerate(seeds):
        g = torch.Generator(device=device)
        g.manual_seed(int(s))
        out[i] = torch.randn(shape[1:], generator=g, device=device)
    return out
