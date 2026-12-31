"""Differentiable PyTorch 4-stem DJ mixer & Multi-Resolution STFT Loss for real Mixtape learning."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .curves import CURVE_KEYS, N_CURVE_POINTS, vector_to_curves
from .stems import get_compute_device

STEM_KEYS: tuple[str, ...] = ("drums", "bass", "other", "vocals")


def _soft_fft_highpass(x: torch.Tensor, sr: int, cutoff_hz: float, order: float = 2.0) -> torch.Tensor:
    """Zero-phase differentiable frequency-domain Butterworth high-pass filter."""
    n = x.shape[-1]
    X = torch.fft.rfft(x, dim=-1)
    freqs = torch.fft.rfftfreq(n, d=1.0 / float(sr), device=x.device, dtype=x.dtype)
    ratio = torch.clamp(cutoff_hz / torch.clamp(freqs, min=1e-3), max=1e4)
    gain = 1.0 / torch.sqrt(1.0 + torch.pow(ratio, 2.0 * order))
    return torch.fft.irfft(X * gain, n=n, dim=-1)


class DifferentiableStemMixer(nn.Module):
    """Fully differentiable GPU-accelerated DJ stem mixer.

    Inputs:
      stems_a, stems_b: [B, 4, 2, N] ordered (drums, bass, other, vocals)
      curves          : [B, 10, T] in [0, 1] ordered CURVE_KEYS
                        (a_drums, a_bass, a_other, a_vocals,
                         b_drums, b_bass, b_other, b_vocals, a_hpf, a_echo)
    Returns:
      mixed           : [B, 2, N]
    """

    def __init__(self, sr: int = 44100, bpm: float = 124.0):
        super().__init__()
        self.sr = int(sr)
        self.bpm = float(max(bpm, 30.0))

    def forward(
        self,
        stems_a: torch.Tensor,
        stems_b: torch.Tensor,
        curves: torch.Tensor,
        bpm: float | None = None,
    ) -> torch.Tensor:
        n = stems_a.shape[-1]
        use_bpm = float(bpm or self.bpm)
        # Upsample [B, 10, T] -> [B, 10, N]
        env = F.interpolate(curves, size=n, mode="linear", align_corners=True)

        a_dr_c = env[:, 0:1, :]
        a_ba_c = env[:, 1:2, :]
        a_ot_c = env[:, 2:3, :]
        a_vo_c = env[:, 3:4, :]
        b_dr_c = env[:, 4:5, :]
        b_ba_c = env[:, 5:6, :]
        b_ot_c = env[:, 6:7, :]
        b_vo_c = env[:, 7:8, :]
        a_hpf_c = env[:, 8:9, :]
        a_echo_c = env[:, 9:10, :]

        # Differentiable HPF wet/dry blend on A drums & A other
        a_dr = stems_a[:, 0]
        a_ba = stems_a[:, 1]
        a_ot = stems_a[:, 2]
        a_vo = stems_a[:, 3]

        a_dr_hp = _soft_fft_highpass(a_dr, self.sr, 220.0)
        a_ot_hp = _soft_fft_highpass(a_ot, self.sr, 950.0)
        a_dr_mix = a_dr * (1.0 - a_hpf_c) + a_dr_hp * a_hpf_c
        a_ot_mix = a_ot * (1.0 - 0.8 * a_hpf_c) + a_ot_hp * (0.8 * a_hpf_c)

        # Differentiable beat-synced 3-tap Echo Out on A other & A vocals
        delay_samp = max(1, min(n // 2, int(round(0.75 * (60.0 / use_bpm) * self.sr))))
        echo_src = a_ot_mix * a_ot_c + a_vo * a_vo_c
        echo_wet = torch.zeros_like(echo_src)
        for tap, amp in ((1, 0.48), (2, 0.25), (3, 0.13)):
            shift = tap * delay_samp
            if shift < n:
                echo_wet[:, :, shift:] = echo_wet[:, :, shift:] + echo_src[:, :, : n - shift] * amp

        mix_a = (
            a_dr_mix * a_dr_c
            + a_ba * a_ba_c
            + a_ot_mix * a_ot_c
            + a_vo * a_vo_c
            + echo_wet * a_echo_c
        )

        # Differentiable auto-HPF on incoming B drums while B bass is still low
        b_dr = stems_b[:, 0]
        b_ba = stems_b[:, 1]
        b_ot = stems_b[:, 2]
        b_vo = stems_b[:, 3]

        b_dr_hp = _soft_fft_highpass(b_dr, self.sr, 180.0)
        b_full_mask = torch.clamp((b_ba_c - 0.15) / 0.35, 0.0, 1.0)
        b_dr_mix = b_dr_hp * (1.0 - b_full_mask) + b_dr * b_full_mask

        mix_b = (
            b_dr_mix * b_dr_c
            + b_ba * b_ba_c
            + b_ot * b_ot_c
            + b_vo * b_vo_c
        )

        summed = mix_a + mix_b
        return torch.tanh(summed / 0.95) * 0.95


class MultiResolutionSTFTLoss(nn.Module):
    """Perceptual spectral convergence + log-magnitude L1 loss across multiple FFT scales."""

    def __init__(self, fft_sizes: tuple[int, ...] = (512, 1024, 2048)):
        super().__init__()
        self.fft_sizes = fft_sizes

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Collapse stereo -> [B*2, N] for fast batched STFT
        p = pred.reshape(-1, pred.shape[-1])
        t = target.reshape(-1, target.shape[-1])
        total = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

        for n_fft in self.fft_sizes:
            if p.shape[-1] < n_fft:
                continue
            hop = n_fft // 4
            win = torch.hann_window(n_fft, device=pred.device, dtype=pred.dtype)
            sp = torch.stft(p, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
            st = torch.stft(t, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
            sc = torch.norm(st - sp, p="fro", dim=(-2, -1)) / (torch.norm(st, p="fro", dim=(-2, -1)) + 1e-6)
            mag = F.l1_loss(torch.log(sp + 1e-5), torch.log(st + 1e-5))
            total = total + sc.mean() + mag

        return total / max(1, len(self.fft_sizes))


def fit_curves_to_target_mix(
    stems_a: dict[str, np.ndarray],
    stems_b: dict[str, np.ndarray],
    target_mix: np.ndarray,
    sr: int = 44100,
    bpm_a: float = 124.0,
    n_steps: int = 32,
    iters: int = 220,
    lr: float = 0.08,
    tv_weight: float = 0.08,
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Reverse-engineer the 10 DJ mixer curves from (stems_a, stems_b, target_mix) via STFT gradients."""
    t0 = time.perf_counter()
    device = get_compute_device()

    n = min(target_mix.shape[-1], *(stems_a[k].shape[-1] for k in STEM_KEYS), *(stems_b[k].shape[-1] for k in STEM_KEYS))
    sa = np.stack([stems_a[k][:, :n] for k in STEM_KEYS], axis=0).astype(np.float32)
    sb = np.stack([stems_b[k][:, :n] for k in STEM_KEYS], axis=0).astype(np.float32)
    tgt = np.asarray(target_mix[:, :n], dtype=np.float32)

    sa_t = torch.from_numpy(sa).unsqueeze(0).to(device)
    sb_t = torch.from_numpy(sb).unsqueeze(0).to(device)
    tgt_t = torch.from_numpy(tgt).unsqueeze(0).to(device)

    mixer = DifferentiableStemMixer(sr=sr, bpm=bpm_a).to(device)
    stft_loss_fn = MultiResolutionSTFTLoss().to(device)

    # Optimize logits -> sigmoid for smooth bounded [0, 1] curves
    logits = nn.Parameter(torch.zeros((1, len(CURVE_KEYS), n_steps), device=device, dtype=torch.float32))
    opt = torch.optim.Adam([logits], lr=lr)

    loss_start = 0.0
    loss_end = 0.0
    for step in range(int(iters)):
        opt.zero_grad(set_to_none=True)
        curves = torch.sigmoid(logits)
        pred_mix = mixer(sa_t, sb_t, curves, bpm=bpm_a)
        audio_loss = stft_loss_fn(pred_mix, tgt_t)
        # Smoothness regularizer keeps recovered curves human-like
        tv_loss = torch.mean(torch.abs(curves[:, :, 1:] - curves[:, :, :-1]))
        loss = audio_loss + tv_weight * tv_loss
        loss.backward()
        opt.step()
        val = float(audio_loss.item())
        if step == 0:
            loss_start = val
        loss_end = val

    if device == "cuda":
        torch.cuda.synchronize()

    with torch.no_grad():
        c_full = torch.sigmoid(logits)  # [1, 10, n_steps]
        c_9 = F.interpolate(c_full, size=N_CURVE_POINTS, mode="linear", align_corners=True)
        vec_9 = c_9.squeeze(0).detach().cpu().numpy().reshape(-1)
    curves_9pt = vector_to_curves(vec_9)

    return curves_9pt, {
        "device": device,
        "iters": int(iters),
        "loss_start": round(loss_start, 5),
        "loss_end": round(loss_end, 5),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
