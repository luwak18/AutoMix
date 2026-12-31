"""TemporalDJNet (Dilated 1D-CNN + Transformer) supporting fast few-shot & full-scale training."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .curves import CURVE_KEYS, N_CURVE_POINTS, curves_to_vector, get_preset_curves, normalize_curves
from .features import SEQ_FEAT_DIM, SEQ_STEPS, extract_transition_sequence
from .models import TrackAnalysis
from .stems import get_compute_device

_REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = _REPO_ROOT / "dataset" / "user_demos.jsonl"
MODEL_DIR = _REPO_ROOT / ".cache" / "models"
MODEL_PATH = MODEL_DIR / "temporal_dj_v2.pt"
MODEL_META_PATH = MODEL_DIR / "temporal_dj_v2_meta.json"

PROFILES: dict[str, dict[str, Any]] = {
    "fast": {"d_model": 96, "n_layers": 2, "n_heads": 4, "epochs": 180, "lr": 3e-3, "dropout": 0.10},
    "full": {"d_model": 256, "n_layers": 6, "n_heads": 8, "epochs": 600, "lr": 1e-3, "dropout": 0.15},
}


def _curves_9_to_steps(curves: dict[str, list[float]], n_steps: int = SEQ_STEPS) -> np.ndarray:
    """Resample 10×9 curve dict into (10, n_steps) float32 array."""
    norm = normalize_curves(curves)
    src_x = np.linspace(0.0, 1.0, N_CURVE_POINTS)
    dst_x = np.linspace(0.0, 1.0, n_steps)
    out = np.zeros((len(CURVE_KEYS), n_steps), dtype=np.float32)
    for i, k in enumerate(CURVE_KEYS):
        out[i] = np.interp(dst_x, src_x, np.asarray(norm[k], dtype=np.float64)).astype(np.float32)
    return out


def _steps_to_curves_9(arr: np.ndarray) -> dict[str, list[float]]:
    """Resample (10, n_steps) float32 array back into canonical 10×9 curves dict."""
    src_x = np.linspace(0.0, 1.0, arr.shape[1])
    dst_x = np.linspace(0.0, 1.0, N_CURVE_POINTS)
    out: dict[str, list[float]] = {}
    for i, k in enumerate(CURVE_KEYS):
        vals = np.clip(np.interp(dst_x, src_x, arr[i]), 0.0, 1.0)
        out[k] = [round(float(v), 4) for v in vals]
    return out


def extract_pair_features(
    track_a: TrackAnalysis,
    track_b: TrackAnalysis,
    stem_act_a: dict[str, list[float]] | None = None,
    stem_act_b: dict[str, list[float]] | None = None,
) -> np.ndarray:
    """Backward-compatible wrapper returning flattened sequence summary vector."""
    seq = extract_transition_sequence(track_a, track_b, overlap_bars=32)
    return np.mean(seq, axis=0).astype(np.float32)


def load_user_demos() -> list[dict[str, Any]]:
    """Load all saved user transition demonstrations from JSONL."""
    if not DATASET_PATH.is_file():
        return []
    demos: list[dict[str, Any]] = []
    for line in DATASET_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            demos.append(json.loads(line))
        except Exception:
            continue
    return demos


def _demo_to_seq_array(demo: dict[str, Any]) -> np.ndarray:
    """Load (32, 48) sequence from a demo record, falling back cleanly for legacy v0.6 demos."""
    raw = demo.get("seq_features")
    if raw is not None:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.shape == (SEQ_STEPS, SEQ_FEAT_DIM):
            return np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    # Legacy v0.6 fallback: broadcast global scalars + stem neutral values
    seq = np.full((SEQ_STEPS, SEQ_FEAT_DIM), 0.5, dtype=np.float32)
    bpm_a_n = float(np.clip((float(demo.get("bpm_a", 124.0)) - 70.0) / 120.0, 0.0, 1.0))
    bpm_b_n = float(np.clip((float(demo.get("bpm_b", 124.0)) - 70.0) / 120.0, 0.0, 1.0))
    ov_n = float(np.clip(float(demo.get("overlap_bars", 32)) / 32.0, 0.0, 1.0))
    seq[:, 37] = np.linspace(0.0, 1.0, SEQ_STEPS, dtype=np.float32)
    seq[:, 40] = bpm_a_n
    seq[:, 41] = bpm_b_n
    seq[:, 45] = ov_n
    return seq


def save_user_demo(
    track_a: TrackAnalysis,
    track_b: TrackAnalysis,
    overlap_bars: int,
    mix_out_offset_bars: int,
    mix_in_offset_bars: int,
    curves: dict[str, list[float]],
    style_tag: str = "custom",
    note: str = "",
    stem_act_a: dict[str, list[float]] | None = None,
    stem_act_b: dict[str, list[float]] | None = None,
    stems_a: dict[str, np.ndarray] | None = None,
    stems_b: dict[str, np.ndarray] | None = None,
    mix_out_bar_a: int | None = None,
    mix_in_bar_b: int | None = None,
) -> dict[str, Any]:
    """Append a full-fidelity user transition demonstration to dataset/user_demos.jsonl."""
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    norm_curves = normalize_curves(curves)
    seq = extract_transition_sequence(
        track_a,
        track_b,
        overlap_bars=overlap_bars,
        stems_a=stems_a,
        stems_b=stems_b,
        sr=track_a.sample_rate,
    )

    demo = {
        "demo_id": uuid.uuid4().hex[:10],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "track_a_title": track_a.title,
        "track_b_title": track_b.title,
        "track_a_path": track_a.path,
        "track_b_path": track_b.path,
        "mix_out_bar_a": int(mix_out_bar_a if mix_out_bar_a is not None else track_a.mix_out_bar),
        "mix_in_bar_b": int(mix_in_bar_b if mix_in_bar_b is not None else track_b.mix_in_bar),
        "bpm_a": round(float(track_a.bpm), 2),
        "bpm_b": round(float(track_b.bpm), 2),
        "camelot_a": track_a.camelot,
        "camelot_b": track_b.camelot,
        "overlap_bars": int(overlap_bars),
        "mix_out_offset_bars": int(mix_out_offset_bars),
        "mix_in_offset_bars": int(mix_in_offset_bars),
        "style_tag": style_tag,
        "note": note,
        "has_stem_sequence": bool(stems_a is not None and stems_b is not None),
        "seq_features": np.round(seq, 4).tolist(),
        "curves": norm_curves,
    }
    with DATASET_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(demo, ensure_ascii=False) + "\n")
    return demo


def delete_user_demo(demo_id: str) -> bool:
    """Delete a user demo by demo_id. Returns True if removed."""
    demos = load_user_demos()
    kept = [d for d in demos if d.get("demo_id") != demo_id]
    if len(kept) == len(demos):
        return False
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DATASET_PATH.open("w", encoding="utf-8") as f:
        for d in kept:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    return True


def _build_temporal_dj_net(profile: str = "fast", config: dict[str, Any] | None = None):
    import torch
    import torch.nn as nn

    cfg = dict(config or PROFILES.get(profile, PROFILES["fast"]))
    d_model = int(cfg["d_model"])
    n_layers = int(cfg["n_layers"])
    n_heads = int(cfg["n_heads"])
    dropout = float(cfg.get("dropout", 0.1))

    class DilatedResBlock(nn.Module):
        def __init__(self, ch: int, dilation: int):
            super().__init__()
            gn = max(1, min(8, ch // 12))
            while ch % gn != 0 and gn > 1:
                gn -= 1
            self.conv1 = nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation)
            self.norm1 = nn.GroupNorm(gn, ch)
            self.conv2 = nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation)
            self.norm2 = nn.GroupNorm(gn, ch)
            self.act = nn.GELU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.act(self.norm1(self.conv1(x)))
            h = self.norm2(self.conv2(h))
            return self.act(x + h)

    class TemporalDJNet(nn.Module):
        """Multi-Scale Dilated 1D-CNN + Transformer Encoder mapping (B, 32, 48) -> (B, 10, 32) curves."""

        def __init__(self):
            super().__init__()
            self.in_proj = nn.Linear(SEQ_FEAT_DIM, d_model)
            self.pos_emb = nn.Parameter(torch.randn(1, SEQ_STEPS, d_model) * 0.02)
            self.cnn = nn.Sequential(
                DilatedResBlock(d_model, dilation=1),
                DilatedResBlock(d_model, dilation=2),
                DilatedResBlock(d_model, dilation=4),
            )
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_model * 3,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
            self.curve_head = nn.Linear(d_model, len(CURVE_KEYS))
            self.meta_head = nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 2),
            )

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # x: [B, T, D]
            h = self.in_proj(x) + self.pos_emb[:, : x.shape[1], :]
            h = self.cnn(h.transpose(1, 2)).transpose(1, 2)
            h = self.transformer(h)
            curves = torch.sigmoid(self.curve_head(h)).transpose(1, 2)  # [B, 10, T]
            meta = self.meta_head(h.mean(dim=1))  # [B, 2]
            return curves, meta

    return TemporalDJNet(), cfg


def _build_prior_sequences(rng: np.random.Generator) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[float]]:
    """Build realistic sequence priors anchored on the 3 stem transition styles."""
    xs, ys, ms, ws = [], [], [], []
    progress = np.linspace(0.0, 1.0, SEQ_STEPS, dtype=np.float32)

    specs = [
        ("stem_progressive", 32.0, 0.44, 0.45, 0.90, 0.72),
        ("stem_drums_first", 16.0, 0.48, 0.49, 0.76, 0.50),
        ("stem_vocal_bridge", 16.0, 0.45, 0.46, 0.85, 0.62),
    ]
    for style, bars, ba, bb, cam, a_voc_lvl in specs:
        c_arr = _curves_9_to_steps(get_preset_curves(style), SEQ_STEPS)
        m_arr = np.asarray([bars / 32.0, 0.0], dtype=np.float32)
        for _ in range(8):
            seq = np.full((SEQ_STEPS, SEQ_FEAT_DIM), 0.48, dtype=np.float32)
            seq[:, 12] = np.clip(a_voc_lvl * (1.0 - 0.5 * progress), 0.0, 1.0)
            seq[:, 28] = np.clip(0.35 + 0.45 * progress, 0.0, 1.0)
            seq[:, 32] = cam
            seq[:, 33] = max(0.0, (1.0 - cam) * 0.4)
            seq[:, 37] = progress
            seq[:, 40] = ba
            seq[:, 41] = bb
            seq[:, 43] = cam
            seq[:, 45] = bars / 32.0
            noise = rng.normal(0.0, 0.03, size=seq.shape).astype(np.float32)
            xs.append(np.clip(seq + noise, 0.0, 1.0))
            ys.append(c_arr)
            ms.append(m_arr)
            ws.append(1.0)
    return xs, ys, ms, ws


def train_personal_model(
    profile: str = "fast",
    epochs: int | None = None,
    lr: float | None = None,
    batch_size: int = 16,
    use_amp: bool = True,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Train TemporalDJNet on RTX 5060 CUDA (supports 'fast' real-time & 'full' deep profiles)."""
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    prof_name = profile if profile in PROFILES else "fast"
    prof = PROFILES[prof_name]
    n_epochs = int(epochs if epochs is not None else prof["epochs"])
    use_lr = float(lr if lr is not None else prof["lr"])
    device = get_compute_device()
    rng = np.random.default_rng(42)

    xs, ys, ms, ws = _build_prior_sequences(rng)
    demos = load_user_demos()

    for d in demos:
        seq = _demo_to_seq_array(d)
        c_arr = _curves_9_to_steps(d["curves"], SEQ_STEPS)
        bars_norm = float(np.clip(float(d.get("overlap_bars", 16)) / 32.0, 0.25, 1.0))
        cue_bias = float(np.clip(float(d.get("mix_out_offset_bars", 0)) / 32.0, -1.0, 1.0))
        m_arr = np.asarray([bars_norm, cue_bias], dtype=np.float32)

        xs.append(seq)
        ys.append(c_arr)
        ms.append(m_arr)
        ws.append(16.0)
        for _ in range(5):
            jit = rng.normal(0.0, 0.02, size=seq.shape).astype(np.float32)
            xs.append(np.clip(seq + jit, 0.0, 1.0))
            ys.append(c_arr)
            ms.append(m_arr)
            ws.append(9.0)

    x_all = torch.from_numpy(np.stack(xs, axis=0)).to(device)
    y_all = torch.from_numpy(np.stack(ys, axis=0)).to(device)
    m_all = torch.from_numpy(np.stack(ms, axis=0)).to(device)
    w_all = torch.from_numpy(np.asarray(ws, dtype=np.float32)).to(device)

    model, cfg = _build_temporal_dj_net(profile=prof_name)
    model = model.to(device)
    param_count = int(sum(p.numel() for p in model.parameters()))

    opt = torch.optim.AdamW(model.parameters(), lr=use_lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_epochs))
    amp_enabled = bool(use_amp and device == "cuda")

    loss_start = 0.0
    loss_end = 0.0
    n_samples = x_all.shape[0]
    bs = max(1, min(int(batch_size), n_samples))

    model.train()
    for ep in range(n_epochs):
        perm = torch.randperm(n_samples, device=device) if prof_name == "full" and n_samples > bs else None
        ep_loss_sum = 0.0
        ep_steps = 0

        if perm is not None:
            slices = [perm[i : i + bs] for i in range(0, n_samples, bs)]
        else:
            slices = [slice(None)]

        for idx in slices:
            xb, yb, mb, wb = x_all[idx], y_all[idx], m_all[idx], w_all[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                pred_c, pred_m = model(xb)
                per_c = F.smooth_l1_loss(pred_c, yb, reduction="none").mean(dim=(1, 2))
                per_m = F.smooth_l1_loss(pred_m, mb, reduction="none").mean(dim=1)
                tv = torch.mean(torch.abs(pred_c[:, :, 1:] - pred_c[:, :, :-1]), dim=(1, 2))
                loss = ((per_c + 0.35 * per_m + 0.05 * tv) * wb).sum() / wb.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_loss_sum += float(loss.item())
            ep_steps += 1
        sched.step()
        val = ep_loss_sum / max(1, ep_steps)
        if ep == 0:
            loss_start = val
        loss_end = val

    if device == "cuda":
        torch.cuda.synchronize()

    save_to = Path(output_path) if output_path is not None else MODEL_PATH
    save_to.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"profile": prof_name, "config": cfg, "state_dict": model.state_dict()}, save_to)

    elapsed = time.perf_counter() - t0
    meta = {
        "trained": True,
        "model_type": "TemporalDJNet (1D-CNN+Transformer)",
        "profile": prof_name,
        "param_count": param_count,
        "feature_shape": [SEQ_STEPS, SEQ_FEAT_DIM],
        "device": device,
        "epochs": n_epochs,
        "demo_count": len(demos),
        "loss_start": round(loss_start, 5),
        "loss_end": round(loss_end, 5),
        "train_time_sec": round(elapsed, 3),
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "model_path": str(save_to.resolve()),
    }
    MODEL_META_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_META_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def predict_personal_curves(
    track_a: TrackAnalysis,
    track_b: TrackAnalysis,
    stem_act_a: dict[str, list[float]] | None = None,
    stem_act_b: dict[str, list[float]] | None = None,
    stems_a: dict[str, np.ndarray] | None = None,
    stems_b: dict[str, np.ndarray] | None = None,
    overlap_bars: int = 32,
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Predict personalized 10×9 curves via TemporalDJNet using (32, 48) acoustic+harmonic sequences."""
    demos = load_user_demos()
    if not MODEL_PATH.is_file():
        return get_preset_curves("stem_progressive"), {
            "trained": False,
            "model_type": "TemporalDJNet (1D-CNN+Transformer)",
            "demo_count": len(demos),
            "suggested_bars": 32 if (track_a.num_bars >= 96 and track_b.num_bars >= 96) else 16,
            "confidence": 0.0,
            "used_stem_features": bool(stems_a is not None and stems_b is not None),
        }

    import torch

    device = get_compute_device()
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    prof_name = ckpt.get("profile", "fast") if isinstance(ckpt, dict) else "fast"
    cfg = ckpt.get("config") if isinstance(ckpt, dict) else None
    model, _ = _build_temporal_dj_net(profile=prof_name, config=cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    seq = extract_transition_sequence(
        track_a,
        track_b,
        overlap_bars=overlap_bars,
        stems_a=stems_a,
        stems_b=stems_b,
        sr=track_a.sample_rate,
    )
    with torch.no_grad():
        x_t = torch.from_numpy(seq).unsqueeze(0).to(device)
        pred_c, pred_m = model(x_t)
        c_arr = pred_c.squeeze(0).detach().cpu().numpy()  # (10, 32)
        mvec = pred_m.squeeze(0).detach().cpu().numpy()

    suggested_bars_raw = float(mvec[0]) * 32.0
    if suggested_bars_raw >= 24.0:
        suggested_bars = 32
    elif suggested_bars_raw >= 12.0:
        suggested_bars = 16
    else:
        suggested_bars = 8

    # Gentle nearest-neighbor sequence blend when few demos exist for crisp few-shot responsiveness
    if 1 <= len(demos) <= 10:
        best_demo = min(
            demos,
            key=lambda d: float(np.linalg.norm(_demo_to_seq_array(d) - seq)),
        )
        nn_arr = _curves_9_to_steps(best_demo["curves"], SEQ_STEPS)
        c_arr = 0.65 * c_arr + 0.35 * nn_arr
        suggested_bars = int(best_demo.get("overlap_bars", suggested_bars))

    curves_9 = _steps_to_curves_9(c_arr)
    confidence = float(min(1.0, 0.35 + 0.12 * len(demos)))
    return curves_9, {
        "trained": True,
        "model_type": "TemporalDJNet (1D-CNN+Transformer)",
        "profile": prof_name,
        "device": device,
        "demo_count": len(demos),
        "suggested_bars": suggested_bars,
        "confidence": round(confidence, 2),
        "used_stem_features": bool(stems_a is not None and stems_b is not None),
    }


def get_model_status() -> dict[str, Any]:
    """Return status summary of TemporalDJNet and saved user demos."""
    demos = load_user_demos()
    last_meta = None
    if MODEL_META_PATH.is_file():
        try:
            last_meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
        except Exception:
            last_meta = None

    summary = [
        {
            "demo_id": d.get("demo_id"),
            "timestamp": d.get("timestamp"),
            "track_a_title": d.get("track_a_title"),
            "track_b_title": d.get("track_b_title"),
            "overlap_bars": d.get("overlap_bars"),
            "bpm_a": d.get("bpm_a"),
            "bpm_b": d.get("bpm_b"),
            "has_stem_sequence": bool(d.get("has_stem_sequence", False)),
            "note": d.get("note", ""),
        }
        for d in reversed(demos)
    ]
    return {
        "trained": MODEL_PATH.is_file(),
        "model_type": "TemporalDJNet (1D-CNN+Transformer)",
        "feature_shape": [SEQ_STEPS, SEQ_FEAT_DIM],
        "profile": (last_meta or {}).get("profile", "fast"),
        "param_count": (last_meta or {}).get("param_count"),
        "demo_count": len(demos),
        "demos": summary,
        "last_train_meta": last_meta,
    }
