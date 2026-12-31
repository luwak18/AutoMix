"""Harmonic playlist ordering and DJ transition planning."""

from __future__ import annotations

from .models import ConcreteTransitionStyle, TrackAnalysis, TransitionPlan, TransitionStyle


def _parse_camelot(cam: str) -> tuple[int, str] | None:
    s = cam.strip().upper()
    if len(s) < 2 or s[-1] not in {"A", "B"}:
        return None
    try:
        num = int(s[:-1])
    except ValueError:
        return None
    if not (1 <= num <= 12):
        return None
    return num, s[-1]


def camelot_compatibility(cam_a: str, cam_b: str) -> float:
    """Return harmonic compatibility score in [0.0, 1.0] on the Camelot Wheel."""
    pa = _parse_camelot(cam_a)
    pb = _parse_camelot(cam_b)
    if pa is None or pb is None:
        return 0.5

    na, la = pa
    nb, lb = pb
    raw_diff = (nb - na) % 12
    dist = min(raw_diff, 12 - raw_diff)

    if la == lb:
        if dist == 0:
            return 1.0
        if dist == 1:
            return 0.9
        if raw_diff == 2:
            # Classic +2 energy boost mix
            return 0.75
        if dist == 2:
            return 0.6
        if dist == 3:
            return 0.4
        return 0.2
    else:
        if dist == 0:
            # Relative major/minor switch
            return 0.9
        if dist == 1:
            return 0.6
        return 0.25


def _pair_score(track_a: TrackAnalysis, track_b: TrackAnalysis) -> float:
    """Higher is better for mixing track_a -> track_b."""
    cam_score = camelot_compatibility(track_a.camelot, track_b.camelot)
    bpm_diff = track_b.bpm - track_a.bpm
    abs_ratio = abs(bpm_diff) / max(track_a.bpm, 1e-6)
    # Penalize large BPM jumps; slightly favor gentle upward energy flow
    bpm_penalty = abs_ratio * 8.0
    if 0.0 <= bpm_diff <= 4.0:
        bpm_bonus = 0.08
    elif -3.0 <= bpm_diff < 0.0:
        bpm_bonus = 0.04
    else:
        bpm_bonus = 0.0
    return cam_score - bpm_penalty + bpm_bonus


def order_playlist(analyses: list[TrackAnalysis]) -> list[TrackAnalysis]:
    """Order tracks greedily to maximize harmonic compatibility and smooth BPM flow."""
    if len(analyses) <= 2:
        return list(analyses)

    # Start from the track with the lowest BPM (classic warm-up -> peak progression)
    remaining = sorted(analyses, key=lambda t: t.bpm)
    ordered = [remaining.pop(0)]

    while remaining:
        current = ordered[-1]
        best_idx = max(range(len(remaining)), key=lambda i: _pair_score(current, remaining[i]))
        ordered.append(remaining.pop(best_idx))

    return ordered


def plan_transition(
    track_a: TrackAnalysis,
    track_b: TrackAnalysis,
    style: TransitionStyle = "auto",
    preferred_bars: int | None = None,
    use_stems: bool = False,
) -> TransitionPlan:
    """Build a sample-plannable TransitionPlan from Track A into Track B."""
    bpm_a = float(track_a.bpm)
    bpm_b = float(track_b.bpm)
    bpm_ratio_diff = abs(bpm_b - bpm_a) / max(bpm_a, 1e-6)
    cam_score = camelot_compatibility(track_a.camelot, track_b.camelot)

    chosen_style: ConcreteTransitionStyle
    if style == "auto":
        if bpm_ratio_diff > 0.10:
            chosen_style = "hpf_echo_out"
            default_bars = 8
            reason = f"Large BPM jump ({bpm_a:.1f} -> {bpm_b:.1f}, {bpm_ratio_diff*100:.1f}%): using HPF sweep + Echo Out"
        elif use_stems:
            if (
                bpm_a <= 128.0
                and track_a.num_bars >= 96
                and track_b.num_bars >= 96
                and cam_score >= 0.85
                and bpm_ratio_diff <= 0.04
            ):
                chosen_style = "stem_progressive"
                default_bars = 32
                reason = (
                    f"AI Stems harmonic mix {track_a.camelot}->{track_b.camelot} "
                    f"({cam_score:.2f}): 32-bar stem progressive blend"
                )
            else:
                chosen_style = "stem_drums_first"
                default_bars = 16
                reason = f"AI Stems BPM-matched ({bpm_a:.1f} -> {bpm_b:.1f}): 16-bar drums-first stem transition"
        elif (
            bpm_a <= 128.0
            and track_a.num_bars >= 96
            and track_b.num_bars >= 96
            and cam_score >= 0.85
            and bpm_ratio_diff <= 0.04
        ):
            chosen_style = "smooth_long"
            default_bars = 32
            reason = f"Extended harmonic mix {track_a.camelot}->{track_b.camelot} ({cam_score:.2f}): 32-bar smooth progressive blend"
        elif bpm_a <= 132.0 and track_a.num_bars >= 64 and track_b.num_bars >= 64 and cam_score >= 0.8:
            chosen_style = "bass_swap"
            default_bars = 16
            reason = f"Harmonic {track_a.camelot}->{track_b.camelot} ({cam_score:.2f}) & close BPM: 16-bar Bass Swap"
        else:
            chosen_style = "bass_swap"
            default_bars = 16
            reason = f"Close BPM ({bpm_a:.1f} -> {bpm_b:.1f}): 16-bar phrase-aligned Bass Swap"
    else:
        chosen_style = style
        if style == "smooth_long":
            default_bars = 32
            reason = "User requested smooth_long progressive blend"
        elif style == "stem_progressive":
            default_bars = 32
            reason = "User requested 4-stem progressive blend (Lead tease + kick/bass swap + vocal/echo tail)"
        elif style == "stem_drums_first":
            default_bars = 16
            reason = "User requested 4-stem drums-first transition"
        elif style == "stem_vocal_bridge":
            default_bars = 16
            reason = "User requested 4-stem vocal bridge transition"
        elif style == "my_ai_dj":
            default_bars = 32 if (bpm_a <= 128.0 and track_a.num_bars >= 96 and track_b.num_bars >= 96) else 16
            reason = "User requested PersonalDJNet (trained on your own Curve & Cue demos)"
            try:
                from .learner import predict_personal_curves

                _, pmeta = predict_personal_curves(track_a, track_b)
                if pmeta.get("trained"):
                    default_bars = int(pmeta.get("suggested_bars", default_bars))
                    reason = (
                        f"PersonalDJNet predicted ({pmeta.get('demo_count', 0)} user demos, "
                        f"conf={pmeta.get('confidence', 0):.2f})"
                    )
            except Exception:
                pass
        elif style == "loop_build_drop":
            default_bars = 8
            reason = "User requested creative Loop Roll + Stutter Build -> instant Drop Swap"
        elif style == "hpf_echo_out":
            default_bars = 8
            reason = "User requested hpf_echo_out transition"
        else:
            default_bars = 16
            reason = "User requested bass_swap transition"

    overlap_bars = int(preferred_bars) if preferred_bars is not None else default_bars
    overlap_bars = max(2, overlap_bars)

    # Anchor Track A mix_out_bar to end_a - overlap_bars on its phrase grid
    end_a = track_a.active_end_bar if track_a.active_end_bar > 0 else track_a.num_bars
    step_a = 8 if track_a.num_bars >= 48 else 4
    anchor_a = track_a.phrase_anchor_bar % step_a
    if chosen_style == "loop_build_drop":
        ideal_out_a = max(track_a.intro_end_bar, end_a - max(8, overlap_bars))
    else:
        ideal_out_a = max(track_a.intro_end_bar, end_a - overlap_bars)
    # Snap ideal_out_a to phrase grid
    cand_out_a = [
        b
        for b in range(anchor_a, track_a.num_bars, step_a)
        if track_a.intro_end_bar <= b <= max(track_a.intro_end_bar, track_a.num_bars - 2)
    ]
    if cand_out_a:
        # Prefer candidates that don't run past end_a when possible
        fit_a = [b for b in cand_out_a if b + overlap_bars <= track_a.num_bars]
        pool_a = fit_a if fit_a else cand_out_a
        mix_out_bar_a = min(pool_a, key=lambda b: abs(b - ideal_out_a))
    else:
        mix_out_bar_a = min(max(0, track_a.mix_out_bar), max(0, track_a.num_bars - 2))

    # Smart Track B mix_in_bar selection aligned to phrase & drop
    groove_b = track_b.groove_in_bar if track_b.groove_in_bar > 0 else track_b.mix_in_bar
    if chosen_style == "loop_build_drop":
        # Slam straight into Track B's Drop 1 (intro_end_bar) when available
        if track_b.intro_end_bar > track_b.mix_in_bar and track_b.intro_end_bar + 16 <= track_b.num_bars:
            mix_in_bar_b = track_b.intro_end_bar
        else:
            mix_in_bar_b = groove_b
    elif chosen_style in {"smooth_long", "stem_progressive", "my_ai_dj"}:
        intro_span = track_b.intro_end_bar - track_b.mix_in_bar
        if abs(intro_span - overlap_bars) <= 8:
            mix_in_bar_b = track_b.mix_in_bar
        elif groove_b > track_b.mix_in_bar and groove_b + overlap_bars <= track_b.num_bars:
            mix_in_bar_b = groove_b
        else:
            mix_in_bar_b = track_b.mix_in_bar
    elif chosen_style in {"bass_swap", "hpf_echo_out", "stem_drums_first", "stem_vocal_bridge"}:
        if groove_b > track_b.mix_in_bar and groove_b + overlap_bars <= track_b.num_bars:
            mix_in_bar_b = groove_b
        else:
            mix_in_bar_b = track_b.mix_in_bar
    else:
        mix_in_bar_b = track_b.mix_in_bar

    mix_in_bar_b = min(max(0, mix_in_bar_b), max(0, track_b.num_bars - 2))

    # Clamp overlap_bars cleanly to available bars in A and B
    avail_a = max(2, track_a.num_bars - mix_out_bar_a)
    avail_b = max(2, track_b.num_bars - mix_in_bar_b)
    max_possible_overlap = min(avail_a, avail_b)

    if overlap_bars > max_possible_overlap:
        # Snap down cleanly (prefer 4-bar / 8-bar multiples if >= 4)
        overlap_bars = max_possible_overlap
        if overlap_bars >= 8:
            overlap_bars = (overlap_bars // 4) * 4

    # Avoid consuming past end of track A
    if mix_out_bar_a + overlap_bars > track_a.num_bars:
        mix_out_bar_a = max(0, track_a.num_bars - overlap_bars)

    mix_out_time_a = float(track_a.downbeat_times[mix_out_bar_a])
    mix_in_time_b = float(track_b.downbeat_times[mix_in_bar_b])

    # DJ gain matching clamped to [-6 dB, +6 dB]
    gain_db_b = float(max(-6.0, min(6.0, track_a.body_rms_db - track_b.body_rms_db)))

    return TransitionPlan(
        track_a_path=track_a.path,
        track_b_path=track_b.path,
        style=chosen_style,
        overlap_bars=overlap_bars,
        bpm_a=bpm_a,
        bpm_b=bpm_b,
        mix_out_bar_a=mix_out_bar_a,
        mix_out_time_a=mix_out_time_a,
        mix_in_bar_b=mix_in_bar_b,
        mix_in_time_b=mix_in_time_b,
        gain_db_b=gain_db_b,
        camelot_score=cam_score,
        reason=reason,
    )
