"""Command-line interface for AutoMix v0.1."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .analyzer import analyze_track
from .io_audio import discover_audio_files
from .mixer import mix_playlist


def _fmt_time(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = seconds - mins * 60
    return f"{mins:02d}:{secs:05.2f}"


def _cmd_analyze(args: argparse.Namespace) -> int:
    files = discover_audio_files(args.paths)
    if not files:
        print("No supported audio files found.", file=sys.stderr)
        return 1

    print(
        f"{'Track':<32} {'Dur':>8} {'BPM':>7} {'Key':<10} {'Cam':>4} "
        f"{'Bars':>5} {'InBar':>6} {'OutBar':>7} {'RMS(dB)':>8}"
    )
    print("-" * 96)
    for fp in files:
        t = analyze_track(fp)
        name = t.title if len(t.title) <= 30 else t.title[:27] + "..."
        print(
            f"{name:<32} {_fmt_time(t.duration_sec):>8} {t.bpm:>7.2f} "
            f"{t.key_name:<10} {t.camelot:>4} {t.num_bars:>5} "
            f"{t.mix_in_bar:>6} {t.mix_out_bar:>7} {t.body_rms_db:>8.2f}"
        )
    return 0


def _cmd_mix(args: argparse.Namespace) -> int:
    files = discover_audio_files(args.paths)
    if len(files) < 2:
        print("Please provide at least 2 audio files to mix.", file=sys.stderr)
        return 1

    output_path = Path(args.output)
    print(f"AutoMix v0.6: Processing {len(files)} tracks...")

    report = mix_playlist(
        track_paths=files,
        output_path=output_path,
        style=args.style,
        overlap_bars=args.bars,
        reorder=not args.no_reorder,
        preview_only=args.preview_only,
        use_stems=args.stems,
    )

    print("\n=== Ordered Set ===")
    for i, tr in enumerate(report["tracks"], start=1):
        print(
            f"  {i}. {tr['title']}  [{tr['bpm']:.2f} BPM | {tr['camelot']} {tr['key_name']} | "
            f"{_fmt_time(tr['duration_sec'])} | {tr['body_rms_db']:.1f} dB]"
        )

    print("\n=== Transitions ===")
    for i, tr_info in enumerate(report["transitions"], start=1):
        print(
            f"  #{i} {tr_info['track_a_title']} -> {tr_info['track_b_title']}\n"
            f"      Style: {tr_info['style']} ({tr_info['overlap_bars']} bars) | "
            f"In mix: {_fmt_time(tr_info['output_start_sec'])} -> {_fmt_time(tr_info['output_end_sec'])}\n"
            f"      BPM: {tr_info['bpm_a']:.2f} -> {tr_info['bpm_b']:.2f} | "
            f"Camelot score: {tr_info['camelot_score']:.2f} | Gain B: {tr_info['gain_db_b']:+.2f} dB"
        )
        if "stem_device" in tr_info:
            print(f"      Stems: Demucs 4-stem (device={tr_info['stem_device']})")
        if "kick_phase_correction_ms" in tr_info:
            print(f"      Kick phase lock: {tr_info['kick_phase_correction_ms']:+.2f} ms")
        if "drop_hit_offset_sec" in tr_info:
            hit_sec = tr_info["output_start_sec"] + tr_info["drop_hit_offset_sec"]
            print(f"      Drop slam at: {_fmt_time(hit_sec)}")
        if "adaptive_eq_stats" in tr_info:
            eq = tr_info["adaptive_eq_stats"]
            print(
                f"      Adaptive EQ duck: A mid avg/max -{eq['avg_mid_duck_a_db']:.1f}/-{eq['max_mid_duck_a_db']:.1f} dB, "
                f"high max -{eq['max_high_duck_a_db']:.1f} dB | "
                f"B mid avg/max -{eq['avg_mid_duck_b_db']:.1f}/-{eq['max_mid_duck_b_db']:.1f} dB"
            )
        if "vocal_clash_stats" in tr_info:
            vc = tr_info["vocal_clash_stats"]
            print(
                f"      Vocal clash guard: overlap={vc['vocal_clash_ratio']*100:.1f}%, "
                f"max duck A=-{vc['max_vocal_duck_a_db']:.1f} dB / B=-{vc['max_vocal_duck_b_db']:.1f} dB"
            )
        print(f"      Note: {tr_info['reason']}")

    print(f"\nSaved audio : {report['output_path']} ({_fmt_time(report['output_duration_sec'])})")
    print(f"Saved report: {report['report_path']}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from .learner import train_personal_model

    print(f"AutoMix v0.7: Training TemporalDJNet (profile={args.profile})...")
    meta = train_personal_model(
        profile=args.profile,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        use_amp=not args.no_amp,
        output_path=Path(args.output) if args.output else None,
    )
    print(f"  Model  : {meta['model_type']} ({meta['param_count']:,} params)")
    print(f"  Device : {meta['device']} | Feature shape: {meta['feature_shape']}")
    print(f"  Demos  : {meta['demo_count']} | Epochs: {meta['epochs']}")
    print(f"  Loss   : {meta['loss_start']:.5f} -> {meta['loss_end']:.5f}")
    print(f"  Time   : {meta['train_time_sec']:.2f}s")
    print(f"  Saved  : {meta['model_path']}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    from .web.server import create_app

    music_dir = Path(args.music_dir).resolve()
    outputs_dir = Path(args.outputs_dir).resolve()
    app = create_app(music_dir=music_dir, outputs_dir=outputs_dir)
    print(f"AutoMix v0.8 Web DJ Console: http://{args.host}:{args.port}")
    print(f"  Music dir  : {music_dir}")
    print(f"  Outputs dir: {outputs_dir}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="automix",
        description="AutoMix v0.6 — Local AI DJ player, Curve Studio, PersonalDJNet trainer & 4-stem engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_analyze = sub.add_parser("analyze", help="Analyze audio files or directories")
    p_analyze.add_argument("paths", nargs="+", help="Audio file paths or directories")
    p_analyze.set_defaults(func=_cmd_analyze)

    p_mix = sub.add_parser("mix", help="Automatically order and DJ-mix audio tracks")
    p_mix.add_argument("paths", nargs="+", help="Audio file paths or directories")
    p_mix.add_argument("-o", "--output", default="outputs/mix.wav", help="Output audio file path")
    p_mix.add_argument(
        "--style",
        choices=[
            "auto",
            "bass_swap",
            "hpf_echo_out",
            "smooth_long",
            "loop_build_drop",
            "stem_progressive",
            "stem_drums_first",
            "stem_vocal_bridge",
            "my_ai_dj",
        ],
        default="auto",
        help="Transition style",
    )
    p_mix.add_argument(
        "--stems",
        action="store_true",
        help="Enable AI 4-stem transition auto-selection when --style auto",
    )
    p_mix.add_argument("--bars", type=int, default=None, help="Preferred overlap length in bars")
    p_mix.add_argument(
        "--no-reorder",
        action="store_true",
        help="Keep input track order instead of BPM/Camelot auto-ordering",
    )
    p_mix.add_argument(
        "--preview-only",
        action="store_true",
        help="Export only [16s before -> transition -> 16s after] for quick auditioning",
    )
    p_mix.set_defaults(func=_cmd_mix)

    p_serve = sub.add_parser("serve", help="Launch local Web DJ Player UI")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8765, help="Bind port")
    p_serve.add_argument("--music-dir", default="music", help="Local music folder")
    p_serve.add_argument("--outputs-dir", default="outputs", help="Rendered outputs folder")
    p_serve.set_defaults(func=_cmd_serve)

    p_train = sub.add_parser("train", help="Train TemporalDJNet (fast or full profile)")
    p_train.add_argument("--profile", choices=["fast", "full"], default="full", help="Training scale profile")
    p_train.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    p_train.add_argument("--batch-size", type=int, default=16, help="Mini-batch size")
    p_train.add_argument("--lr", type=float, default=None, help="Override learning rate")
    p_train.add_argument("--no-amp", action="store_true", help="Disable bfloat16 mixed precision")
    p_train.add_argument("--output", default=None, help="Custom checkpoint output path")
    p_train.set_defaults(func=_cmd_train)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
