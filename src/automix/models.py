"""Data models for AutoMix analysis and transition planning."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

TransitionStyle = Literal[
    "auto",
    "bass_swap",
    "hpf_echo_out",
    "smooth_long",
    "loop_build_drop",
    "stem_progressive",
    "stem_drums_first",
    "stem_vocal_bridge",
    "my_ai_dj",
]
ConcreteTransitionStyle = Literal[
    "bass_swap",
    "hpf_echo_out",
    "smooth_long",
    "loop_build_drop",
    "stem_progressive",
    "stem_drums_first",
    "stem_vocal_bridge",
    "my_ai_dj",
]


@dataclass
class TrackAnalysis:
    """Computed musical and structural features for a single track."""

    path: str
    title: str
    duration_sec: float
    sample_rate: int
    bpm: float
    beat_times: list[float]
    downbeat_times: list[float]
    bar_energies: list[float]
    bar_bass_energies: list[float]
    key_name: str
    camelot: str
    body_rms_db: float
    mix_in_bar: int
    mix_out_bar: int
    intro_end_bar: int
    outro_start_bar: int
    source_metadata: dict[str, Any] = field(default_factory=dict)
    phrase_anchor_bar: int = 0
    groove_in_bar: int = 0
    active_end_bar: int = 0

    @property
    def num_bars(self) -> int:
        return len(self.downbeat_times)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "title": self.title,
            "duration_sec": round(self.duration_sec, 3),
            "sample_rate": self.sample_rate,
            "bpm": round(self.bpm, 3),
            "num_bars": self.num_bars,
            "key_name": self.key_name,
            "camelot": self.camelot,
            "body_rms_db": round(self.body_rms_db, 2),
            "mix_in_bar": self.mix_in_bar,
            "groove_in_bar": self.groove_in_bar,
            "intro_end_bar": self.intro_end_bar,
            "outro_start_bar": self.outro_start_bar,
            "mix_out_bar": self.mix_out_bar,
            "active_end_bar": self.active_end_bar,
            "phrase_anchor_bar": self.phrase_anchor_bar,
            "source_metadata": self.source_metadata,
        }


@dataclass
class TransitionPlan:
    """Decision output describing how Track A transitions into Track B."""

    track_a_path: str
    track_b_path: str
    style: ConcreteTransitionStyle
    overlap_bars: int
    bpm_a: float
    bpm_b: float
    mix_out_bar_a: int
    mix_out_time_a: float
    mix_in_bar_b: int
    mix_in_time_b: float
    gain_db_b: float
    camelot_score: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["bpm_a"] = round(self.bpm_a, 3)
        data["bpm_b"] = round(self.bpm_b, 3)
        data["mix_out_time_a"] = round(self.mix_out_time_a, 4)
        data["mix_in_time_b"] = round(self.mix_in_time_b, 4)
        data["gain_db_b"] = round(self.gain_db_b, 2)
        data["camelot_score"] = round(self.camelot_score, 3)
        return data
