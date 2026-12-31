"""AutoMix: Standalone local AI DJ audio analysis and transition engine."""

from .models import TrackAnalysis, TransitionPlan, TransitionStyle
from .analyzer import analyze_track
from .planner import camelot_compatibility, order_playlist, plan_transition
from .mixer import mix_playlist, render_transition

__version__ = "0.8.0"

__all__ = [
    "__version__",
    "TrackAnalysis",
    "TransitionPlan",
    "TransitionStyle",
    "analyze_track",
    "camelot_compatibility",
    "order_playlist",
    "plan_transition",
    "render_transition",
    "mix_playlist",
]
