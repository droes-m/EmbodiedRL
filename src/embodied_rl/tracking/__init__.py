"""Experiment tracking, 2D rollout GIF rendering, and local live dashboard."""

from embodied_rl.tracking.dashboard import serve_dashboard
from embodied_rl.tracking.render import record_and_render_gif

__all__ = ["record_and_render_gif", "serve_dashboard"]
