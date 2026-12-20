"""Experiment tracking, 2D rollout GIF rendering, and local live dashboard."""

from embodied_rl.tracking.dashboard import create_dashboard_server, serve_dashboard
from embodied_rl.tracking.render import record_and_render_gif

__all__ = ["create_dashboard_server", "record_and_render_gif", "serve_dashboard"]
