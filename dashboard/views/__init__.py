"""
View modules for the Innovation Ecosystem Intelligence dashboard.
Provides dedicated renderers for static and interactive research views.
"""

from dashboard.views.overview import render_overview
from dashboard.views.trajectories import render_trajectories
from dashboard.views.siting import render_enterprise_siting
from dashboard.views.policy_simulator import render_policy_simulator
from dashboard.views.decision_analytics import render_decision_analytics

__all__ = [
    "render_overview",
    "render_trajectories",
    "render_enterprise_siting",
    "render_policy_simulator",
    "render_decision_analytics",
]
