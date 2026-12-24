"""aireliance: reliance metrics, pilot-based planning and power simulation for human-AI reader studies.

Research and education use only. Not a medical device.
"""

from .design import (
    assurance,
    d_confidence_interval,
    n_per_group_normal,
    n_per_group_t,
    pilot_planning_simulation,
    power_t,
    sd_from_ci,
    welch_from_summary,
)
from .implied import implied_following, implied_sensitivity
from .metrics import (
    RelianceSummary,
    change_decomposition,
    identity_check,
    oracle_bounds,
    reliance_summary,
    split_from_changes,
    switch_table,
)
from .simulate import TrialDesign, power, simulate_trial

__version__ = "1.0.0"

__all__ = [
    "RelianceSummary",
    "TrialDesign",
    "assurance",
    "change_decomposition",
    "d_confidence_interval",
    "identity_check",
    "implied_following",
    "implied_sensitivity",
    "n_per_group_normal",
    "n_per_group_t",
    "oracle_bounds",
    "pilot_planning_simulation",
    "power",
    "power_t",
    "reliance_summary",
    "sd_from_ci",
    "simulate_trial",
    "split_from_changes",
    "switch_table",
    "welch_from_summary",
]
