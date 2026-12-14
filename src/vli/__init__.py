"""VL-I: evidence-scoped lifting and navigation of pretrained model Grounds."""
from .ground import lift_observation, intention_frontier, verify_ground, verify_frontier
from .realization import run_pinned_decoder, bind_realization, verify_realization
from .workspace import load_workspace_manifest, workspace_status, activate_workspace_paths
from .capability_provider import (
    VLICapabilityProvider,
    RetainedTrajectoryAtlas,
    TIME010_CAPABILITY,
    CLT008_CAPABILITY,
    contains_float,
)

__all__ = [
    "lift_observation", "intention_frontier", "verify_ground",
    "verify_frontier", "run_pinned_decoder", "bind_realization",
    "verify_realization", "load_workspace_manifest", "workspace_status",
    "activate_workspace_paths", "VLICapabilityProvider", "RetainedTrajectoryAtlas",
    "TIME010_CAPABILITY", "CLT008_CAPABILITY", "contains_float",
]
__version__ = "0.1.0"
