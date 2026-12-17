"""City-specific post-PPT branches with Unified weighted fusion.

s_j = w_z z_j + w_D D_j + w_F F(x,j) + w_M M[u,j]

Switches default OFF. Osaka untouched. Backbone and branches train separately;
ranking uses raw weighted sum (no per-branch softmax / truncation).
"""

from src.city_branch.fusion import CityBranchState, city_branch_enabled, load_city_branch, resolve_fusion_weights, save_city_branch
from src.city_branch.fusion_weights import combine, interpolate, read_weights, validate
from src.city_branch.runtime import apply_city_branch

__all__ = [
    "CityBranchState",
    "apply_city_branch",
    "city_branch_enabled",
    "combine",
    "interpolate",
    "load_city_branch",
    "read_weights",
    "resolve_fusion_weights",
    "save_city_branch",
    "validate",
]
