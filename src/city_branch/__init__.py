"""City-specific post-PPT score branches (Tokyo Depart, Beijing tree+pref).

Switches default OFF in configs/city.yaml. Backbone and branches train separately;
at ranking time scores are added directly (no per-branch softmax / truncation).

Tokyo:  s = D(x) + tokyo_depart_ppt_scale * z
Beijing: s = z + F(x,j) + M[u,j]
"""

from src.city_branch.fusion import CityBranchState, city_branch_enabled, load_city_branch, save_city_branch
from src.city_branch.runtime import apply_city_branch

__all__ = [
    "CityBranchState",
    "apply_city_branch",
    "city_branch_enabled",
    "load_city_branch",
    "save_city_branch",
]
