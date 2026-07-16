"""Model builders."""

from __future__ import annotations

from typing import Any, Mapping

from .h3former import H3Former


def _get(config: Mapping[str, Any], path: str, default: Any = None) -> Any:
    cur: Any = config
    for part in path.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur


def build_model_from_config(config: Mapping[str, Any]) -> H3Former:
    image_size = int(_get(config, "dataset.image_size", _get(config, "data.img_size", 448)))
    num_classes = int(_get(config, "model.num_classes", _get(config, "dataset.num_classes", 200)))
    drop_path = float(_get(config, "model.drop_path", 0.2))
    hierarchy_levels = tuple(_get(config, "hhcl.hierarchy_levels", (16, 8, 4, 2, 1)))
    return H3Former(
        img_size=image_size,
        num_classes=num_classes,
        drop_path_rate=drop_path,
        hhcl_alpha=float(_get(config, "hhcl.alpha", 1.0)),
        hhcl_curvature=float(_get(config, "hhcl.curvature", 0.1)),
        hhcl_temperature=float(_get(config, "hhcl.temperature", 0.1)),
        hhcl_omega_h=float(_get(config, "hhcl.omega_h", 0.1)),
        hhcl_omega_e=float(_get(config, "hhcl.omega_e", 0.1)),
        hhcl_omega_p=float(_get(config, "hhcl.omega_p", 0.1)),
        hhcl_hierarchy_levels=hierarchy_levels,
    )
