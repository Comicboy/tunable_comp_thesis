"""Changes to the supervisor's finger-retargeting config, kept as a small overrides file.

His solver config (config/retarget/adaptive_hand2_right.yaml in his repo, read by the vendor's
wuji_retargeting) is used unchanged; what we change lives in our own short yaml with only the changed
keys, e.g. config/real/retarget_balazs.yaml:

    retarget:
      scaling: 0.9
      thumb_offset_cm: [0.0, -0.8, -1.8]

`merged_config` writes his yaml with these keys replaced into a folder of ours (a temporary one), with
the hand-model paths made absolute: the vendor resolves relative paths against the yaml's own folder,
so a plain copy elsewhere would not find the URDF. Used by record_real.py (--retarget-overrides) and
scripts/real/retarget_replay.py (its variants), so a variant tested offline is exactly what runs live.
"""

from __future__ import annotations

from pathlib import Path

import yaml


def flatten(tree: dict, prefix: str = "") -> dict[str, object]:
    """{'retarget': {'pinch_thresholds': {'index': {'d1': 2}}}} -> {'retarget.pinch_thresholds.index.d1': 2}."""
    out = {}
    for key, value in tree.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, dotted + "."))
        else:
            out[dotted] = value
    return out


def load_overrides(path: str | Path) -> dict[str, object]:
    """An overrides yaml -> dotted keys. Only `retarget.` and `optimizer.` keys are allowed."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    flat = flatten(data)
    bad = [k for k in flat if not k.startswith(("retarget.", "optimizer."))]
    if bad:
        raise ValueError(f"{path}: keys must be under retarget: or optimizer:, got {bad}")
    return flat


def merged_config(base_yaml: str | Path, overrides: dict[str, object], folder: str | Path,
                  name: str = "retarget") -> Path:
    """His yaml with the overrides applied, written to folder/name.yaml (hand-model paths absolute)."""
    base_yaml = Path(base_yaml).resolve()
    cfg = yaml.safe_load(base_yaml.read_text())
    for key in ("urdf_path", "mjcf_path"):
        p = (cfg.get("optimizer") or {}).get(key)
        if p and not Path(p).is_absolute():
            cfg["optimizer"][key] = str((base_yaml.parent / p).resolve())
    for dotted, value in overrides.items():
        node = cfg
        *path, leaf = dotted.split(".")
        for k in path:
            node = node.setdefault(k, {})
        node[leaf] = value
    out = Path(folder) / f"{name}.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out