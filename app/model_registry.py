from pathlib import Path

import yaml


def load_registry(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        registry = yaml.safe_load(handle) or {}
    if not isinstance(registry.get("models"), list):
        raise ValueError("models/registry.yaml must contain a models list")
    return registry


def enabled_model(registry: dict, role: str = "player") -> dict:
    for model in registry["models"]:
        if model.get("enabled") and model.get("role") == role:
            return model
    raise ValueError(f"No enabled model for role {role!r}")
