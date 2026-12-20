"""Load the published mitten memory checks and map their interactions to CNOTs."""

import json
from pathlib import Path

import numpy as np

from .css import CSSCode, Layer

DATA = Path(__file__).with_name("data") / "mitten"
INSTANCES = ("150_30_10", "200_40_12", "300_60_14")


def mitten(instance: str) -> CSSCode:
    """Preserve the published layer order within the X and Z halves of a round."""
    if instance not in INSTANCES:
        raise ValueError(f"unsupported mitten instance {instance}")
    path = DATA / instance
    schedule = json.loads((path / "hook_free_SE_cycle_schedule.json").read_text())
    n, k, d = map(int, instance.split("_"))
    if [schedule["code"][key] for key in ("n", "k", "d")] != [n, k, d]:
        raise ValueError("schedule does not match instance")
    layers: list[Layer] = []
    for basis in ("X", "Z"):
        for group in schedule[f"{basis}_layers"]["layers"]:
            layer: Layer = []
            for move in group["moves"]:
                for check, data in move["cz_gates"]:
                    layer.append((n + check, data) if basis == "X" else (data, n + 2 * k + check))
            layers.append(layer)
    hx, hz, lx, lz = [
        np.load(path / f"{name}.npy", allow_pickle=False).astype(np.uint8)
        for name in ("Hx", "Hz", "Lx", "Lz")
    ]
    if lx.shape != (k, n) or hx.shape != hz.shape or hx.shape != (2 * k, n):
        raise ValueError("invalid mitten dimensions")
    return CSSCode(hx, hz, lx, lz, layers)
