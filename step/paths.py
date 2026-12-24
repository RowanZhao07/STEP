"""Resolve project defaults independently of the caller's working directory."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "dinov3-pspnet"


def _location(variable, default):
    """Resolve relative environment settings from the checkout, even in subprocesses."""
    value = os.environ.get(variable)
    if not value:
        return default
    return (ROOT / Path(value).expanduser()).resolve()


DATA = _location("VOC_ROOT", ROOT / "data")
WEIGHTS = _location("DINOV3_WEIGHTS", ROOT / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth")
RUN_ROOT = _location("STEP_RUNS_ROOT", ROOT / "runs")
RUNS = RUN_ROOT / "step640"
RESULTS = ROOT / "results" / "voc640"
