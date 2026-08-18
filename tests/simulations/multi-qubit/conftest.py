from __future__ import annotations

import sys
from pathlib import Path


SOURCE_DIRECTORY = Path(__file__).resolve().parents[3] / "src/simulations/multi-qubit"
sys.path.insert(0, str(SOURCE_DIRECTORY))
