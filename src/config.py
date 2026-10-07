"""Central configuration.  EVERY value marked CHECK must be verified against the
frozen starter kit before week-2 results are trusted (never use memory/defaults).

The G1_* environment variables below exist only so unit tests can run on tiny
synthetic data.  For real results do NOT override G1_WINDOW / G1_WAYS / G1_LLC_KB.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

WINDOW = int(os.environ.get("G1_WINDOW", 1_000_000))      # frozen by the project leads
LINE_SHIFT = 6                                            # 64-byte lines
WAYS = int(os.environ.get("G1_WAYS", 16))                 # CHECK: LLC associativity in the starter-kit config
_kb = os.environ.get("G1_LLC_KB", "1024,2048,4096")       # CHECK: LLC sizes (KB) of the 1/2/4 MB configs
LLC_KB = dict(zip(("1mb", "2mb", "4mb"), [int(x) for x in _kb.split(",")]))
SAMPLE_SETS = int(os.environ.get("G1_SAMPLE_SETS", 128))  # 0 => simulate every set (no sampling)
SEED = 0

# Access-dump schema.  CHECK against the starter-kit README and edit here only.
STREAM_COLS = dict(inst="inst", level="level", type="type", line="line", addr=None, pc="pc")
LLC_LEVEL = "LLC"                       # value of the level column for LLC accesses (None => no filter)
DEMAND_TYPES = {"LOAD", "RFO"}          # demand = loads + stores(RFO); writebacks/prefetches excluded

# ChampSim per-window output schema.  CHECK against the shared result-file format.
CHAMPSIM_COLS = dict(window_id="window_id", ipc="ipc", mpki="llc_mpki",
                     instructions="instructions", cycles="cycles")

# A window with LRU-OPT miss-rate gap below this (absolute) is reported as "no headroom"
NO_HEADROOM_EPS = 0.005                 # agree this threshold with the project leads


def get_warmup() -> int:
    """Warm-up length in instructions. Must be set explicitly from the starter kit."""
    v = os.environ.get("G1_WARMUP")
    if v is None:
        raise RuntimeError("Set G1_WARMUP (instructions) from the starter-kit config; "
                           "never guess it.")
    return int(v)


def n_sets(label: str) -> int:
    return LLC_KB[label] * 1024 // 64 // WAYS
