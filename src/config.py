"""Central configuration. Every schema or machine assumption lives here.

Items marked CHECK must be confirmed against the starter kit / project leads
before any real number is produced (research plan, Section 10).
"""
import os

# ---- Address and window geometry -------------------------------------------
LINE_BITS = 6                                            # 64-byte lines (addr >> 6)
WINDOW = int(os.environ.get("G1_WINDOW", 1_000_000))     # instructions per window
WARMUP = int(os.environ.get("G1_WARMUP", 50_000_000))             # CHECK: warm-up instructions

# ---- LLC geometry ----------------------------------------------------------
LLC_WAYS = int(os.environ.get("G1_WAYS", 16))            # CHECK: associativity
# Sizes in bytes. G1_LLC_SCALE divides every size (synthetic runs use 32).
_SCALE = int(os.environ.get("G1_LLC_SCALE", 1))
LLC_SIZES = {
    "1mb": (1 << 20) // _SCALE,
    "2mb": (2 << 20) // _SCALE,
    "4mb": (4 << 20) // _SCALE,
}
BASE_SIZE = "2mb"                                        # CHECK: ChampSim base config

# ---- Set sampling ----------------------------------------------------------
SAMPLE_SETS = int(os.environ.get("G1_SAMPLE_SETS", 0))   # 0 = simulate every set
SAMPLING_ERROR_MAX_PP = 2.0                              # max |error| in pct points

# ---- Reuse distance --------------------------------------------------------
REUSE_RATE = float(os.environ.get("G1_REUSE_RATE", 1.0)) # 1.0 exact, 0.01 SHARDS

# ---- Predictors ------------------------------------------------------------
PRED_TABLE_BITS = 20                                     # 2^20-entry direct-mapped

# ---- Headroom thresholds ---------------------------------------------------
NO_HEADROOM_ABS = 0.005      # LRU-OPT miss-rate gap below 0.5 pp => "no headroom"
LRU_VS_CHAMPSIM_TOL = 0.15   # placeholder; justify in the report
MPKI_FILTER = 1.0            # analysis C "MPKI >= 1" share

# ---- Stream schema (CHECK against dump README) -----------------------------
STREAM_COLS = ["inst", "pc", "addr", "type"]
DEMAND_TYPES = {"LOAD", "RFO"}       # writebacks and prefetches are excluded
LLC_LEVEL = "LLC"

# ---- ChampSim per-window output (CHECK) ------------------------------------
# Maps the kit's column names (keys) to the canonical names used downstream.
# cycles_nopf / cycles_ideal come from the two runs joined per window.
CHAMPSIM_COLS = {"window_id": "window_id", "instructions": "instructions",
                 "cycles_nopf": "cycles_nopf", "cycles_ideal": "cycles_ideal",
                 "llc_load_miss": "llc_load_miss"}

# ---- Oracle-prefetch proxy -------------------------------------------------
PROXY_LOOKBACK = 2000        # accesses
PROXY_NEIGHBOR = 4           # +/- lines

SEED = 1234
