"""Reader for the instruction-tagged L2/LLC access dumps (CSV/CSV.xz/Parquet).
Adapt cfg.STREAM_COLS / cfg.DEMAND_TYPES to the starter-kit format; never guess."""
import numpy as np
import pandas as pd
from . import config as cfg


def _chunks(path, usecols, chunksize=5_000_000):
    if str(path).endswith(".parquet"):
        yield pd.read_parquet(path, columns=usecols)
    else:                                   # pandas infers .xz/.gz from the extension
        yield from pd.read_csv(path, usecols=usecols, chunksize=chunksize)


def load_stream(path, level=cfg.LLC_LEVEL, warmup=None, cols=None):
    """Return (lines, window_ids, pcs): demand accesses at `level`, after warm-up.
    window_id = (inst - warmup) // WINDOW  (rule 6.2: identical windows)."""
    warmup = cfg.get_warmup() if warmup is None else warmup
    c = dict(cfg.STREAM_COLS if cols is None else cols)
    use = [v for k, v in c.items() if v is not None and (k != "level" or level is not None)]
    L, W, P = [], [], []
    last_inst = -1
    for ch in _chunks(path, use):
        if level is not None:
            ch = ch[ch[c["level"]] == level]
        ch = ch[ch[c["type"]].astype(str).str.upper().isin(cfg.DEMAND_TYPES)]
        inst = ch[c["inst"]].to_numpy(np.int64)
        if len(inst) == 0:
            continue
        if inst[0] < last_inst or np.any(np.diff(inst) < 0):
            raise ValueError("dump is not ordered by instruction count")
        last_inst = inst[-1]
        keep = inst >= warmup
        inst = inst[keep]
        if c.get("line"):
            line = ch[c["line"]].to_numpy(np.int64)[keep]
        else:
            line = (ch[c["addr"]].to_numpy(np.uint64) >> np.uint64(cfg.LINE_SHIFT)).astype(np.int64)[keep]
        pc = ch[c["pc"]].to_numpy(np.int64)[keep] if c.get("pc") else np.zeros(len(inst), np.int64)
        L.append(line); W.append((inst - warmup) // cfg.WINDOW); P.append(pc)
    if not L:
        raise ValueError(f"no demand accesses found in {path}")
    return np.concatenate(L), np.concatenate(W), np.concatenate(P)
