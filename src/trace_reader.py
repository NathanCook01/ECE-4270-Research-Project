"""Raw ChampSim trace reader (classic 64-byte records, xz-compressed).
VERIFY the record layout against trace_instruction.h of the pinned build!"""
import lzma
import numpy as np
from . import config as cfg

RECORD = np.dtype([
    ("ip", "<u8"),
    ("is_branch", "u1"), ("taken", "u1"),
    ("dst_reg", "u1", 2), ("src_reg", "u1", 4),
    ("dst_mem", "<u8", 2), ("src_mem", "<u8", 4),
])
assert RECORD.itemsize == 64, "record layout must be 64 bytes"


def _read_exact(f, nbytes):
    parts, got = [], 0
    while got < nbytes:
        b = f.read(nbytes - got)
        if not b:
            break
        parts.append(b)
        got += len(b)
    return b"".join(parts)


def count_instructions(path) -> int:
    """Week-1 checkpoint: compare with ChampSim's instruction count for the same trace."""
    n = 0
    with lzma.open(path, "rb") as f:
        while True:
            b = f.read(RECORD.itemsize * 1_000_000)
            if not b:
                break
            n += len(b) // RECORD.itemsize
    return n


def iter_windows(path, warmup=None, window=None):
    """Yield (window_id, records) for every FULL window after warm-up.
    The trailing partial window is dropped (a window is exactly `window` instructions)."""
    warmup = cfg.get_warmup() if warmup is None else warmup
    window = cfg.WINDOW if window is None else window
    with lzma.open(path, "rb") as f:
        left = warmup                                   # discard warm-up
        while left > 0:
            b = _read_exact(f, min(left, 1_000_000) * RECORD.itemsize)
            if not b:
                return
            left -= len(b) // RECORD.itemsize
        wid = 0
        while True:
            b = _read_exact(f, window * RECORD.itemsize)
            if len(b) < window * RECORD.itemsize:
                return
            yield wid, np.frombuffer(b, dtype=RECORD)
            wid += 1


def mem_refs(recs):
    """Return dict of arrays (time-ordered): pc, line (int64), is_load (bool).
    Loads = non-zero src_mem; stores = non-zero dst_mem.  Order inside an instruction: loads first."""
    out_pc, out_line, out_ld, out_i = [], [], [], []
    for field, is_load in (("src_mem", True), ("dst_mem", False)):
        arr = recs[field]
        rows, cols = np.nonzero(arr)
        addr = arr[rows, cols]
        out_pc.append(recs["ip"][rows].astype(np.int64))
        out_line.append((addr >> np.uint64(cfg.LINE_SHIFT)).astype(np.int64))
        out_ld.append(np.full(len(rows), is_load))
        out_i.append(rows.astype(np.int64) * 2 + (0 if is_load else 1))   # stable order key
    pc, line, ld, key = map(np.concatenate, (out_pc, out_line, out_ld, out_i))
    order = np.argsort(key, kind="stable")
    return dict(pc=pc[order], line=line[order], is_load=ld[order])
