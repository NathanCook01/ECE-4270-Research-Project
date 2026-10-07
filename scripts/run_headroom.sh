#!/bin/sh
# TEMPLATE - two CONTINUOUS ChampSim runs per trace: no prefetcher, and ideal memory.
# Each must write the shared per-window result file (window_id, instructions, cycles, ipc, llc_mpki, ...).
set -e
KIT=${KIT:?path to starter kit}
OUT=${OUT:?output dir for ChampSim per-window results}
while IFS=, read -r bench trace_id trace_path rest; do
  [ "$bench" = benchmark ] && continue
  # <starter-kit run script> --config "$KIT/<no_prefetch_config>" --trace "$trace_path" --out "$OUT/${bench}_${trace_id}.noprefetch.csv"
  # <starter-kit run script> --config "$KIT/<ideal_memory_config>" --trace "$trace_path" --out "$OUT/${bench}_${trace_id}.ideal.csv"
done < configs/manifest.csv
