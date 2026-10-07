#!/bin/sh
# TEMPLATE - fill the <...> parts from the starter-kit README (flag names differ between builds).
# Goal: one NO-PREFETCH run per trace that dumps instruction-tagged L2/LLC accesses.
set -e
KIT=${KIT:?path to starter kit}
OUT=${OUT:?output dir for dumps}
while IFS=, read -r bench trace_id trace_path rest; do
  [ "$bench" = benchmark ] && continue
  echo "dump $bench $trace_id"
  # <starter-kit run script> --config "$KIT/<no_prefetch_config>" --trace "$trace_path" \
  #     --dump-accesses "$OUT/${bench}_${trace_id}.llc.csv.xz"  <warmup/sim-instr flags from the kit>
done < configs/manifest.csv
