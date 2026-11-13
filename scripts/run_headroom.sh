#!/bin/sh
# TEMPLATE: ChampSim no-prefetch and ideal-memory runs, one job per trace.
# Fill BIN_* from the starter kit. The ideal-memory binary is built from a
# configuration in which every LLC access hits (kit README); do not hand-patch
# the simulator (research plan, Section 6.1).
set -eu
WARMUP=${G1_WARMUP:?set G1_WARMUP}
SIM=${G1_SIM_INSTR:-200000000}
BIN_NOPF=${BIN_NOPF:-bin/champsim_nopf}
BIN_IDEAL=${BIN_IDEAL:-bin/champsim_ideal}
OUT=${OUT:-champsim_out}
mkdir -p "$OUT"
tail -n +2 configs/manifest.csv | while IFS=, read -r bench tid cat split stream cpath trace; do
  for v in nopf ideal; do
    eval BIN=\$BIN_$(echo $v | tr a-z A-Z)
    echo "$BIN --warmup-instructions $WARMUP --simulation-instructions $SIM $trace > $OUT/${bench}_${tid}_$v.log"
    # sbatch --wrap "..."  # one cluster job per (trace, variant)
  done
done
