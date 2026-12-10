#!/bin/bash
# Train all five benchmarks from scratch with the protocol of Appendix C, then the tables and the figures of Section 4.
#
#   bash reproduce_from_scratch.sh                 # 2 trainings in parallel, results in runs/
#   bash reproduce_from_scratch.sh --jobs 3 --out runs_seed1
#   bash reproduce_from_scratch.sh --quick --out runs_quick   # smoke test of the whole pipeline (~20 min)
#
# Wall time with 2 jobs: about 15 h (one CPU thread per training: M5 ~10 h, M2 ~9 h, M4 ~6 h, M1 and M3 ~1.5 h each),
# plus about 1 h for the table with the best-response check. Every training is resumable: if the script is interrupted,
# rerun the same command; finished benchmarks are skipped and unfinished ones continue from <out>/<bench>_state.pt.
# Outputs: <out>/<bench>.pt (checkpoints), <out>/<bench>.csv and .log (training logs), <out>/Tables/revision_table.{csv,tex},
# <out>/Plots/comp_round=1_{phi_dot,phi,sigma,mu}_{case}.png.
set -e
cd "$(dirname "$0")"
OUT=runs
JOBS=2
QUICK=""
BR=2000
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT=$2; shift 2 ;;
    --jobs) JOBS=$2; shift 2 ;;
    --quick) QUICK="--quick"; BR=20; shift ;;
    *) echo "unknown option: $1"; exit 1 ;;
  esac
done
mkdir -p "$OUT"
export OUT QUICK

train_one() {
  if grep -q "^DONE" "$OUT/$1.log" 2>/dev/null; then
    echo "$1: already trained"
    return 0
  fi
  echo "$1: training (log: $OUT/$1.log)"
  python3 train.py --bench "$1" --seed 1 --keep-rounds $QUICK --out "$OUT/$1" >> "$OUT/$1.log" 2>&1
  grep -q "^DONE" "$OUT/$1.log" && echo "$1: done"
}
export -f train_one

# longest first, so that the parallel jobs finish at about the same time
printf "%s\n" M5 M2 M4 M1 M3 | xargs -P "$JOBS" -I{} bash -c 'train_one {}'

python3 evaluate.py --ckpt-dir "$OUT" --out "$OUT/Tables" --jobs 1 --br-steps "$BR"
python3 paper_tables.py --ckpt-dir "$OUT" --out "$OUT/Tables"
python3 plot.py --ckpt-dir "$OUT" --out "$OUT"
echo "Tables:  $OUT/Tables/paper_tables.tex, $OUT/Tables/revision_table.csv"
echo "Figures: $OUT/Plots/"
