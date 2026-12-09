#!/bin/bash
# Reproduce the revised benchmark table and figures from the companion checkpoints.
#   bash run_all.sh          # table with the best-response check (~1 h on 2 cores) + figures (~1 min)
#   bash run_all.sh --fast   # table without the best-response check (~1 min) + figures
set -e
cd "$(dirname "$0")"
if [ "$1" == "--fast" ]; then
  python3 evaluate.py --br-steps 0
else
  python3 evaluate.py
fi
python3 plot.py
echo "Table:   Tables/revision_table.csv, Tables/revision_table.tex"
echo "Figures: Plots/comp_round=1_{phi_dot,phi,sigma,mu}_{10agents_power2,2agents_power1.5,10agents_power1.5}.png"

# Training from scratch (the companion checkpoints use this protocol; ~15 h with two parallel trainings,
# resumable by rerunning the same command, see README.md):
#   bash reproduce_from_scratch.sh --jobs 2 --out runs      # -> runs/M1.pt ... M5.pt, runs/Tables, runs/Plots
# M2 comparison (adjoint vs A-only discriminator, ~3-4 h per arm):
#   python3 compare_aonly.py --identity-steps 300
#   python3 compare_aonly.py
