#!/bin/bash
# Reproduce the tables of Section 4 and Appendix D and the figures of Section 4 from the shipped checkpoints.
#   bash run_all.sh          # table with the best-response check (~1 h on 2 cores) + figures (~1 min)
#   bash run_all.sh --fast   # table without the best-response check (~1 min) + figures
set -e
cd "$(dirname "$0")"
if [ "$1" == "--fast" ]; then
  python3 evaluate.py --br-steps 0
else
  python3 evaluate.py
fi
python3 paper_tables.py
python3 plot.py
echo "Tables:  Tables/paper_tables.tex (with captions and labels), Tables/revision_table.csv"
echo "Figures: Plots/comp_round=1_{phi_dot,phi,sigma,mu}_{10agents_power2,2agents_power1.5,10agents_power1.5}.png"

# Training from scratch (the shipped checkpoints are exactly these runs; ~15 h with two parallel trainings,
# resumable by rerunning the same command, see README.md):
#   bash reproduce_from_scratch.sh --jobs 2 --out runs      # -> runs/M1.pt ... M5.pt, runs/Tables, runs/Plots
# Section 4.4 (adjoint vs a-only discriminator on M2): Table tab:aonly from the shipped outputs in about a minute,
# or the full comparison (~3 h per arm, both arms in parallel):
#   python3 compare_aonly.py --table-only
#   python3 compare_aonly.py --identity-steps 500
#   python3 compare_aonly.py
