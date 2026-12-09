# Revision: Reinforced-GAN with a utility-only generator

Training and evaluation code for the revised LQ benchmark pipeline based on Algorithms 3.1–3.3.
The model constants (benchmarks, Riccati ground truth, leading order, network classes) are those of
`../DeepEquilibriumModels.py`; the code here only replaces the training algorithm.

## What changed relative to the original pipeline

| | original (`DeepEquilibriumModels.py`) | revision (`Revision/`) |
|---|---|---|
| generator loss | utility + action regularization + clearing penalty $C^{\mathrm{gen}}$ | each agent's utility only, weights $\omega_n=(\max_m\lvert\xi_m\rvert/\lvert\xi_n\rvert)^2$ |
| prices in the generator step | differentiated through | evaluated along the current states and held fixed (price taking) |
| adjoint | cumulative adjoint residual in the discriminator | computed in the discriminator at the current prices (cross-fitted regression, Algorithm 3.3) |
| clearing condition | actual trades (generator) | trades implied by the first-order conditions, $\sum_n I_n(\widehat Y^{+}_n)$ (discriminator) |
| controls | $N-1$ networks, $\dot\varphi_N=-\sum_{n<N}\dot\varphi_n$ (`clearing_known=True`) | all $N$ trading rates are network outputs |

The clearing penalty survives only as an initialization device in the 3/2-power benchmarks (annealed to zero, see
"Why the penalty is annealed" below). The benchmark table uses a final utility-only generator refit at the final prices and reports a finite-step best-response diagnostic.

## Files

| file | purpose |
|---|---|
| `rgan.py` | the revised algorithm: simulation, generator step (Algorithm 3.2), discriminator step (Algorithm 3.3), evaluation, best-response check |
| `train.py` | trains one benchmark with the benchmark protocol below; resumable |
| `evaluate.py` | the benchmark table from checkpoints → `Tables/revision_table.{csv,tex}` |
| `plot.py` | figures → `Plots/comp_round=1_{phi_dot,phi,sigma,mu}_{case}.png` (same names and style as `../Plots`) |
| `compare_aonly.py` | M2 comparison: Algorithm 3.3 versus the $a$-only discriminator on M2 → `Tables/aonly_table.{csv,tex}` |
| `run_all.sh` | table + figures from the companion checkpoints |
| `reproduce_from_scratch.sh` | trains all five benchmarks from scratch, then the table and the figures |
| `checkpoints/` | the networks behind the reported numbers (see below) |

## Requirements

Use Python 3 with `torch numpy scipy pandas matplotlib tqdm pytz`. The revision runs on CPU with one thread per process.
Set `CUDA_VISIBLE_DEVICES=""` before running the commands if GPUs are visible in your environment. The ten-agent evaluations need
about 2 GB of memory per worker: on a small machine, or next to running trainings, use `python3 evaluate.py --jobs 1`.

## Reproduce the table and the figures

Extract the companion checkpoint archive into `Revision/` so that `checkpoints/M1.pt` through
`checkpoints/M5.pt` are available. The archive also contains the starting checkpoint for the M2
A-only comparison. Alternatively, train the five benchmarks from scratch using the commands below.

```bash
cd Revision
bash run_all.sh --fast     # a few minutes: the benchmark table without the best-response check, and all figures
bash run_all.sh            # ~1 h on 2 cores: the benchmark table with the best-response check
```

`evaluate.py` computes the benchmark table from `checkpoints/M1.pt ... M5.pt`. Small numerical differences can occur across runtimes.

Figures (one simulated path of the evaluation paths, seed 0):

| case | series | agents |
|---|---|---|
| `10agents_power2` | M2 (learned drift), M1 (known drift), Riccati ground truth | 2, 4 |
| `2agents_power1.5` | M4 (learned drift), M3 (known drift), leading order at $\lambda_{\mathrm{eff}}=q\lambda/2$ | 1, 2 |
| `10agents_power1.5` | M5 (learned drift), frictionless equilibrium (not in the trading-rate panel) | 2, 4 |

## Train

Everything from scratch (all five benchmarks, then the benchmark table and the figures; about 15 h with two parallel trainings,
resumable by rerunning the same command):

```bash
cd Revision
bash reproduce_from_scratch.sh --jobs 2 --out runs     # -> runs/<bench>.pt, runs/Tables/, runs/Plots/
```

One benchmark at a time:

```bash
python3 train.py --bench M4 --quick --out runs/smoke_M4                       # smoke test, a few minutes
python3 train.py --bench M2 --seed 1 --out runs/M2                            # full protocol -> runs/M2.pt
python3 train.py --bench M5 --seed 1 --out runs/M5 --time-budget 6900         # stop after ~2 h; rerun to resume
python3 evaluate.py --ckpt-dir runs --out runs/Tables --jobs 1                # needs runs/M1.pt ... runs/M5.pt
python3 plot.py --ckpt-dir runs --out runs
```

Benchmark protocol. Generator 1000 paths per step; discriminator 3000 paths (1000 with known drift);
$w_P=\mathrm{sg}(30\,C_0/P_0)$ calibrated on the first discriminator batch; after the rounds, a final generator refit
(5000 steps, learning rate $10^{-3}$, $10^{-4}$ after 2500 steps) and a best-response check (2000 steps against the
frozen final prices).

| benchmark | rounds | clearing penalty in the generator | clearing normalization |
|---|---|---|---|
| M1 | 8 (`short`) | none | (known drift: no clearing term) |
| M2 | 12 (`long12a`) | none | absolute |
| M3 | 8 (`short`) | $\kappa=1$ in rounds 1–3 | (known drift) |
| M4, M5 | 12 (`long12a`) | $\kappa=1,0.1,0.01,0$ in rounds 1–6, 7–8, 9–10, 11–12 | relative |

Approximate run times on one CPU thread: M1 and M3 about 1.5 h; M2 about 8–9 h; M4 about 6 h; M5 about 10 h.
`--quick` runs two short rounds of every phase type and is meant only to check the installation.

The penalty $\kappa$ in the table is the code's coefficient $C^{\mathrm{gen}}$ of the earlier implementation's clearing
term, $\frac1T\mathbb E\int_0^T\|\frac1N\sum_n\dot\varphi_{n,t}\|^2dt$, added to the normalized utility loss; in the
notation of the appendix theorem on clearing penalties it corresponds to $\kappa=2C^{\mathrm{gen}}/N$.

Further options of `train.py` (used for the diagnostics of the revision, not for the reported numbers):
`--kappa SPEC` (override the penalty schedule, e.g. `0x12`), `--price-init frictionless` (start the discriminator at
the frictionless prices), `--wP` (fix the price weight), `--hold LRxK,...` and `--append GLR/DLRxK` (extra rounds,
the latter with separate generator and discriminator rates), `--final-lr` (rate of the final refit),
`--keep-rounds` (keep the state after every round).

### Why the penalty is annealed

* Cold start: for $q=3/2$ the implied trade is $I(y)\propto(y/\lambda)^2$, so the clearing term is quartic in the adjoint
  and its gradient vanishes at $\sigma=\mu=0$; with random price networks and $C^{\mathrm{gen}}=0$ throughout, M4
  diverges in the second round.
* Without the penalty but from the frictionless prices, training is stable but slow: after 13–18 rounds the relative
  clearing error is still 1.3% (M4) and 1.5% (M5, whose volatility stays at the frictionless level).
* Keeping the penalty to the end is not an option: the generator's trades then clear by construction and the actual
  clearing error no longer measures the price error. For the previous version's networks ($C^{\mathrm{gen}}=1$
  throughout), the clearing error is $1.8\times10^{-5}$ (M2) and $1.1\times10^{-4}$ (M5), but the best responses to the
  same prices give $1.2\times10^{-2}$ and $0.75$.
* By the appendix theorem on clearing penalties, a penalty does not change the clearing fixed points; the last rounds,
  the final refit and the best-response check use $C^{\mathrm{gen}}=0$.

## Checkpoints and their provenance

| file | used for | how it was produced |
|---|---|---|
| `M1.pt` … `M5.pt` | the benchmark table and all figures | `train.py --bench <M> --seed 1`, the commands of `reproduce_from_scratch.sh` |
| `M2_previous_version.pt` | start of the M2 comparison | networks of the previous version ($C^{\mathrm{gen}}=1$ throughout) |

All five networks behind the reported numbers were trained from random initialization by `train.py` with its default
protocol (the table above) and seed 1; nothing was changed by hand during a run. Every phase draws its own seed, so a
run stopped by `--time-budget` and resumed is the same as an uninterrupted one (M2, M4 and M5 were trained in several
such pieces). A rerun on another machine can differ in later digits through floating-point reductions; on this
machine the first round of the M1, M2 and M3 runs was rerun and agrees with the logs to all printed digits.

The final refit (learning rate $10^{-3}$, then $10^{-4}$) after rounds at $10^{-4}$ moves the generator slightly: the
generator's own clearing error $\overline R_{\mathrm{trade}}$ after round 12 is $1.8\times10^{-2}$ (M4) and
$4.9\times10^{-3}$ (M5), after the refit $2.6\times10^{-2}$ for both. A refit at $10^{-4}$ throughout
(`--final-lr 1e-4`, from the state after round 12) gives $2.0\times10^{-2}$ and $8.0\times10^{-3}$; the reported
numbers use the default.

## Notes

* Cost convention. The code writes the trading cost as $\frac{\lambda_{\mathrm{run}}}{2}|\dot\varphi|^q$ with
  $\lambda_{\mathrm{run}}=10^{-2}$ (`LAM` in `../DeepEquilibriumModels.py`). In the paper's convention
  $\frac{\lambda}{q}|\dot\varphi|^q$ this is $\lambda=\frac q2\lambda_{\mathrm{run}}$: $\lambda=10^{-2}$ for $q=2$ (M1, M2)
  and $\lambda=7.5\times10^{-3}$ for $q=3/2$ (M3, M4, M5). The first-order condition $I(y)=\mathrm{sign}(y)|y/\lambda|^{1/(q-1)}$
  and the leading-order reference use this $\lambda$: the leading-order volatility of M3/M4 is $1.0612$ ($1.0721$ if
  $\lambda=10^{-2}$ were plugged in instead).
* Identification near $t=0$. The adjoint entering the trade at $t_k$ contains the prices at $t_{k+1},\ldots,t_{K-1}$
  only, so $(\mu_{t_k},\sigma_{t_k})$ enter the clearing conditions of earlier times. $\mu_{t_0}$ is pinned by the
  clearing condition at $t_0$ (the anchor in `rgan.dis_phase`); $\sigma_{t_0}$ enters only the terminal-price error,
  and $(\mu_{t_1},\sigma_{t_1})$ only the condition at $t_0$. The learned prices at the first two grid points are
  therefore weakly identified (e.g. the learned drift of M4 is within 1–2% of the leading order from $t=0.02T$ on, but
  not at $t_0,t_1$); time averages are the robust summary.
* `controls()` and `prices()` follow the original simulation: one network per time step, input
  $(\varphi_1-\bar\varphi_1,\ldots,\varphi_N-\bar\varphi_N,B_t,1)$, holdings updated by $\varphi_{t+\Delta t}=\varphi_t+a_t\Delta t$.
* The discriminator's conditional expectations: two folds, ridge parameter $10^{-3}$ times the fold size with an
  unpenalized intercept, features $(1,u,u^2)$ of the standardized state; the conditional expectations of the fitted
  adjoint over the Gaussian increment are exact for the fitted polynomial basis.
* The best-response check retrains a copy of the generator with the prices evaluated along the states of the
  original controls, so that a deviation cannot move them, and reports the largest relative utility gain.
