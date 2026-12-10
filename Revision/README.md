# Revision: Reinforced-GAN with a utility-only generator

Code, checkpoints, tables and figures for Section 4 and Appendix D of the revised paper.
The model constants (benchmarks, Riccati ground truth, leading order, network classes) are those of
`../DeepEquilibriumModels.py`; the code here only replaces the training algorithm.

## What changed relative to the original pipeline

| | original (`DeepEquilibriumModels.py`) | revision (`Revision/`) |
|---|---|---|
| generator loss | utility + clearing penalty $C^{\mathrm{gen}}$ + terminal mismatch of a forward adjoint | each agent's utility only, weights $\omega_n=(\max_m\lvert\xi_m\rvert/\lvert\xi_n\rvert)^2$ |
| prices in the generator step | differentiated through | evaluated along the current states and held fixed (price taking) |
| adjoint | simulated forward in the generator with a fitted $Z$ | computed in the discriminator at the current prices (cross-fitted regression, Algorithm 3.3) |
| clearing condition | actual trades (generator) | trades implied by the first-order conditions, $\sum_n I_n(\widehat Y^{+}_n)$ (discriminator) |
| controls | $N-1$ networks, $\dot\varphi_N=-\sum_{n<N}\dot\varphi_n$ (`clearing_known=True`) | all $N$ trading rates are network outputs |

The clearing penalty survives only as an initialization device in the 3/2-power benchmarks (annealed to zero, see
"Why the penalty is annealed" below). All reported quantities are computed with $C^{\mathrm{gen}}=0$, after a final
generator refit at the final prices, and pass the best-response check.

## Files

| file | purpose |
|---|---|
| `rgan.py` | the revised algorithm: simulation, generator step (Algorithm 3.2), discriminator step (Algorithm 3.3), evaluation, best-response check |
| `train.py` | trains one benchmark with the protocol of Appendix C; resumable |
| `evaluate.py` | all diagnostics from checkpoints, with the best-response check → `Tables/revision_table.{csv,tex}` |
| `paper_tables.py` | the paper's tables with captions and labels (`tab:quad-10`, `tab:power-2`, `tab:power-10`, `tab:diagnostics`, `tab:comp1`–`tab:comp3`; in the latter the Combo and Deep FBSDE rows are those of the previous version, not rerun; Combo combined the previous subroutines and is not a variant of the revised algorithm) → `Tables/paper_tables.tex` |
| `plot.py` | figures → `Plots/comp_round=1_{phi_dot,phi,sigma,mu}_{case}.{png,pdf,svg}` (same names as `../Plots`; PDF and SVG are vector graphics with editable text) |
| `compare_aonly.py` | Section 4.4: Algorithm 3.3 versus the $a$-only discriminator on M2 → `Tables/aonly_table.{csv,tex}` (Table `tab:aonly`), `Tables/aonly_identity.txt` |
| `run_all.sh` | table + figures from the shipped checkpoints |
| `reproduce_from_scratch.sh` | trains all five benchmarks from scratch, then the table and the figures |
| `checkpoints/` | the networks behind the reported numbers (see below) |

## Requirements

Python 3 with `torch numpy scipy pandas matplotlib tqdm pytz` (as for the original code). Everything runs on CPU,
one thread per process; `rgan.py` hides GPUs so that all tensors live on one device. The ten-agent evaluations need
about 2 GB of memory per worker: on a small machine, or next to running trainings, use `python3 evaluate.py --jobs 1`.

## Reproduce the table and the figures

```bash
cd Revision
bash run_all.sh --fast     # a few minutes: the tables without the best-response check, and all figures
bash run_all.sh            # ~1 h on 2 cores: the tables with the best-response check
```

`evaluate.py` and `paper_tables.py` reproduce the reported table entries to all printed digits from `checkpoints/M1.pt ... M5.pt`.

Figures (one simulated path of the evaluation paths, seed 0):

| case | series | agents |
|---|---|---|
| `10agents_power2` | M2 (learned drift), M1 (known drift), Riccati ground truth | 2, 4 |
| `2agents_power1.5` | M4 (learned drift), M3 (known drift), leading order at $\lambda_{\mathrm{eff}}=q\lambda/2$ | 1, 2 |
| `10agents_power1.5` | M5 (learned drift), frictionless equilibrium (not in the trading-rate panel) | 2, 4 |

## Train

Everything from scratch (all five benchmarks, then the tables and the figures; about 15 h with two parallel trainings,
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

Protocol (Appendix C). Generator 1000 paths per step; discriminator 3000 paths (1000 with known drift);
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
  throughout), the clearing error is $1.8\times10^{-5}$ (M2) and $1.1\times10^{-4}$ (M5), but the trades implied by the
  first-order conditions at the same prices give $1.2\times10^{-2}$ and $0.75$.
* The penalty and its gradient vanish where the trades clear, so it does not change the clearing fixed points; the
  last rounds, the final refit and the best-response check use $C^{\mathrm{gen}}=0$.

## Section 4.4: the $a$-only discriminator

The $a$-only discriminator replaces the clearing term of Algorithm 3.3 by the clearing of the generator's actual
trades. In the discriminator step the generator is frozen. In these benchmarks the network inputs
$(\varphi-\bar\varphi,B_t,1)$ do not involve the learned prices (no wealth component), so the trades do not depend on
the prices, this term has zero gradient in the price parameters, and the weight $C^{\mathrm{dis}}$ has no effect
(with a wealth component in the state the gradient would not vanish, but it would only reflect how the trades of the
frozen controls move with the prices):
`python3 compare_aonly.py --identity-steps 500` gives bitwise identical price parameters for $C^{\mathrm{dis}}=0,1,10$
(`Tables/aonly_identity.txt`). `python3 compare_aonly.py` (about 3 h per arm, both arms in parallel, resumable)
runs both discriminators from `M2_previous_version.pt` with the same random numbers: three rounds, the final refit
and the best-response check. `--table-only` rebuilds the table from the shipped outputs in about a minute.

| | $\overline R_{\mathrm{trade}}$ after rounds 1, 2, 3, final | $\varrho_{\mathrm{Ham}}$ | $\varrho_{\mathrm{cons}}$ | terminal error | gap | RMSE $\mu$ | RMSE $\sigma$ |
|---|---|---|---|---|---|---|---|
| start networks | | | | | | 0.044 | 0.011 |
| Algorithm 3.3 | 1.3e-2, 8.4e-3, 5.6e-3, 4.2e-3 | 0.08% | 5.26% | 9.5e-7 | 0.05 | 0.031 | 0.002 |
| $a$-only | 1.3e-2, 2.9e-2, 7.1e-2, 1.2e-1 | 0.97% | 5.12% | 1.2e-6 | 0.36 | 0.127 | 0.028 |

Both best-response checks find no profitable deviation ($-7.9\times10^{-4}$ and $-7.8\times10^{-4}$), and the
controls are about equally close to the implied trades in both runs: the difference is in the prices.

## Checkpoints and their provenance

| file | used for | how it was produced |
|---|---|---|
| `M1.pt` … `M5.pt` | all tables and figures | `train.py --bench <M> --seed 1`, the commands of `reproduce_from_scratch.sh` |
| `M2_previous_version.pt` | start of Section 4.4 | networks of the previous version ($C^{\mathrm{gen}}=1$ throughout) |
| `aonly/aonly_cmp_adjoint.pt`, `aonly/aonly_cmp_aonly.pt` | Table `tab:aonly` (Section 4.4) | `compare_aonly.py`, from `M2_previous_version.pt` |
| `staged/M2.pt`, `staged/M4.pt`, `staged/M5.pt` | nothing reported (earlier draft of the tables) | staged runs, below |

All five networks behind the reported numbers were trained from random initialization by `train.py` with its default
protocol (the table above) and seed 1; nothing was changed by hand during a run. Every phase draws its own seed, so a
run stopped by `--time-budget` and resumed is the same as an uninterrupted one (M2, M4 and M5 were trained in several
such pieces). A rerun on another machine can differ in later digits through floating-point reductions; on this
machine the first round of the M1, M2 and M3 runs was rerun and agrees with the logs to all printed digits.

`staged/` keeps the networks of an earlier draft of the tables, obtained in stages while the discriminator was being
finalized (M2 from the networks of the previous version, M4 and M5 from an annealed warm start of the generator; then
several rounds with $C^{\mathrm{gen}}=0$ under intermediate versions of the discriminator; finally one round with
Algorithm 3.3, the final refit and the best-response check). They are not used for any reported number and can be
evaluated with `python3 evaluate.py --ckpt-dir checkpoints/staged --bench M2 M4 M5 --out Tables/staged`.
Shipped (from scratch) versus staged:

| | $\varrho_{\mathrm{trade}}$ | $\varrho_{\mathrm{Ham}}$ | $S_0$ | $\mu_0$ | $\sigma_0$ | BR gain |
|---|---|---|---|---|---|---|
| M2, from scratch | 0.13% | 0.03% | 0.3614 | 0.2134 | 1.2403 | $-7.9\times10^{-5}$ |
| M2, staged | 0.08% | 0.01% | 0.3612 | 0.2167 | 1.2475 | $-5.9\times10^{-4}$ |
| M4, from scratch | 1.53% | 1.45% | 0.5081 | 0.5510 | 1.0558 | $-3.2\times10^{-4}$ |
| M4, staged | 0.55% | 0.77% | 0.5048 | 0.5480 | 1.0575 | $-3.1\times10^{-4}$ |
| M5, from scratch | 0.16% | 0.56% | 0.3706 | 0.0025 | 1.0489 | $-8.8\times10^{-5}$ |
| M5, staged | 0.25% | 0.50% | 0.3717 | 0.0011 | 1.0416 | $-3.4\times10^{-4}$ |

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
  adjoint over the Gaussian increment are exact (Section 3.2).
* The best-response check retrains a copy of the generator with the prices evaluated along the states of the
  original controls, so that a deviation cannot move them, and reports the largest relative utility gain. A negative
  value means that 2000 steps of retraining found no profitable deviation; it is evidence, not a proof, of a best
  response.
* Hamiltonian diagnostics (`rgan.table_row`, `rgan.hamiltonian_consistency`, 20000 paths, seed 1). With the adjoint
  $\widehat Y^{+}$ regressed along the learned controls at the learned prices, $\varrho_{\mathrm{Ham}}$ (`rel_ham_clearing`)
  is the clearing error of the implied trades $I_n(\widehat Y^{+}_n)$ relative to the gross trading, and
  $\varrho_{\mathrm{cons}}$ (`rel_cons`) the relative distance of the learned controls from them (the relative versions of
  $R_{\mathrm{Ham}}$ and $R_{\mathrm{cons}}$ in the fixed-point theorem). The implied trades are the best responses only if
  the learned controls are, so $\varrho_{\mathrm{Ham}}$ is not by itself the clearing of the best responses (it was
  labelled $\varrho_{\mathrm{BR}}$ in an earlier draft). $\varrho_{\mathrm{cons}}$ includes the regression error of
  $\widehat Y^{+}$ and the time discretization: for the Riccati controls and prices (M1 setting) it is 2.1% (`paper_tables.py`, caption of
  `tab:diagnostics`).
* Utility column. `J_sum` is $\sum_n J_n$ with $J_n=\mathbb E\sum_k c_{n,k}\Delta t$, the objective of the paper; the
  paper's tables report it. `J` is the normalization of `../DeepEquilibriumModels.py` (`utility_loss_stats`: time
  average divided again by $K$, and by $N$), $J=J_{\mathrm{sum}}/(NKT)$, i.e. $J_{\mathrm{sum}}/200$ for ten agents and
  $J_{\mathrm{sum}}/80$ for two; the previous version of the paper reported `J`, and its Combo and Deep FBSDE rows are rescaled
  accordingly in `paper_tables.py`.
* Cross-fitting. The coefficients applied to a path are fitted on the other fold, but the control variate of that fold
  uses coefficients fitted on the path's own fold, so the regression depends on the path's future through a term of
  order $1/M$ (stated after the adjoint theorem in the paper); a third independent sample for the control variate would
  remove it. `python check_crossfit.py` (about 5 minutes on 2 cores, writes `Tables/crossfit_check.json`) compares the
  two versions at the final networks: $\widehat Y^{+}$ changes by 0.13% to 0.53% (root mean square), less in each
  benchmark than reassigning the paths to the two folds (0.14% to 0.96%), and $\varrho_{\mathrm{Ham}}$,
  $\varrho_{\mathrm{cons}}$ change by at most 0.15 percentage points.
