# Reinforced-GAN for market equilibrium models

Code for *Generative Market Equilibrium Models with Stable Adversarial Learning via Reinforcement Link*
by Anastasis Kratsios, Xiaofei Shi, Qiang Sun and Zhanhao Zhang.

Reinforced-GAN computes equilibria of markets in which $N$ agents trade a risky asset subject to trading costs.
The generator learns each agent's trading rate as a best response to the current price dynamics: the discriminator's
weights are frozen and the price gradients stopped, while the prices are evaluated along the current states.
The discriminator learns the price dynamics $(S_0,\mu,\sigma)$ from the terminal condition and from the clearing of the
trades implied by the agents' first-order conditions; it computes each agent's adjoint at the current prices by a
cross-fitted regression. Section 3.3 of the paper analyzes these subproblems separately and gives sufficient conditions
for a fixed point of the alternating iteration to be a grid equilibrium; the convergence of the iteration is open.

## Repository layout

| path | content |
|---|---|
| [`Revision/`](Revision/) | the algorithm of the current version of the paper, the trained networks, and the scripts behind the tables and figures of Section 4 and Appendices C and D |
| `DeepEquilibriumModels.py` | model constants used by `Revision/` (benchmarks, Riccati solution, leading order, network classes), and the training pipeline of the previous version, which produced the Combo and Deep FBSDE rows of Appendix D |
| `eva.txt` | read by `DeepEquilibriumModels.py` on import; needed |
| `Plots/`, `Tables/`, `csv_to_latex.py` | outputs and helpers of the previous version; not used by the current paper |

Files in `Revision/`:

| file | purpose |
|---|---|
| `rgan.py` | the algorithm: simulation, generator step (Algorithm 3.2), discriminator step (Algorithm 3.3), evaluation, best-response check |
| `train.py` | trains one experiment with the protocol of Appendix C; resumable |
| `evaluate.py` | all diagnostics from the checkpoints, with the best-response check → `Tables/revision_table.{csv,tex}` |
| `paper_tables.py` | the tables with captions and labels → `Tables/paper_tables.tex` |
| `plot.py` | the figures → `Plots/comp_round=1_{phi_dot,phi,sigma,mu}_{case}.{png,pdf,svg}` |
| `check_crossfit.py` | the cross-fitting check of Appendix C.1 → `Tables/crossfit_check.json` |
| `compare_aonly.py` | the comparison with the $a$-only discriminator of Appendix D.4 → `Tables/aonly_table.{csv,tex}` |
| `run_all.sh` | tables and figures from the shipped checkpoints |
| `reproduce_from_scratch.sh` | trains all five experiments from scratch, then the tables and figures |
| `checkpoints/` | the networks behind the reported numbers |

## Requirements

Python 3 with

```bash
pip3 install torch numpy scipy pandas matplotlib tqdm pytz
```

Everything runs on CPU, one thread per process. The ten-agent evaluations need about 2 GB of memory per worker; on a
small machine, use `python3 evaluate.py --jobs 1`.

## Reproduce the tables and figures

From the shipped networks in `Revision/checkpoints/`:

```bash
cd Revision
bash run_all.sh --fast   # a few minutes: the tables without the best-response check, and all figures
bash run_all.sh          # about 1 h on 2 cores: the tables with the best-response check
```

Both commands overwrite the shipped `Tables/revision_table.{csv,tex}`, `Tables/paper_tables.tex` and the figures;
with `--fast`, the best-response column is left empty. `run_all.sh` reproduces the entries listed below to the printed
digits, except the utility-gap estimate $\widehat{\mathcal G}$; the cross-fitting check and the comparison of Appendix D.4
have their own commands.

| paper | content | output |
|---|---|---|
| Section 4.1, `tab:quad-10`, `fig:quad-10` | 10 agents, quadratic costs (M1, M2), against the Riccati solution | `Tables/paper_tables.tex`, `Plots/*10agents_power2*` |
| Section 4.2, `tab:power-2`, `fig:power-2` | 2 agents, $3/2$-power costs (M3, M4), against the leading order | `Tables/paper_tables.tex`, `Plots/*2agents_power1.5*` |
| Section 4.2, `tab:power-10`, `fig:power-10` | 10 agents, $3/2$-power costs (M5) | `Tables/paper_tables.tex`, `Plots/*10agents_power1.5*` |
| Section 4.3, `tab:diagnostics` | all columns except $\widehat{\mathcal G}$: clearing of the learned trades, terminal errors, initial prices, best-response gain | `Tables/paper_tables.tex` |
| Appendix C.1, `tab:foc` | $\varrho_{\mathrm{Ham}}$ and $\varrho_{\mathrm{cons}}$ | columns of `tab:diagnostics` in `Tables/paper_tables.tex` |
| Appendix C.1 | cross-fitting check at the final networks | `python3 check_crossfit.py` |
| Appendix D, `tab:comp1`–`tab:comp3` | comparison with the Combo and Deep FBSDE results of the previous version | `Tables/paper_tables.tex` |
| Appendix D.4, `tab:aonly` | the discriminator of Algorithm 3.3 against the $a$-only discriminator | `python3 compare_aonly.py --table-only` |

In `Tables/paper_tables.tex`, `tab:diagnostics` also contains $\varrho_{\mathrm{Ham}}$ and $\varrho_{\mathrm{cons}}$,
which the paper reports separately in Appendix C.1. The utility-gap estimate $\widehat{\mathcal G}$ of Section 4.3 is
not computed by these scripts.

In `tab:comp1`–`tab:comp3`, the Combo and Deep FBSDE rows are those of the previous version, with the utility rescaled
to $\sum_nJ_n$; they were not rerun. Combo combined the subroutines of the previous version and is not a variant of
the current algorithm.

## The five experiments

| | agents | costs | drift | rounds | clearing penalty $\kappa$ |
|---|---|---|---|---|---|
| M1 | 10 | quadratic | closed form | 8 | none |
| M2 | 10 | quadratic | learned | 12 | none |
| M3 | 2 | $3/2$-power | closed form | 8 | $1$ in rounds 1–3, then $0$ |
| M4 | 2 | $3/2$-power | learned | 12 | $1,\ 0.1,\ 0.01,\ 0$ in rounds 1–6, 7–8, 9–10, 11–12 |
| M5 | 10 | $3/2$-power | learned | 12 | $0.2,\ 0.02,\ 0.002,\ 0$ in rounds 1–6, 7–8, 9–10, 11–12 |

Generator batches have 1000 paths, discriminator batches 3000 (1000 with known drift). After the rounds, the generator
is retrained for 5000 steps at the final prices (learning rate $10^{-3}$, then $10^{-4}$ after 2500 steps), and the
best-response check retrains a copy for 2000 steps. Neither uses the clearing penalty. During the generator updates and
the final retraining, the price networks are frozen but the prices are recomputed along the current states; only the
best-response check holds the price paths themselves fixed. Evaluation uses 3000 paths (seed 0); $\varrho_{\mathrm{Ham}}$
and $\varrho_{\mathrm{cons}}$ use 20000 paths (seed 1); the best-response gain uses 3000 paths with seed 1771, stored in
the checkpoints.

### The clearing penalty in the $3/2$-power experiments

In the first rounds of M3, M4 and M5, the generator loss contains the clearing term of the previous version,
$\frac\kappa2\sum_k\bigl(\sum_n\dot\varphi_{n,t_k}\bigr)^2\Delta t$, as a regularization of the alternating iteration.
Its weight is annealed to zero: the last rounds, the final retraining and the best-response check use $\kappa=0$, so
the reported controls are trained in the end on each agent's utility alone. The code uses the coefficient
$C^{\mathrm{gen}}$ of the previous implementation (`--kappa` in `train.py`, `kappa` in `rgan.py`), with
$\kappa=2C^{\mathrm{gen}}/N$; the schedule of $C^{\mathrm{gen}}$ is $1,0.1,0.01,0$ for M4 and M5.

* From random initial prices with $\kappa=0$, M4 diverges in the second round. For $3/2$-power costs the implied trade
  is quadratic in the adjoint, so at random prices the clearing condition carries almost no signal.
* Good initial prices do not remove the difficulty. From the frictionless prices with $\kappa=0$, seed 1 and rounds
  added beyond the default 12 (`train.py` has the options `--kappa`, `--price-init frictionless`, `--wP` and `--append`;
  these runs are not among the shipped results), the clearing error $\overline R_{\mathrm{trade}}$ oscillates
  between 0.02 and 0.40 over 18 rounds for M4 and between 2.3 and 7.8 over 13 rounds for M5, and $S_0$ between 0.490
  and 0.530, and 0.363 and 0.388. In the reported runs, $S_0$ stays within 0.506–0.508 (M4) and 0.370–0.371 (M5) over
  rounds 6–12.
* Keeping the penalty to the end is not an option: the learned trades would then clear by construction, and their
  clearing error would no longer measure the error of the prices.

## Diagnostics

* $\varrho_{\mathrm{trade}}=(\overline R_{\mathrm{trade}}/\overline G)^{1/2}$: the clearing error of the learned trades
  relative to the gross trading.
* Best-response gain. A copy of the generator is retrained for 2000 steps without any clearing term. The price paths
  $p$ are evaluated along the trajectories of the learned controls and held fixed, while the retrained controls' states
  and objectives are recomputed. With $a_n$ the learned and
  $\tilde a_n$ the retrained control of agent $n$, the table reports
  $\max_n\bigl(J_n(\tilde a_n;p)-J_n(a_n;p)\bigr)/|J_n(a_n;p)|$ (`br_gain_rel_max` in `rgan.best_response_check`).
  A negative value means that the retraining did not improve on the learned controls; it is evidence, not a proof, of
  a best response.
* $\varrho_{\mathrm{Ham}}$ and $\varrho_{\mathrm{cons}}$ (Appendix C.1). With the adjoint $\widehat Y^{+}$ regressed
  along the learned controls at the learned prices, $\varrho_{\mathrm{Ham}}$ is the clearing error of the implied
  trades $I_n(\widehat Y^{+}_n)$ relative to the gross trading, and $\varrho_{\mathrm{cons}}$ the relative distance of
  the learned controls from them. Both are computed over the decision times $t_0,\ldots,t_{K-2}$, with the gross trading
  and the denominator of $\varrho_{\mathrm{cons}}$ over the same times; at $t_{K-1}$ the adjoint is zero. $\varrho_{\mathrm{cons}}$ includes the regression error of $\widehat Y^{+}$ and the
  time discretization: for the Riccati controls and prices it is 2.1%.
* Cross-fitting (`check_crossfit.py`, about 5 minutes on 2 cores). The coefficients applied to a path are fitted on
  the other fold, but the control variate of that fold uses coefficients fitted on the path's own fold. The script
  refits the control variate on an independent third sample at the final networks: $\widehat Y^{+}$ changes by 0.13% to
  0.53% in root mean square, less in each experiment than reassigning the paths to the two folds (0.14% to 0.96%), and
  $\varrho_{\mathrm{Ham}}$ and $\varrho_{\mathrm{cons}}$ change by at most 0.15 percentage points.
* Adaptedness. For fixed trained parameters and an independent evaluation path, the reported controls and prices
  $(a_t,\mu_t,\sigma_t)$ are functions of the state and the Brownian path up to time $t$. The two-fold dependence
  concerns only the auxiliary adjoint estimator, used in training the discriminator and in $\varrho_{\mathrm{Ham}}$ and
  $\varrho_{\mathrm{cons}}$.

| | $\varrho_{\mathrm{trade}}$ | BR gain | $\varrho_{\mathrm{Ham}}$ | $\varrho_{\mathrm{cons}}$ |
|---|---|---|---|---|
| M1 | 0.06% | $-2.2\times10^{-4}$ | <0.01% | 4.4% |
| M2 | 0.13% | $-7.9\times10^{-5}$ | 0.03% | 4.3% |
| M3 | 0.04% | $-2.3\times10^{-4}$ | <0.01% | 18% |
| M4 | 1.53% | $-3.2\times10^{-4}$ | 1.45% | 18% |
| M5 | 0.16% | $-8.8\times10^{-5}$ | 0.56% | 30% |

## Train from scratch

All five experiments, then the tables and figures (about 15 h with two parallel trainings; rerun the same command to
resume):

```bash
cd Revision
bash reproduce_from_scratch.sh --jobs 2 --out runs        # -> runs/M1.pt ... runs/M5.pt, runs/Tables/, runs/Plots/
bash reproduce_from_scratch.sh --quick --out runs_quick   # smoke test of the whole pipeline, about 20 min
```

One experiment at a time:

```bash
python3 train.py --bench M2 --seed 1 --out runs/M2                      # full protocol -> runs/M2.pt
python3 train.py --bench M5 --seed 1 --out runs/M5 --time-budget 6900   # stops after about 2 h; rerun to resume
python3 evaluate.py --ckpt-dir runs --out runs/Tables --jobs 1          # needs runs/M1.pt ... runs/M5.pt
python3 paper_tables.py --ckpt-dir runs --out runs/Tables
python3 plot.py --ckpt-dir runs --out runs
```

Run times on one CPU thread: M1 and M3 about 1.5 h each, M4 about 6 h, M2 about 9 h, M5 about 10 h. A rerun on another
machine can differ in later digits through floating-point reductions.

Further options of `train.py`, not used for the reported numbers: `--kappa` (schedule of $C^{\mathrm{gen}}$, e.g.
`0x12`), `--price-init frictionless`, `--wP` (fixed price weight), `--hold` and `--append` (extra rounds),
`--final-lr` (rate of the final retraining), `--keep-rounds` (keep the networks after every round).

## Checkpoints

| file | used for | origin |
|---|---|---|
| `M1.pt` … `M5.pt` | all tables and figures | `train.py --bench <M> --seed 1`, as in `reproduce_from_scratch.sh` |
| `M2_previous_version.pt` | start of both runs of Appendix D.4 | networks of the previous version |
| `aonly/aonly_cmp_adjoint.pt`, `aonly/aonly_cmp_aonly.pt` | `tab:aonly` | `compare_aonly.py` |
| `staged/M2.pt`, `staged/M4.pt`, `staged/M5.pt` | nothing reported | an earlier draft of the tables, kept for reference |

The five networks behind the reported numbers were trained from random initialization with the default protocol and
seed 1, one seed per experiment; nothing was changed by hand during a run. A run stopped by `--time-budget` and
resumed is the same as an uninterrupted one.

## Appendix D.4: the $a$-only discriminator

The $a$-only discriminator replaces the clearing term of the discriminator by the clearing of the generator's actual
trades. With the generator frozen, the network inputs $(\varphi-\bar\varphi,B_t,1)$ of these experiments do not involve
the prices, so this term has zero gradient in the price parameters for every weight $C^{\mathrm{dis}}$.

```bash
cd Revision
python3 compare_aonly.py --table-only          # tab:aonly from the shipped outputs, about a minute
python3 compare_aonly.py --identity-steps 500  # identical price parameters for C_dis = 0, 1, 10
python3 compare_aonly.py                       # both runs from M2_previous_version.pt, about 3 h each in parallel
```

## Notes

* Cost convention. The code writes the trading cost as $\frac{\lambda_{\mathrm{run}}}{2}|\dot\varphi|^q$ with
  $\lambda_{\mathrm{run}}=10^{-2}$ (`LAM` in `DeepEquilibriumModels.py`). In the paper's convention
  $\frac{\lambda}{q}|\dot\varphi|^q$ this is $\lambda=\frac q2\lambda_{\mathrm{run}}$: $\lambda=10^{-2}$ for quadratic
  costs and $\lambda=7.5\times10^{-3}$ for $3/2$-power costs. The leading-order references use this $\lambda$.
* Utility column. The tables report $\sum_nJ_n$. The previous version reported $\sum_nJ_n/(NKT)$, a factor 200 smaller
  for ten agents and 80 for two; its Combo and Deep FBSDE rows are rescaled accordingly in `paper_tables.py`.
* Prices near $t=0$. The drift $\mu_{t_k}$ enters only the clearing conditions before $t_k$, so $\mu_{t_1}$ enters one
  of them and $\mu_{t_0}$ none; among the clearing terms, only the anchor term of the discriminator acts on $\mu_{t_0}$,
  which otherwise enters the terminal-price term and the regularizer. The learned drift at
  the first two grid points is therefore weakly identified, and time averages are the robust summary.
* Networks. One network per time step, with input $(\varphi_1-\bar\varphi_1,\ldots,\varphi_N-\bar\varphi_N,B_t,1)$;
  holdings are updated by $\varphi_{t+\Delta t}=\varphi_t+\dot\varphi_t\Delta t$.
* Regression. Two folds, ridge parameter $10^{-3}$ times the fold size with an unpenalized intercept, features
  $(1,u,u^2)$ of the standardized state, no truncation.
* Comments in the scripts follow the numbering of an earlier draft: their Section 4.4 is Appendix D.4.

## Previous version

`DeepEquilibriumModels.py` contains the previous version's Reinforced-GAN, Combo and Deep FBSDE training pipelines.
Their settings are in the `training_args` dictionary. The legacy Reinforced-GAN generator loss combines utility,
trading-rate regularization and a market-clearing penalty. The Deep FBSDE solver simulates the adjoint forward
and penalizes its terminal residual. Appendix D carries over the previous version's Combo and Deep FBSDE results.
