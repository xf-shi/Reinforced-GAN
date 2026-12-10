"""LaTeX tables of the paper (Section 4: tab:quad-10, tab:power-2, tab:power-10, tab:diagnostics; Appendix D:
tab:comp1-3) from Tables/revision_table.csv (evaluate.py) and the reference solutions on the same evaluation paths.

    python3 paper_tables.py                  # after evaluate.py; writes Tables/paper_tables.tex (about a minute)
    python3 paper_tables.py --ckpt-dir runs --out runs/Tables

Reference rows: Riccati ground truth (quadratic costs, from the M1 setting) and the leading-order approximation (2 agents,
3/2-power costs, from the M3 setting, lambda as in the experiment).  For the leading order, S_0 is the least-squares fit of
the terminal condition given the leading-order drift and volatility on the evaluation paths.  The Combo and Deep FBSDE
rows of tab:comp1-3 are those of the previous version of the paper (not rerun; Combo combined the previous subroutines and
is not a variant of the revised algorithm) and are copied verbatim, except for the utility column (see below).

The utility column is sum_n J_n with J_n = E sum_k c_{n,k} dt, the objective of the paper.  The previous version reported
sum_n J_n / (N K T) (DeepEquilibriumModels.utility_loss_stats: time average divided again by K, and by N); the Combo and
Deep FBSDE rows are rescaled by N K T accordingly (200 for ten agents, 80 for two agents).
"""
import argparse
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def worker(bench, ckpt_dir):
    """One process per benchmark (rgan is initialized once per process)."""
    sys.path.insert(0, HERE)
    import rgan
    rgan.init(bench)
    import torch
    import DeepEquilibriumModels as DEM
    torch.set_num_threads(1)
    dW = rgan.eval_paths()
    name, (a, phi, mu, sig, stock) = rgan.reference(dW)
    W = DEM.get_W(dW)
    lf = DEM.LossFactory(dW)
    N, DT = rgan.N, rgan.DT
    target = rgan.terminal_target(W)
    J = -float(lf.utility_loss_stats(a, phi, mu, sig, power=rgan.Q)[0])
    row = dict(bench=bench, ref=name, J=J, J_sum=J * N * lf.T * DEM.TR,     # sum_n J_n (utility_loss_stats = sum_n J_n / (N K T))
               clearing=float(((a.sum(2) / N) ** 2).mean()),
               stock_closed_form=float(((stock[:, -1] - target) ** 2).mean()), S0_closed_form=float(stock[:, 0].mean()),
               mu0=float(mu[:, 0].mean()), sigma0=float(sig[:, 0].mean()), mu_ref_mean=float(mu.mean()))
    s0c = float((target - (mu * DT).sum(1) - (sig * dW).sum(1)).mean())   # least-squares S_0 given (mu, sigma)
    sT = s0c + (mu * DT).sum(1) + (sig * dW).sum(1)
    row.update(S0_consistent=s0c, stock_consistent=float(((sT - target) ** 2).mean()))
    if bench == "M1":   # rho_cons of the ground truth (same 20000 paths as table_row): the regression error of Y^+
        dWr = rgan.eval_paths(20000, seed=1)
        _, (ar, phr, mur, sgr, _) = rgan.reference(dWr)
        ar, phr, mur, sgr = [torch.as_tensor(x, dtype=torch.float32) for x in (ar, phr, mur, sgr)]
        row["rel_cons_ref"] = rgan.hamiltonian_consistency(ar, phr, mur[:, :rgan.T], sgr[:, :rgan.T], DEM.get_W(dWr))["rel_cons"]
    gen, dis, _ = rgan.load_checkpoint(os.path.join(ckpt_dir, f"{bench}.pt"))
    with torch.no_grad():
        mu_l = rgan.trajectories(gen, dis, dW)[2]
    row["mu_mean"] = float(torch.as_tensor(mu_l).mean())
    print("ROW " + json.dumps(row), flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--ckpt-dir", default=os.path.join(HERE, "checkpoints"))
ap.add_argument("--out", default=os.path.join(HERE, "Tables"))
ap.add_argument("--worker", help=argparse.SUPPRESS)
args = ap.parse_args()
if args.worker:
    worker(args.worker, args.ckpt_dir)
    sys.exit(0)

import pandas as pd

d = {r["bench"]: r for r in pd.read_csv(os.path.join(args.out, "revision_table.csv")).to_dict("records")}
ref = {}
for b in ("M1", "M3", "M4"):
    res = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", b, "--ckpt-dir", args.ckpt_dir],
                         capture_output=True, text=True, check=True)
    ref[b] = json.loads([l for l in res.stdout.splitlines() if l.startswith("ROW ")][0][4:])
GT, LO = ref["M1"], ref["M3"]
MU4 = dict(mu_mean=ref["M4"]["mu_mean"], mu_ref_mean=ref["M4"]["mu_ref_mean"])


def s(x, digits=3):
    """$m \\times 10^{e}$ with `digits` significant digits, as in the manuscript."""
    if x == 0:
        return "$0$"
    e = int(math.floor(math.log10(abs(x))))
    m = round(x / 10 ** e, digits - 1)
    if abs(m) >= 10:
        m /= 10; e += 1
    return f"${m:.{digits - 1}f} \\times 10^{{{e}}}$"


def pct(x):
    return f"{100 * x:.2f}\\%" if 100 * x >= 0.005 else "${<}0.01$\\%"


HEAD5 = (r"& $\sum_{n\in\mfN} J_n(\dot\varphi_n)$ & $\overline R_{\mathrm{trade}}$ & $\|S_T^\theta - \mfS \|^2$&$S_0$ \\")
HEAD7 = (r"& $\sum_{n\in\mfN} J_n(\dot\varphi_n)$ & $\overline R_{\mathrm{trade}}$ & $\|S_T^\theta - \mfS \|^2$ & $S_0$ & $\mu_0$ & $\sigma_0$ \\")


def row5(name, J, C, P, S0):
    return f"\t\t\t{name} & {s(J)} & {C if isinstance(C, str) else s(C)} & {P if isinstance(P, str) else s(P)} & {s(S0)} \\\\\n\t\t\t\\hline\n"


def row7(name, r):
    return (f"\t\t\t\t{name} & {s(r['J_sum'])} & {s(r['clearing'])} & {s(r['stock'])} & {s(r['S0'])} & {s(r['mu0'])} & {s(r['sigma0'])} \\\\\n"
            f"\t\t\t\t\\hline\n")


def table5(rows, caption, label, placement="H"):
    body = "".join(rows)
    return (f"\\begin{{table}}[{placement}]\n\t\\centering\n\t\\begin{{tabular}}{{|c|c|c|c|c|}}\n\t\t\\hline\n\t\t{HEAD5}\n\t\t\\hline\n"
            f"{body}\t\\end{{tabular}}\n\t\\caption{{{caption}}}\n\t\\label{{{label}}}\n\\end{{table}}\n")


def table7(rows, kept, caption, label):
    return (f"\\begin{{table}}[H]\n\t\\centering\n\t\\resizebox{{\\textwidth}}{{!}}{{\n\t\t\\begin{{tabular}}{{|c|c|c|c|c|c|c|}}\n"
            f"\t\t\t\\hline\n\t\t\t{HEAD7}\n\t\t\t\\hline\n{''.join(rows)}{kept}\t\t\\end{{tabular}}\n\t}}\n"
            f"\t\\caption{{{caption}}}\n\t\\label{{{label}}}\n\\end{{table}}\n")


gt7 = dict(J_sum=GT["J_sum"], clearing=GT["clearing"], stock=GT["stock_closed_form"], S0=GT["S0_closed_form"], mu0=GT["mu0"], sigma0=GT["sigma0"])
lo7 = dict(J_sum=LO["J_sum"], clearing=LO["clearing"], stock=LO["stock_consistent"], S0=LO["S0_consistent"], mu0=LO["mu0"], sigma0=LO["sigma0"])
LO_NOTE = (r" For the leading order (with $\lambda$ as in the experiment), $S_0$ is the least-squares fit of the terminal "
           r"condition given the leading-order drift and volatility.")

out = []
out.append("% =====================================================================================================\n"
           "% Section 4 and Appendix D tables from the from-scratch checkpoints (Revision/checkpoints/M1.pt ... M5.pt),\n"
           "% evaluated on the 3000 evaluation paths of evaluate.py.  Generated by paper_tables.py.\n"
           "% Needs \\usepackage{graphicx} (resizebox) and \\usepackage{float} ([H]), as in the manuscript.\n"
           "% =====================================================================================================\n\n")

# ---------------------------------------------------------------- Section 4
out.append("% ---- Section 4.1, replaces lines 791-805\n")
out.append(table5([row5("Ground Truth", GT["J_sum"], "$0$", "$0$", GT["S0_closed_form"]),
                   row5("$\\mu$ Known", d["M1"]["J_sum"], d["M1"]["clearing"], d["M1"]["stock"], d["M1"]["S0"]),
                   row5("$\\mu$ Unknown", d["M2"]["J_sum"], d["M2"]["clearing"], d["M2"]["stock"], d["M2"]["S0"])],
                  "10 Agents with Quadratic Costs: evaluation is done with 3000 sample paths. "
                  r"$\overline R_{\mathrm{trade}}=\frac1K\sum_k\EE|\frac1N\sum_n\dot\varphi_{n,t_k}|^2$ is the clearing error of the "
                  r"learned trades and $\|S_T^\theta-\mfS\|^2$ the mean squared terminal error, as in Tables~\ref{tab:power-2}--\ref{tab:diagnostics}.",
                  "tab:quad-10", "htp!"))
out.append("\n% ---- Section 4.2, replaces lines 847-862\n")
out.append(table5([row5("Leading Order", LO["J_sum"], "$0$", LO["stock_consistent"], LO["S0_consistent"]),
                   row5("$\\mu$ Known", d["M3"]["J_sum"], d["M3"]["clearing"], d["M3"]["stock"], d["M3"]["S0"]),
                   row5("$\\mu$ Unknown", d["M4"]["J_sum"], d["M4"]["clearing"], d["M4"]["stock"], d["M4"]["S0"])],
                  "2 Agents with 3/2-Power Costs: evaluation is done with 3000 sample paths." + LO_NOTE, "tab:power-2"))
out.append("\n% ---- Section 4.2, replaces lines 887-898\n")
out.append(table5([row5("$\\mu$ Unknown", d["M5"]["J_sum"], d["M5"]["clearing"], d["M5"]["stock"], d["M5"]["S0"])],
                  "10 Agents with 3/2-Power Costs: evaluation is done with 3000 sample paths.", "tab:power-10"))

# ---------------------------------------------------------------- Appendix D (Combo and Deep FBSDE rows of the previous version)
# utility column rescaled from sum_n J_n / (N K T): x200 (tab:comp1, tab:comp3), x80 (tab:comp2); other columns verbatim
KEEP1 = r"""				Combo (Mu Known) & $-9.72 \times 10^{0}$ & $7.43 \times 10^{-1}$ & $2.61 \times 10^{0}$ & $-1.10 \times 10^{0}$ & $6.17 \times 10^{-1}$ & $2.11 \times 10^{0}$ \\
				\hline
				Combo (Mu Unknown) & $-4.14 \times 10^{1}$ & $1.91 \times 10^{-2}$ & $6.05 \times 10^{-6}$ & $3.44 \times 10^{-1}$ & $5.54 \times 10^{0}$ & $1.29 \times 10^{0}$ \\
				\hline
				FBSDE (Mu Known) & $-7.66 \times 10^{1}$ & $2.41 \times 10^{-4}$ & $2.19 \times 10^{-1}$ & $0.00 \times 10^{0}$ & $2.26 \times 10^{-1}$ & $1.28 \times 10^{0}$ \\
				\hline
				FBSDE (Mu Unknown) & $-7.68 \times 10^{1}$ & $2.56 \times 10^{-3}$ & $1.39 \times 10^{-1}$ & $0.00 \times 10^{0}$ & $1.61 \times 10^{0}$ & $1.27 \times 10^{0}$ \\
				\hline
"""
KEEP2 = r"""				Combo (Mu Known) & $2.09 \times 10^{2}$ & $1.17 \times 10^{2}$ & $6.59 \times 10^{0}$ & $-4.53 \times 10^{1}$ & $1.24 \times 10^{-5}$ & $4.31 \times 10^{-3}$ \\
				\hline
				Combo (Mu Unknown) & $-1.79 \times 10^{-1}$ & $6.78 \times 10^{-2}$ & $8.08 \times 10^{-8}$ & $5.44 \times 10^{-1}$ & $9.05 \times 10^{-1}$ & $1.19 \times 10^{0}$ \\
				\hline
				FBSDE (Mu Known) & NaN & NaN & NaN & NaN & NaN & NaN \\
				\hline
				FBSDE (Mu Unknown) & NaN & NaN & NaN & NaN & NaN & NaN \\
				\hline
"""
KEEP3 = r"""				Combo (Mu Unknown) & $-7.52 \times 10^{1}$ & $8.63 \times 10^{1}$ & $3.25 \times 10^{-7}$ & $3.61 \times 10^{-1}$ & $2.42 \times 10^{-1}$ & $1.32 \times 10^{0}$ \\
				\hline
				FBSDE (Mu Unknown) & NaN & NaN & NaN & NaN & NaN & NaN \\
				\hline
"""
m4 = MU4
PREV = (r" The Combo and Deep FBSDE rows are those of the previous version of the paper (not rerun), with the utility "
        r"rescaled to $\sum_nJ_n$; Combo combined the previous subroutines and is not a variant of the algorithm of "
        r"Section~\ref{sec:algo}.")
out.append("\n% ---- Appendix D.2, replaces lines 1183-1208 (Combo and FBSDE rows of the previous version, utility rescaled by N K T)\n")
out.append(table7([row7("Ground Truth", gt7), row7("Reinforced-GAN (Mu Known)", d["M1"]), row7("Reinforced-GAN (Mu Unknown)", d["M2"])], KEEP1,
                  "Comparison of Reinforced-GANs Against Ground Truth: 10 Agents with Quadratic Costs, simulation is done with 3000 sample paths." + PREV,
                  "tab:comp1"))
out.append("\n% ---- Appendix D.3, replaces lines 1232-1256 (Combo and FBSDE rows of the previous version, utility rescaled by N K T)\n")
out.append(table7([row7("Leading Order", lo7), row7("Reinforced-GAN (Mu Known)", d["M3"]), row7("Reinforced-GAN (Mu Unknown)", d["M4"])], KEEP2,
                  "Comparison of Reinforced-GANs Against Ground Truth: 2 Agents with 3/2-Power Costs, simulation is done with 3000 sample paths."
                  + PREV + LO_NOTE + r" With unknown $\mu$, the drift at the first grid points is weakly identified; averaged over time, "
                  + f"$\\EE[\\mu_t]$ is ${m4['mu_mean']:.3f}$ against ${m4['mu_ref_mean']:.3f}$ for the leading order.",
                  "tab:comp2"))
out.append("\n% ---- Appendix D.3, replaces lines 1279-1295 (Combo and FBSDE rows of the previous version, utility rescaled by N K T)\n")
out.append(table7([row7("Reinforced-GAN (Mu Unknown)", d["M5"])], KEEP3,
                  "Comparison of Reinforced-GANs Against Combo Algorithm and FBSDE Solver: 10 Agents with 3/2-Power Costs, simulation is done with 3000 sample paths." + PREV,
                  "tab:comp3"))

# ---------------------------------------------------------------- new diagnostics table
def br(r):
    """BR gain cell; '--' when evaluate.py ran without the best-response check (run_all.sh --fast)."""
    x = r.get("br_gain_rel_max")
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else s(x, 2)


def drow(name, r):
    return (f"\t\t\t{name} & {s(r['J_sum'])} & {s(r['clearing'], 2)} & {pct(r['rel_clearing'])} & {pct(r['rel_ham_clearing'])} & "
            f"{pct(r['rel_cons'])} & "
            f"{s(r['stock'], 2)} & ${r['S0']:.4f}$ & ${r['holdings_gap']:.4f}$ & ${r['mu0']:.4f}$ & ${r['sigma0']:.4f}$ & "
            f"{br(r)} \\\\\n")


def refrow(name, S0, mu0, sig0):
    return f"\t\t\t\\quad {name} & & & & & & & ${S0:.4f}$ & & ${mu0:.4f}$ & ${sig0:.4f}$ & \\\\\n"


out.append("\n% ---- new: tab:diagnostics, the diagnostics of Section 3.3 for the five experiments (Section 4.3)\n")
out.append(r"""\begin{table}[H]
	\centering
	\resizebox{\textwidth}{!}{
		\begin{tabular}{@{}lccccccccccc@{}}
			\hline
			& $\sum_{n} J_n$ & $\overline R_{\mathrm{trade}}$ & $\varrho_{\mathrm{trade}}$ & $\varrho_{\mathrm{Ham}}$ & $\varrho_{\mathrm{cons}}$ & $\|S^\theta_T-\mfS\|^2$ & $S_0$ & gap & $\mu_0$ & $\sigma_0$ & BR gain\\
			\hline
			\multicolumn{12}{@{}l}{10 agents, quadratic costs}\\
""")
out.append(drow("\\quad $\\mu$ known", d["M1"]) + drow("\\quad $\\mu$ unknown", d["M2"])
           + refrow("Ground Truth", GT["S0_closed_form"], GT["mu0"], GT["sigma0"]))
out.append("\t\t\t\\multicolumn{12}{@{}l}{2 agents, $3/2$-power costs}\\\\\n")
out.append(drow("\\quad $\\mu$ known", d["M3"]) + drow("\\quad $\\mu$ unknown", d["M4"])
           + refrow("Leading Order", LO["S0_consistent"], LO["mu0"], LO["sigma0"]))
out.append("\t\t\t\\multicolumn{12}{@{}l}{10 agents, $3/2$-power costs}\\\\\n")
out.append(drow("\\quad $\\mu$ unknown", d["M5"]))
out.append(r"""			\hline
		\end{tabular}
	}
	\caption{Diagnostics of the five experiments on 3000 evaluation paths. $\overline R_{\mathrm{trade}}=\frac1K\sum_k\EE|\frac1N\sum_n\dot\varphi_{n,t_k}|^2$
	is the clearing error of the learned trades and $\varrho_{\mathrm{trade}}=(\overline R_{\mathrm{trade}}/\overline G)^{1/2}$ its value relative to the gross
	trading $\overline G=\frac1K\sum_k\EE(\frac1N\sum_n|\dot\varphi_{n,t_k}|)^2$. With the adjoint $\widehat Y^{a,+}_n$ regressed along the
	learned controls at the final prices (20000 paths), $\varrho_{\mathrm{Ham}}$ is the same ratio for the Hamiltonian-implied trades
	$I_n(\widehat Y^{a,+}_n)$, which are the best responses only if the learned controls are (Theorem~\ref{thm:fixedpoint}), and
	$\varrho_{\mathrm{cons}}=(\sum_k\EE\sum_n|\dot\varphi_{n,t_k}-I_n(\widehat Y^{a,+}_{n,t_k})|^2/\sum_k\EE\sum_n|\dot\varphi_{n,t_k}|^2)^{1/2}$
	is the distance of the learned controls from these trades. It includes the errors of the regression and of the time
	discretization, which alone give """ + pct(GT["rel_cons_ref"]) + r""" for the ground-truth controls and prices of 10 agents with quadratic costs. Gap: $\EE|\sum_n\varphi_{n,T}-s|$. BR gain: the largest relative utility gain of an agent
	whose controls are retrained for 2000 steps against the final prices; a negative value means that no profitable deviation was found.
	$\mu_0$ and $\sigma_0$ are the values at the first grid point, where the learned prices are weakly identified.""" + LO_NOTE + r"""}
	\label{tab:diagnostics}
\end{table}
""")

with open(os.path.join(args.out, "paper_tables.tex"), "w") as f:
    f.write("".join(out))
print(f"wrote {os.path.join(args.out, 'paper_tables.tex')}")
