"""
Section 4.4: discriminator with the adjoint (Algorithm 3.3) versus the a-only discriminator, on M2, from the same start
(the networks of the previous version, checkpoints/M2_previous_version.pt, trained with C_gen = 1).

    python compare_aonly.py                    # both arms (in parallel), then Tables/aonly_table.{csv,tex} (Table tab:aonly); ~3 h per arm
    python compare_aonly.py --identity-steps 500   # only the check that C_dis = 0, 1, 10 give identical a-only prices
                                                   #   (shipped output: Tables/aonly_identity.txt)
    python compare_aonly.py --table-only           # rebuild the table from Tables/aonly_cmp_*.json and the networks
                                                   #   in checkpoints/aonly (about a minute)

Each arm: three rounds with C_gen = 0 (generator 2000 steps, lr 3e-4; discriminator 2000 steps on 3000 paths, lr 1e-4,
absolute clearing normalization, w_P of the start checkpoint), the final generator refit and the best-response check.
The clearing error after each round is measured after the generator phase (the discriminator does not change the trades).
Resumable: rerun the same command.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ARMS = {"adjoint": ("regression", 1.0), "aonly": ("aonly", 1.0)}


def run_arm(arm, start, out_dir, rounds=3):
    import rgan
    rgan.init("M2")
    import torch
    torch.set_num_threads(1)
    mode, C_D = ARMS[arm]
    stage_file = os.path.join(out_dir, f"aonly_cmp_{arm}_state.pt")
    gen, dis, meta = rgan.load_checkpoint(start)
    wP = float(meta["wP"])
    res, done = dict(arm=arm, R_trade_after_round=[]), 0
    if os.path.exists(stage_file):
        st = torch.load(stage_file, weights_only=False)
        gen.load_state_dict(st["generator"]); dis.load_state_dict(st["discriminator"]); res, done = st["res"], st["done"]
    dW = rgan.eval_paths()

    def r_trade():
        with torch.no_grad():
            a = rgan.controls(gen, dW, grad=False)[0]
        return float(((a.sum(2) / rgan.N) ** 2).mean())

    def save(i):
        torch.save(dict(generator=gen.state_dict(), discriminator=dis.state_dict(), res=res, done=i), stage_file + ".tmp")
        os.replace(stage_file + ".tmp", stage_file)

    stages = []
    for r in range(rounds):
        stages += [("gen", r), ("dis", r)]
    stages += [("final", None), ("check", None)]
    for i in range(done, len(stages)):
        kind, r = stages[i]
        print(f"[{arm}] stage {i + 1}/{len(stages)}: {kind} {'' if r is None else r + 1}", flush=True)
        if kind == "gen":
            rgan.gen_phase(gen, dis, 2000, 1000, 3e-4, 7100 + r, log_every=1000)
            res["R_trade_after_round"].append(r_trade())
        elif kind == "dis":
            rgan.dis_phase(gen, dis, 2000, 3000, 1e-4, 7200 + r, mode=mode, wP_fixed=wP, clear_norm="absolute", C_D=C_D)
        elif kind == "final":
            rgan.gen_phase(gen, dis, 5000, 1000, 1e-3, 7300, sched_step=2500, log_every=1000)
            res["R_trade_final"] = r_trade()
            res.update(rgan.table_row(gen, dis))
            rgan.save_checkpoint(os.path.join(out_dir, f"aonly_cmp_{arm}.pt"), gen, dis, source=f"compare_aonly {arm}", wP=wP)
        else:
            res.update(rgan.best_response_check(gen, dis, steps=2000, seed=7400, dW=dW))
        print(json.dumps({k: v for k, v in res.items() if k != "br_gain"}), flush=True)
        save(i + 1)
    with open(os.path.join(out_dir, f"aonly_cmp_{arm}.json"), "w") as f:
        json.dump(res, f)


def identity(start, steps):
    """a-only discriminator with C_dis = 0, 1, 10 from the same state: the price parameters must coincide."""
    import rgan
    rgan.init("M2")
    import torch
    torch.set_num_threads(1)
    params = {}
    for C_D in (0.0, 1.0, 10.0):
        gen, dis, meta = rgan.load_checkpoint(start)
        rgan.dis_phase(gen, dis, steps, 3000, 1e-4, 7200, mode="aonly", wP_fixed=float(meta["wP"]), clear_norm="absolute", C_D=C_D,
                       log_every=0)
        params[C_D] = torch.cat([p.detach().flatten() for p in dis.parameters()])
    for C_D in (0.0, 10.0):
        print(f"{steps} discriminator steps, C_dis={C_D:g} vs C_dis=1: max |difference of price parameters| = {float((params[C_D] - params[1.0]).abs().max()):.3e}"
              f"  (bitwise identical: {bool(torch.equal(params[C_D], params[1.0]))})", flush=True)


def _s(x, digits=2):
    import math
    if x == 0:
        return "$0$"
    e = int(math.floor(math.log10(abs(x))))
    m = round(x / 10 ** e, digits - 1)
    if abs(m) >= 10:
        m /= 10; e += 1
    return f"${m:.{digits - 1}f}\\times10^{{{e}}}$"


def _pct(x):
    return f"${100 * x:.2f}\\%$" if 100 * x >= 0.005 else "${<}0.01\\%$"


def path_errors(start, out_dir):
    """Root mean square error of the learned drift and volatility against the Riccati ground truth along the
    evaluation paths, for the start networks and both arms; for both arms also rho_Ham and rho_cons of rgan.table_row
    (20000 paths, seed 1)."""
    import rgan
    rgan.init("M2")
    import torch
    torch.set_num_threads(1)
    dW = rgan.eval_paths()
    _, (_, _, mu_r, sig_r, _) = rgan.reference(dW)
    err = {}
    def ckpt(a):   # the run writes the networks to --out; the shipped ones are in checkpoints/aonly
        p = os.path.join(out_dir, f"aonly_cmp_{a}.pt")
        return p if os.path.exists(p) else os.path.join(HERE, "checkpoints", "aonly", f"aonly_cmp_{a}.pt")

    dWr = rgan.eval_paths(20000, seed=1)
    for name, path in [("start", start)] + [(a, ckpt(a)) for a in ARMS]:
        gen, dis, _ = rgan.load_checkpoint(path)
        if name != "start":
            with torch.no_grad():
                a2, phi2, X2, W2 = rgan.controls(gen, dWr, grad=False)
                mu2, sig2, _, _ = rgan.prices(dis, X2, phi2, W2, dWr, grad=False)
            cons = rgan.hamiltonian_consistency(a2, phi2, mu2, sig2, W2)
        with torch.no_grad():
            _, _, mu, sig = rgan.trajectories(gen, dis, dW)
        mu, sig = torch.as_tensor(mu), torch.as_tensor(sig)
        K = mu.shape[1]
        err[name] = dict(mu_rmse=float(torch.sqrt(((mu - mu_r[:, :K]) ** 2).mean())),
                         sig_rmse=float(torch.sqrt(((sig - sig_r[:, :K]) ** 2).mean())),
                         mu_mean=float(mu.mean()), mu_ref_mean=float(mu_r[:, :K].mean()))
        if name != "start":
            err[name].update(cons)
    return err


def write_table(start, out_dir):
    """aonly_table.csv, aonly_summary.json and aonly_table.tex (Table tab:aonly of the paper, with caption and label)."""
    import pandas as pd
    res = {a: json.load(open(os.path.join(out_dir, f"aonly_cmp_{a}.json"))) for a in ARMS}
    err = path_errors(start, out_dir)
    rows = [dict(res[a], **{k: v for k, v in err[a].items()}) for a in ARMS]
    pd.DataFrame(rows).drop(columns=["br_gain"], errors="ignore").to_csv(os.path.join(out_dir, "aonly_table.csv"), index=False)
    with open(os.path.join(out_dir, "aonly_summary.json"), "w") as f:
        json.dump(dict(res={a: {k: v for k, v in res[a].items() if k != "br_gain"} for a in ARMS}, err=err), f, indent=1)
    A, B = res["adjoint"], res["aonly"]
    eA, eB, st = err["adjoint"], err["aonly"], err["start"]
    rows = []
    for r in range(3):
        rows.append((f"$\\overline R_{{\\mathrm{{trade}}}}$ after round {r + 1}", _s(A["R_trade_after_round"][r]),
                     _s(B["R_trade_after_round"][r]), ""))
    rows += [
        (r"$\overline R_{\mathrm{trade}}$ after the final retraining", _s(A["R_trade_final"]), _s(B["R_trade_final"]), ""),
        (r"$\varrho_{\mathrm{trade}}$", _pct(A["rel_clearing"]), _pct(B["rel_clearing"]), ""),
        (r"$\varrho_{\mathrm{Ham}}$", _pct(eA["rel_ham_clearing"]), _pct(eB["rel_ham_clearing"]), ""),
        (r"$\varrho_{\mathrm{cons}}$", _pct(eA["rel_cons"]), _pct(eB["rel_cons"]), ""),
        (r"$\|S^\theta_T-\mfS\|^2$", _s(A["stock"]), _s(B["stock"]), ""),
        (r"$S_0$", f"${A['S0']:.4f}$", f"${B['S0']:.4f}$", "$0.3612$"),
        (r"$\sigma_0$", f"${A['sigma0']:.4f}$", f"${B['sigma0']:.4f}$", "$1.2454$"),
        (r"gap $\EE|\sum_n\varphi_{n,T}-s|$", f"${A['holdings_gap']:.4f}$", f"${B['holdings_gap']:.4f}$", ""),
        (f"RMSE of $\\mu$ along the paths (start ${st['mu_rmse']:.3f}$)", f"${eA['mu_rmse']:.3f}$", f"${eB['mu_rmse']:.3f}$", ""),
        (f"RMSE of $\\sigma$ along the paths (start ${st['sig_rmse']:.3f}$)", f"${eA['sig_rmse']:.3f}$", f"${eB['sig_rmse']:.3f}$", ""),
        (r"BR gain", _s(A["br_gain_rel_max"]), _s(B["br_gain_rel_max"]), ""),
    ]
    body = "".join(f"\t\t{a} & {b} & {c} & {d}\\\\\n" for a, b, c, d in rows)
    tex = (r"""\begin{table}[H]
	\centering
	\begin{tabular}{@{}lccc@{}}
		\hline
		& Algorithm~\ref{algo:discriminator} & $a$-only & Ground Truth\\
		\hline
""" + body + r"""		\hline
	\end{tabular}
	\caption{Discriminator with the adjoint (Algorithm~\ref{algo:discriminator}) and $a$-only discriminator~\eqref{loss:aonly},
	for 10 agents with quadratic costs and learned drift. Both start from the same networks and run three
	rounds of Algorithm~\ref{algo:Main} without generator penalty, the final retraining of the generator and
	the best-response check, with the same random numbers; the $a$-only results for $C^{\texttt{dis}}_{\text{clearing}}=0,1,10$
	coincide. Quantities as in Table~\ref{tab:diagnostics}, on the same 3000 evaluation paths; $\overline R_{\mathrm{trade}}$ is
	measured after the generator phase of each round. RMSE: root mean square error of the learned drift and volatility
	against the ground truth along the paths.}
	\label{tab:aonly}
\end{table}
"""
    )
    with open(os.path.join(out_dir, "aonly_table.tex"), "w") as f:
        f.write(tex)
    print(tex)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=os.path.join(HERE, "checkpoints", "M2_previous_version.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "Tables"))
    ap.add_argument("--identity-steps", type=int, default=0, help="only run the C_dis identity check with this many steps")
    ap.add_argument("--table-only", action="store_true", help="only rebuild the table from the outputs of both arms")
    ap.add_argument("--arm", choices=list(ARMS), help=argparse.SUPPRESS)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.identity_steps:
        return identity(args.start, args.identity_steps)
    if args.table_only:
        return write_table(args.start, args.out)
    if args.arm:
        return run_arm(args.arm, args.start, args.out)
    procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "--arm", a, "--start", args.start, "--out", args.out]) for a in ARMS]
    if any(p.wait() != 0 for p in procs):
        raise SystemExit("an arm failed (rerun to resume)")
    write_table(args.start, args.out)


if __name__ == "__main__":
    main()
