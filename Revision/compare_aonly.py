"""
M2 comparison: discriminator with the adjoint (Algorithm 3.3) versus the a-only discriminator, on M2, from the same start
(the networks of the previous version, checkpoints/M2_previous_version.pt, trained with C_gen = 1).

    python compare_aonly.py                    # both arms (in parallel), then Tables/aonly_table.{csv,tex}; ~3-4 h per arm
    python compare_aonly.py --identity-steps 300   # only the check that C_dis = 0, 1, 10 give identical a-only prices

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
        print(f"C_dis={C_D:g} vs C_dis=1: max |difference of price parameters| = {float((params[C_D] - params[1.0]).abs().max()):.3e}"
              f"  (bitwise identical: {bool(torch.equal(params[C_D], params[1.0]))})", flush=True)


def sci(x):
    import math
    e = int(math.floor(math.log10(abs(x)))); m = x / 10 ** e
    return f"${m:.1f}\\times10^{{{e}}}$"


def write_table(out_dir):
    import pandas as pd
    rows = [json.load(open(os.path.join(out_dir, f"aonly_cmp_{a}.json"))) for a in ARMS]
    pd.DataFrame(rows).drop(columns=["br_gain"], errors="ignore").to_csv(os.path.join(out_dir, "aonly_table.csv"), index=False)
    names = {"adjoint": r"Algorithm~3.3 ($\widehat Y^{+}$)", "aonly": r"$a$-only, $C^{\texttt{dis}}\in\{0,1,10\}$"}
    lines = [r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{$\overline R_{\mathrm{trade}}$ after round} & & & \\", r"\cmidrule(lr){2-5}",
             r"discriminator & 1 & 2 & 3 & final & $\varrho_{\mathrm{trade}}$ & $\varrho_{\mathrm{BR}}$ & $|\sum_n\varphi_{n,T}-\mfS|$\\", r"\midrule"]
    for r in rows:
        rr = r["R_trade_after_round"]
        lines.append(f"{names[r['arm']]} & {sci(rr[0])} & {sci(rr[1])} & {sci(rr[2])} & {sci(r['R_trade_final'])} & "
                     f"{100 * r['rel_clearing']:.2f}\\% & {100 * r['rel_br_clearing']:.2f}\\% & {r['holdings_gap']:.3f}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}", "", r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
              r"discriminator & $\|S^\theta_T-\mfS\|^2$ & $S_0$ & $\mu_0$ & $\sigma_0$ & BR gain\\", r"\midrule"]
    for r in rows:
        lines.append(f"{names[r['arm']]} & {sci(r['stock'])} & {r['S0']:.4f} & {r['mu0']:.4f} & {r['sigma0']:.4f} & {sci(r['br_gain_rel_max'])}\\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    with open(os.path.join(out_dir, "aonly_table.tex"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=os.path.join(HERE, "checkpoints", "M2_previous_version.pt"))
    ap.add_argument("--out", default=os.path.join(HERE, "Tables"))
    ap.add_argument("--identity-steps", type=int, default=0, help="only run the C_dis identity check with this many steps")
    ap.add_argument("--arm", choices=list(ARMS), help=argparse.SUPPRESS)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.identity_steps:
        return identity(args.start, args.identity_steps)
    if args.arm:
        return run_arm(args.arm, args.start, args.out)
    procs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), "--arm", a, "--start", args.start, "--out", args.out]) for a in ARMS]
    if any(p.wait() != 0 for p in procs):
        raise SystemExit("an arm failed (rerun to resume)")
    write_table(args.out)


if __name__ == "__main__":
    main()
