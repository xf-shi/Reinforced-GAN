"""
Diagnostics of the revision (tab:diagnostics) from saved checkpoints.

    python evaluate.py                       # all benchmarks, checkpoints/M1.pt ... M5.pt, with the best-response check
    python evaluate.py --bench M2 M4 --br-steps 0          # skip the best-response check (fast)
    python evaluate.py --ckpt-dir runs --suffix _seed1     # evaluate your own runs: runs/M1_seed1.pt, ...

Writes Tables/revision_table.csv (all columns) and Tables/revision_table.tex (LaTeX body; the paper's tables with captions: paper_tables.py).
Each benchmark is evaluated in its own process (the model constants of DeepEquilibriumModels are set per benchmark).
"""
import argparse
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["M1", "M2", "M3", "M4", "M5"]


def worker(bench, ckpt, br_steps, out):
    sys.path.insert(0, HERE)
    import rgan
    rgan.init(bench)
    import torch
    torch.set_num_threads(1)
    gen, dis, meta = rgan.load_checkpoint(ckpt)
    row = rgan.table_row(gen, dis)
    name, (_, _, mu_r, sig_r, stock_r) = rgan.reference(rgan.eval_paths())
    row.update(ref=name, S0_ref=float(stock_r[:, 0].mean()), mu0_ref=float(mu_r[:, 0].mean()), sigma0_ref=float(sig_r[:, 0].mean()),
               checkpoint=os.path.basename(ckpt), source=meta.get("source", ""))
    if br_steps > 0:
        dW = rgan.eval_paths(seed=int(meta.get("br_eval_seed", 0)))   # paths on which the utility gains are measured
        row.update(rgan.best_response_check(gen, dis, steps=br_steps, seed=int(meta.get("br_seed", 7400)), dW=dW))
    with open(out, "w") as f:
        json.dump(row, f)
    print(json.dumps({k: v for k, v in row.items() if k != "br_gain"}), flush=True)


def sci(x, digits=2):
    if x == 0 or not math.isfinite(x):
        return f"${x}$"
    e = int(math.floor(math.log10(abs(x))))
    m = x / 10 ** e
    if round(abs(m), digits - 1) >= 10:
        m /= 10; e += 1
    return f"${m:.{digits - 1}f}\\times10^{{{e}}}$"


def pct(x):
    return "${<}10^{-4}$\\%" if x * 100 < 1e-4 else f"{100 * x:.2f}\\%"


def latex(rows):
    head = (r"\begin{tabular}{@{}lccccccccccc@{}}" "\n" r"\toprule" "\n"
            r" & $\sum_n J_n$ & $\overline R_{\mathrm{trade}}$ & $\varrho_{\mathrm{trade}}$ & $\varrho_{\mathrm{Ham}}$ & $\varrho_{\mathrm{cons}}$ & "
            r"$\|S^\theta_T-\mfS\|^2$ & $S_0$ & gap & $\mu_0$ & $\sigma_0$ & BR gain\\" "\n" r"\midrule" "\n")
    body = []
    for b in ORDER:
        if b not in rows:
            continue
        r = rows[b]
        br = sci(r["br_gain_rel_max"]) if "br_gain_rel_max" in r else "--"
        body.append(f"{b} & {sci(r['J_sum'], 3)} & {sci(r['clearing'])} & {pct(r['rel_clearing'])} & {pct(r['rel_ham_clearing'])} & {pct(r['rel_cons'])} & "
                    f"{sci(r['stock'])} & {r['S0']:.4f} & {r['holdings_gap']:.4f} & {r['mu0']:.4f} & {r['sigma0']:.4f} & {br}\\\\")
        if b in ("M1", "M2"):
            body.append(f"\\quad Riccati & & & & & & & {r['S0_ref']:.4f} & & {r['mu0_ref']:.4f} & {r['sigma0_ref']:.4f} & \\\\")
        if b == "M4":
            body.append(f"\\quad leading order$^\\ast$ & & & & & & & & & & {r['sigma0_ref']:.3f} & \\\\")
    return head + "\n".join(body) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="+", default=ORDER, choices=ORDER)
    ap.add_argument("--ckpt-dir", default=os.path.join(HERE, "checkpoints"))
    ap.add_argument("--suffix", default="", help="checkpoint file = <ckpt-dir>/<bench><suffix>.pt")
    ap.add_argument("--br-steps", type=int, default=2000, help="steps of the best-response check (0 = skip)")
    ap.add_argument("--out", default=os.path.join(HERE, "Tables"))
    ap.add_argument("--jobs", type=int, default=2, help="benchmarks evaluated in parallel")
    ap.add_argument("--worker", nargs=3, metavar=("BENCH", "CKPT", "JSON"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker(args.worker[0], args.worker[1], args.br_steps, args.worker[2])
    os.makedirs(args.out, exist_ok=True)
    procs, rows = [], {}
    pending = list(args.bench)
    while pending or procs:
        while pending and len(procs) < args.jobs:
            b = pending.pop(0)
            ck = os.path.join(args.ckpt_dir, f"{b}{args.suffix}.pt")
            js = os.path.join(args.out, f"row_{b}{args.suffix}.json")
            print(f"evaluating {b} from {ck}", flush=True)
            procs.append((b, js, subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", b, ck, js,
                                                   "--br-steps", str(args.br_steps)])))
        b, js, p = procs.pop(0)
        if p.wait() != 0:
            raise SystemExit(f"evaluation of {b} failed")
        rows[b] = json.load(open(js))
    import pandas as pd
    df = pd.DataFrame([rows[b] for b in ORDER if b in rows])
    df.to_csv(os.path.join(args.out, f"revision_table{args.suffix}.csv"), index=False)
    with open(os.path.join(args.out, f"revision_table{args.suffix}.tex"), "w") as f:
        f.write(latex(rows))
    print(df[["bench", "J_sum", "clearing", "rel_clearing", "rel_ham_clearing", "rel_cons", "stock", "S0", "holdings_gap", "mu0", "sigma0"]
             + (["br_gain_rel_max"] if "br_gain_rel_max" in df else [])].to_string(index=False))


if __name__ == "__main__":
    main()
