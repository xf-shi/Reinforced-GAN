"""
Cross-fitting check (discussion after the adjoint theorem, Section 3.3).

In rgan.adjoint_plus the coefficients of Y^+ applied to a path are fitted on the other fold, but the control variate of
that fold uses coefficients fitted on the path's own fold, so Y^+ depends on the path's future through a term of order
1/M.  At the final networks, this script compares, on the 20000 paths of rgan.table_row (seed 1):
    two        the scheme as implemented (rgan.adjoint_plus);
    third      the control-variate coefficients fitted on an independent third sample (10000 paths, seed 3, the size
               of one fold), which removes the dependence;
    reshuffle  the implemented scheme with the paths reassigned to the two folds (seed 5), as a scale for the sampling
               variability of the fit.
It reports the root-mean-square change of Y^+ relative to its root mean square, and rho_Ham and rho_cons of
rgan.table_row for the three versions.

    python check_crossfit.py                 # all benchmarks -> Tables/crossfit_check.json
    python check_crossfit.py --bench M3 --jobs 1
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["M1", "M2", "M3", "M4", "M5"]


def worker(bench, ckpt_dir):
    sys.path.insert(0, HERE)
    import numpy as np
    import torch
    import rgan
    rgan.init(bench)
    torch.set_num_threads(1)
    T, DT, N = rgan.T, rgan.DT, rgan.N
    gen, dis, _ = rgan.load_checkpoint(os.path.join(ckpt_dir, f"{bench}.pt"))

    def sim(n, seed):
        dW = rgan.eval_paths(n, seed=seed)
        a, phi, X, W = rgan.controls(gen, dW, grad=False)
        mu, sig, _, _ = rgan.prices(dis, X, phi, W, dW, grad=False)
        return a, phi, mu, sig, W

    def labels_states(phi, mu, sig, W):
        b = rgan.driver(phi, mu, sig, W)
        Qlab = -DT * torch.flip(torch.cumsum(torch.flip(b, dims=[1]), dim=1), dims=[1])
        R = torch.cat([phi[:, :T - 1, :], W[:, :T - 1, None]], dim=2).permute(1, 0, 2)
        Rf = torch.cat([phi[:, :T, :], W[:, :T, None]], dim=2).permute(1, 0, 2)
        return Qlab, R, Rf

    def cv_external(Qd_fit, Rf_fit, Rf_ev, ridge=1e-3):
        """rgan.martingale_cv with the coefficients fitted on an independent sample and evaluated on Rf_ev."""
        p = Rf_fit.shape[2]
        jB2 = 2 * p
        Af = Rf_fit[1:].double()
        m = Af.mean(1, keepdim=True); s = Af.std(1, unbiased=False, keepdim=True).clamp_min(1e-6)
        H = rgan.features((Af - m) / s)
        Rm = torch.eye(H.shape[-1], dtype=torch.float64); Rm[0, 0] = 0
        G = H.transpose(1, 2) @ H + ridge * H.shape[1] * Rm
        Theta = torch.cholesky_solve(H.transpose(1, 2) @ Qd_fit[1:].double(), torch.linalg.cholesky(G))
        A = Rf_ev[1:].double(); Rc = A.clone(); Rc[:, :, p - 1] = Rf_ev[:-1, :, p - 1].double()
        Hn = rgan.features((A - m) / s); Hc = rgan.features((Rc - m) / s)
        Hc[:, :, jB2] = Hc[:, :, jB2] + DT / s[:, :, p - 1] ** 2
        return ((Hn - Hc) @ Theta).to(Qd_fit.dtype)

    def diag(a, V):
        I = rgan.psi(V / rgan.LAM_EFF)
        A = a[:, :T - 1]
        RB = float(((I.sum(2) / N) ** 2).mean()); G = float(((A.abs().sum(2) / N) ** 2).mean())
        return dict(ham_clearing=RB, rel_ham_clearing=float(np.sqrt(RB / G)),
                    rel_cons=float(torch.sqrt(((A - I) ** 2).sum((1, 2)).mean() / (A ** 2).sum((1, 2)).mean())))

    with torch.no_grad():
        a, phi, mu, sig, W = sim(20000, 1)
        Qlab, R, Rf = labels_states(phi, mu, sig, W)
        V2 = rgan.adjoint_plus(phi, mu, sig, W)[0][:, :T - 1]
        _, phi3, mu3, sig3, W3 = sim(10000, 3)
        Q3, _, Rf3 = labels_states(phi3, mu3, sig3, W3)
        cv = cv_external(Q3.permute(1, 0, 2), Rf3, Rf)
        cum = torch.flip(torch.cumsum(torch.flip(cv, dims=[0]), dim=0), dims=[0])
        V3 = rgan.ridge_V((Qlab[:, 1:, :] - cum.permute(1, 0, 2)).permute(1, 0, 2), R).permute(1, 0, 2)
        perm = torch.randperm(a.shape[0], generator=torch.Generator().manual_seed(5))
        Vp = rgan.adjoint_plus(phi[perm], mu[perm], sig[perm], W[perm])[0][:, :T - 1][torch.argsort(perm)]
    rms = lambda x: float(torch.sqrt((x ** 2).mean()))
    row = dict(bench=bench, rel_change_third=rms(V3 - V2) / rms(V2), rel_change_reshuffle=rms(Vp - V2) / rms(V2),
               two=diag(a, V2), third=diag(a, V3), reshuffle=diag(a, Vp))
    print("ROW " + json.dumps(row), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="+", default=ORDER)
    ap.add_argument("--ckpt-dir", default=os.path.join(HERE, "checkpoints"))
    ap.add_argument("--out", default=os.path.join(HERE, "Tables"))
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker(args.worker, args.ckpt_dir)
    rows, todo, running = {}, list(args.bench), []
    while todo or running:
        while todo and len(running) < args.jobs:
            b = todo.pop(0)
            running.append((b, subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", b, "--ckpt-dir",
                                                 args.ckpt_dir], stdout=subprocess.PIPE, text=True)))
        b, p = running.pop(0)
        out, _ = p.communicate()
        line = [l for l in out.splitlines() if l.startswith("ROW ")]
        if p.returncode or not line:
            sys.exit(f"{b}: worker failed")
        rows[b] = json.loads(line[0][4:])
    rows = [rows[b] for b in ORDER if b in rows]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "crossfit_check.json"), "w") as f:
        json.dump(rows, f, indent=1)
    pct = lambda x: f"{100 * x:.3f}%"
    print(f"{'':4} {'dY third':>9} {'dY reshuf':>9} | {'rho_Ham two':>11} {'third':>9} | {'rho_cons two':>12} {'third':>8}")
    for r in rows:
        print(f"{r['bench']:4} {pct(r['rel_change_third']):>9} {pct(r['rel_change_reshuffle']):>9} | "
              f"{pct(r['two']['rel_ham_clearing']):>11} {pct(r['third']['rel_ham_clearing']):>9} | "
              f"{pct(r['two']['rel_cons']):>12} {pct(r['third']['rel_cons']):>8}")


if __name__ == "__main__":
    main()
