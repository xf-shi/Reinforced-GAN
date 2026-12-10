"""
Figures of Section 4 for the revision, in the style of the original figures (DeepEquilibriumModels.visualize_comparison).

    python plot.py                                  # all three cases, from checkpoints/, into Plots/
    python plot.py --case 2agents_power1.5 --path 0 # one case, another simulated path

For each case and quantity (phi_dot, phi, sigma, mu) it writes Plots/comp_round=1_<quantity>_<case>.{png,pdf,svg}
(the PDF and SVG files are vector graphics with editable text; --formats selects the formats):
  10agents_power2   : M2 (learned drift), M1 (known drift), Riccati ground truth; agents 2 and 4
  2agents_power1.5  : M4 (learned drift), M3 (known drift), leading order at lambda_eff; agents 1 and 2
  10agents_power1.5 : M5 (learned drift) and the frictionless equilibrium (not in the trading-rate panel); agents 2 and 4
One simulated path of the evaluation paths (seed 0) is shown, as in the original figures.
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = {
    "10agents_power2": dict(series=[("Reinforced-GAN (Mu Unknown)", "M2"), ("Reinforced-GAN (Mu Known)", "M1")],
                            agents=[1, 3], path=0, ref_in_rates=True),
    "2agents_power1.5": dict(series=[("Reinforced-GAN (Mu Unknown)", "M4"), ("Reinforced-GAN (Mu Known)", "M3")],
                             agents=[0, 1], path=-1, ref_in_rates=True),
    "10agents_power1.5": dict(series=[("Reinforced-GAN (Mu Unknown)", "M5")],
                              agents=[1, 3], path=0, ref_in_rates=False),
}


def _also_save_vector(formats):
    """DeepEquilibriumModels.visualize_comparison saves PNG files; save the same figure in the other formats too."""
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.family"] = "DejaVu Sans"   # matplotlib's own font: the same output on every machine
    matplotlib.rcParams["svg.fonttype"] = "none"   # text stays text in the SVG files
    matplotlib.rcParams["pdf.fonttype"] = 42       # TrueType fonts in the PDF files
    savefig = plt.savefig

    def save(fname, *a, **k):
        root, ext = os.path.splitext(str(fname))
        if ext != ".png":
            return savefig(fname, *a, **k)
        for fmt in formats:
            savefig(f"{root}.{fmt}", *a, **k)

    plt.savefig = save


def worker(case, ckpt_dir, out, path, suffix="", formats=("png", "pdf", "svg")):
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, HERE)
    _also_save_vector(formats)
    import rgan
    cfg = CASES[case]
    obs = cfg["path"] if path is None else path
    entries = []
    for label, bench in cfg["series"]:
        rgan.init(bench)
        gen, dis, _ = rgan.load_checkpoint(os.path.join(ckpt_dir, f"{bench}{suffix}.pt"))
        dW = rgan.eval_paths()
        a, phi, mu, sig = rgan.trajectories(gen, dis, dW)
        entries.append((label, mu, sig, a, phi))
    ref_name, (a_r, phi_r, mu_r, sig_r, _) = rgan.reference(dW)
    entries.append((ref_name, mu_r, sig_r, a_r if cfg["ref_in_rates"] else None, phi_r))
    DEM = rgan.DEM
    DEM.drive_dir = out
    os.makedirs(os.path.join(out, "Plots"), exist_ok=True)
    labels = [e[0] for e in entries]
    DEM.visualize_comparison(DEM.TIMESTAMPS, [e[1][obs, :] for e in entries], 0, case, "mu", labels, comment="")
    DEM.visualize_comparison(DEM.TIMESTAMPS, [e[2][obs, :] for e in entries], 0, case, "sigma", labels, comment="")
    rates = [(e[0], e[3]) for e in entries if e[3] is not None]
    DEM.visualize_comparison(DEM.TIMESTAMPS, [r[obs, :, n] for _, r in rates for n in cfg["agents"]], 0, case, "phi_dot",
                             [f"{lab}\n - Agent {n + 1}" for lab, _ in rates for n in cfg["agents"]], comment="", expand=False)
    DEM.visualize_comparison(DEM.TIMESTAMPS, [e[4][obs, :-1, n] for e in entries for n in cfg["agents"]], 0, case, "phi",
                             [f"{e[0]}\n - Agent {n + 1}" for e in entries for n in cfg["agents"]], comment="", expand=False)
    for q in ["phi_dot", "phi", "sigma", "mu"]:
        for fmt in formats:
            print(os.path.join(out, "Plots", f"comp_round=1_{q}_{case}.{fmt}"), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs="+", default=list(CASES), choices=list(CASES))
    ap.add_argument("--ckpt-dir", default=os.path.join(HERE, "checkpoints"))
    ap.add_argument("--out", default=HERE, help="figures go to <out>/Plots")
    ap.add_argument("--suffix", default="", help="checkpoint file = <ckpt-dir>/<bench><suffix>.pt")
    ap.add_argument("--path", type=int, default=None, help="index of the plotted evaluation path (default as in the original figures)")
    ap.add_argument("--formats", nargs="+", default=["png", "pdf", "svg"], choices=["png", "pdf", "svg", "eps"])
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker(args.worker, args.ckpt_dir, args.out, args.path, args.suffix, tuple(args.formats))
    for case in args.case:   # one process per case: the model constants depend on (N, q)
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", case, "--ckpt-dir", args.ckpt_dir, "--out", args.out,
               "--suffix", args.suffix, "--formats", *args.formats]
        if args.path is not None:
            cmd += ["--path", str(args.path)]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
