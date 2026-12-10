"""
Train one benchmark with the revised Reinforced-GAN (Algorithm 3.1 with Subroutines 3.2 and 3.3).

    python train.py --bench M2 --seed 1 --out runs/M2_seed1          # full protocol; resumable (rerun the same command)
    python train.py --bench M4 --quick --out runs/smoke_M4            # smoke test, a few minutes
    python train.py --bench M5 --seed 1 --out runs/M5_seed1 --time-budget 6900   # stop cleanly after ~2 h, then rerun

Protocol (Appendix C): rounds of generator and discriminator updates, then a final generator refit at the final prices
(5000 steps, lr 1e-3 -> 1e-4 after 2500 steps) and a best-response check (2000 steps against the frozen final prices).
  M1, M3  : schedule "short"   (8 rounds);  M3 uses the clearing penalty kappa = 1 in rounds 1-3 (initialization only)
  M2      : schedule "long12a" (12 rounds); no penalty
  M4, M5  : schedule "long12a" (12 rounds); kappa = 1, 0.1, 0.01, 0 in rounds 1-6, 7-8, 9-10, 11-12
Generator batch 1000 paths; discriminator batch 3000 paths (1000 with known drift); w_P = sg(30 C_0 / P_0) calibrated on
the first discriminator batch.  The final refit and the check use no penalty.
--hold 1e-3x4,3e-4x2 adds 4 rounds at lr 1e-3 and 2 at lr 3e-4, each block right after the last scheduled round at
that rate (so all earlier phases are unchanged and a run can be extended while it is in progress).
--append 3e-4/1e-4x4 adds 4 rounds at the end with generator lr 3e-4 and discriminator lr 1e-4.
--keep-rounds keeps the state after every round as <out>_round<k>.pt.

Outputs: <out>.csv (metrics after every round on 3000 fixed paths), <out>.pt (final networks, loadable by evaluate.py
and plot.py), <out>_state.pt (resume state).
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SCHEDULES = {   # (generator steps, discriminator steps, learning rate) per round
    "short": [(s, s, l) for s, l in zip([500, 1000, 1000, 2000, 2000, 2000, 2000, 2000], [1e-2] * 4 + [1e-3] * 4)],
    "long12a": [(s, s, l) for s, l in zip([500, 1000, 1000] + [2000] * 9, [1e-2] * 4 + [1e-3] * 4 + [3e-4] * 2 + [1e-4] * 2)],
    "quick": [(20, 20, 1e-2), (20, 20, 1e-3)],
}
ANNEAL = [1.0] * 6 + [0.1] * 2 + [0.01] * 2 + [0.0] * 2
PROTOCOLS = {
    "M1": dict(schedule="short", kappa=[0.0] * 8, clear_norm="absolute", dis_batch=1000),
    "M2": dict(schedule="long12a", kappa=[0.0] * 12, clear_norm="absolute", dis_batch=3000),
    "M3": dict(schedule="short", kappa=[1.0] * 3 + [0.0] * 5, clear_norm="relative", dis_batch=1000),
    "M4": dict(schedule="long12a", kappa=ANNEAL, clear_norm="relative", dis_batch=3000),
    "M5": dict(schedule="long12a", kappa=ANNEAL, clear_norm="relative", dis_batch=3000),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, choices=list(PROTOCOLS))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true", help="two short rounds, short refit and check (smoke test)")
    ap.add_argument("--append", default="",
                    help="extra rounds at the end of the schedule as GLR[/DLR]xK, e.g. 3e-4/1e-4x4 (generator 3e-4, "
                         "discriminator 1e-4, 4 rounds; no penalty)")
    ap.add_argument("--keep-rounds", action="store_true", help="also keep the state after every round (<out>_round<k>.pt)")
    ap.add_argument("--dis-lr-cap", type=float, default=float("inf"),
                    help="upper bound on the discriminator learning rate (e.g. 1e-3: rounds scheduled at 1e-2 use 1e-3)")
    ap.add_argument("--final-steps", type=int, default=5000)
    ap.add_argument("--final-lr", type=float, default=1e-3, help="final refit: this rate, divided by 10 halfway")
    ap.add_argument("--br-steps", type=int, default=2000, help="best-response check (0 = skip)")
    ap.add_argument("--kappa", default="", help="override the per-round generator penalty, e.g. 0x12 or 1x6,0.1x2,0.01x2,0x2")
    ap.add_argument("--price-init", default="random", choices=["random", "frictionless"],
                    help="initial discriminator: random networks, or constant frictionless prices")
    ap.add_argument("--wP", type=float, default=None,
                    help="fix the price weight w_P instead of calibrating it on the first discriminator batch (needed with "
                         "--price-init frictionless, whose terminal error is ~0 at the start)")
    ap.add_argument("--hold", default="",
                    help="extra rounds as LRxK[,LRxK...], e.g. 1e-3x4,3e-4x2; each block goes right after the last "
                         "scheduled round at that learning rate")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--time-budget", type=float, default=1e12, help="seconds; stop after the current phase, rerun to resume")
    args = ap.parse_args()

    import rgan
    rgan.init(args.bench)
    import numpy as np
    import torch
    torch.set_num_threads(args.threads)

    proto = dict(PROTOCOLS[args.bench])
    if args.kappa:
        proto["kappa"] = []
        for part in args.kappa.split(","):
            v, _, n = part.partition("x")
            proto["kappa"] += [float(v)] * int(n or 1)
    proto["price_init"] = args.price_init
    if args.quick:
        proto["schedule"] = "quick"
        proto["kappa"] = [1.0, 0.0] if proto["kappa"][0] > 0 else [0.0, 0.0]
        args.final_steps, args.br_steps = 20, min(args.br_steps, 20)
    sched = list(SCHEDULES[proto["schedule"]])
    assert len(proto["kappa"]) == len(sched)
    if args.hold:   # extra rounds, each block after the last scheduled round at its rate (earlier phases unchanged)
        extra = {}
        for part in args.hold.split(","):
            lr_s, _, n = part.partition("x")
            last = max(i for i, s in enumerate(sched) if abs(s[2] - float(lr_s)) < 1e-12)
            extra[last] = extra.get(last, 0) + int(n)
        new_sched, new_kappa = [], []
        for i, s in enumerate(sched):
            new_sched += [s] * (1 + extra.get(i, 0))
            new_kappa += [proto["kappa"][i]] * (1 + extra.get(i, 0))
        sched, proto["kappa"], proto["hold"] = new_sched, new_kappa, args.hold
    sched = [(gs, ds, lr, lr) for gs, ds, lr in sched]   # (gen steps, dis steps, gen lr, dis lr)
    if args.append:   # extra rounds at the end of the schedule, possibly with different generator/discriminator rates
        for part in args.append.split(","):
            lrs, _, n = part.partition("x")
            glr, _, dlr = lrs.partition("/")
            gs, ds = sched[-1][:2]
            sched += [(gs, ds, float(glr), float(dlr or glr))] * int(n)
            proto["kappa"] = list(proto["kappa"]) + [0.0] * int(n)
        proto["append"] = args.append
    if args.dis_lr_cap < float("inf"):
        proto["dis_lr_cap"] = args.dis_lr_cap
    phases = []
    for k, (gs, ds, glr, dlr) in enumerate(sched):
        phases += [("gen", k, gs, glr), ("dis", k, ds, min(dlr, args.dis_lr_cap))]
    phases.append(("gen", "final", args.final_steps, args.final_lr))
    if args.br_steps > 0:
        phases.append(("br", "check", args.br_steps, 1e-3))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t_start = time.time()
    torch.manual_seed(1771)
    dW_eval = torch.normal(0, np.sqrt(rgan.DT), (500 if args.quick else 3000, rgan.T))
    ref = rgan.reference(dW_eval)
    state_file = f"{args.out}_state.pt"
    if os.path.exists(state_file):
        st = torch.load(state_file, weights_only=False)
        gen, dis = rgan.new_generator(), rgan.new_discriminator()
        gen.load_state_dict(st["generator"]); dis.load_state_dict(st["discriminator"])
        rows, done, wP = st["rows"], st["done"], st["wP"]
        print(f"resumed after phase {done}", flush=True)
    else:
        torch.manual_seed(args.seed)
        gen, dis = rgan.new_generator(), rgan.new_discriminator()
        if args.price_init == "frictionless":
            rgan.frictionless_init(dis)
        rows, done, wP = [], 0, args.wP

    def log(stage, extra=None):
        r = dict(bench=args.bench, seed=args.seed, stage=stage, elapsed_s=round(time.time() - t_start))
        r.update(rgan.training_metrics(gen, dis, dW_eval, ref))
        r.update(extra or {})
        rows.append(r)
        print(json.dumps(r), flush=True)
        import pandas as pd
        pd.DataFrame(rows).to_csv(f"{args.out}.csv", index=False)

    def save(i):
        torch.save(dict(generator=gen.state_dict(), discriminator=dis.state_dict(), rows=rows, done=i, wP=wP), state_file + ".tmp")
        os.replace(state_file + ".tmp", state_file)

    print(f"bench={args.bench} N={rgan.N} q={rgan.Q} known_drift={rgan.KNOWN} seed={args.seed} schedule={proto['schedule']} "
          f"kappa={proto['kappa']} clear_norm={proto['clear_norm']} dis_batch={proto['dis_batch']} phases={len(phases)}", flush=True)
    if done == 0 and not rows:
        log("start")
    for i in range(done, len(phases)):
        kind, k, steps, lr = phases[i]
        seed = args.seed * 100000 + i
        t0 = time.time()
        print(f"phase {i + 1}/{len(phases)}: {kind} {k} steps={steps} lr={lr}", flush=True)
        if kind == "gen":
            kappa = proto["kappa"][k] if isinstance(k, int) else 0.0
            rgan.gen_phase(gen, dis, steps, 1000, lr, seed, kappa=kappa, sched_step=max(1, steps // 2) if k == "final" else 10000)
            if k == "final":
                log("final")
                rgan.save_checkpoint(f"{args.out}.pt", gen, dis, source=os.path.basename(args.out), wP=wP,
                                     clear_norm=proto["clear_norm"], br_seed=seed + 1, br_eval_seed=1771, protocol=proto)
        elif kind == "dis":
            wP = rgan.dis_phase(gen, dis, steps, proto["dis_batch"], lr, seed, wP_fixed=wP, wfac=30.0, clear_norm=proto["clear_norm"])
            log(f"round{k + 1}", {"wP": wP, "kappa_gen": proto["kappa"][k]})
        else:
            br = rgan.best_response_check(gen, dis, steps=steps, seed=seed, dW=dW_eval)
            r = dict(bench=args.bench, seed=args.seed, stage="best_response_check", **br)
            rows.append(r)
            print(json.dumps(r), flush=True)
            import pandas as pd
            pd.DataFrame(rows).to_csv(f"{args.out}.csv", index=False)
        save(i + 1)
        if args.keep_rounds and kind == "dis":
            import shutil
            shutil.copyfile(state_file, f"{args.out}_round{k + 1}.pt")
        print(f"phase {i + 1} took {time.time() - t0:.0f}s", flush=True)
        if time.time() - t_start > args.time_budget and i + 1 < len(phases):
            print("time budget reached; rerun the same command to resume", flush=True)
            return
    print(f"DONE: {args.out}.pt", flush=True)


if __name__ == "__main__":
    main()
