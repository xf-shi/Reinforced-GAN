"""
Reinforced-GAN, revised algorithm (Algorithms 3.1-3.3 of the revision) for the benchmarks of Section 4.

  M1: 10 agents, quadratic cost, known drift        M2: 10 agents, quadratic cost, learned drift
  M3: 2 agents, 3/2-power cost, known drift         M4: 2 agents, 3/2-power cost, learned drift
  M5: 10 agents, 3/2-power cost, learned drift

Generator (Algorithm 3.2): each agent's original utility only, with agent weights omega_n; the candidate prices are
  computed along the current states and enter the loss as given processes (detached). No clearing term, no adjoint.
  The clearing penalty kappa > 0 is used only in the initialization rounds of the 3/2-power benchmarks.
Discriminator (Algorithm 3.3): terminal-price loss + clearing of the trades implied by the agents' first-order
  conditions at the current prices.  The adjoint seen by the trade at t_k, Y^+_k = E[L_{k+1} | F_k], is a cross-fitted
  ridge regression on (phi_1, ..., phi_N, B) with features (1, u, u^2); the labels are corrected by the martingale part
  of the fitted adjoint (conditional expectations over the Gaussian increment are exact).  mu_0 is pinned by the
  clearing condition at t_0.  With known drift the clearing term vanishes identically and only the terminal-price
  loss is used.  mode="aonly" replaces the clearing term by the clearing of the generator's actual (frozen) trades
  (Section 4.4 comparison); this term does not depend on the price parameters.

The model constants (Riccati ground truth, leading order, network classes) come from DeepEquilibriumModels.py in the
repository root.  Call init(bench) once per process before anything else.
"""
import os
import sys
import copy
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")      # all experiments run on CPU; keeps every tensor on one device
import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCHMARKS = {   # name: (N agents, cost power q, drift known in closed form)
    "M1": (10, 2, True), "M2": (10, 2, False), "M3": (2, 1.5, True), "M4": (2, 1.5, False), "M5": (10, 1.5, False)}

DEM = None       # the DeepEquilibriumModels module, configured for the benchmark
BENCH = None


def init(bench):
    """Configure the regime of DeepEquilibriumModels for `bench` and import it (once per process)."""
    global DEM, BENCH, N, T, DT, LAM, Q, GAMMA, XI, LAM_EFF, KNOWN
    if DEM is not None:   # benchmarks with the same (N, q) share the model constants; only the drift flag differs
        if BENCHMARKS[bench][:2] != BENCHMARKS[BENCH][:2]:
            raise RuntimeError(f"rgan is already initialized for {BENCH}; use a new process for {bench}")
        BENCH, KNOWN = bench, BENCHMARKS[bench][2]
        return DEM
    n, q, known = BENCHMARKS[bench]
    os.environ["RG_N"], os.environ["RG_POWER"] = str(n), str(q)
    sys.path.insert(0, REPO_ROOT)
    cwd = os.getcwd()
    os.chdir(REPO_ROOT)                                 # DeepEquilibriumModels reads eva.txt from the working directory
    try:
        import DeepEquilibriumModels as dem
    finally:
        os.chdir(cwd)
    DEM, BENCH = dem, bench
    N, T, DT, LAM, Q = dem.N_AGENT, dem.T, dem.DT, dem.LAM, dem.COST_POWER
    GAMMA, XI = dem.GAMMA_LIST, dem.XI_LIST
    LAM_EFF = Q * LAM / 2                               # the running cost is LAM/2 |a|^q = LAM_EFF |a|^q / q
    KNOWN = known
    return dem


# ----------------------------------------------------------------------------------------------------------- networks
def new_generator():
    """One network per time step; input (phi_1 - phibar_1, ..., phi_N - phibar_N, B, 1), output the N trading rates."""
    return DEM.ModelFactory(T, "generator", 2 + N, [50, 50, 50], N, 1e-2, 0.1, 1e4, retrain=True, drive_dir=".").model


def new_discriminator():
    """sigma_k: networks of a constant input (k = 0..K-1); mu_k: networks of the state (k = 0..K-1); last module: S_0."""
    return DEM.ModelFactory(2 * T + 1, "discriminator", 2 + N, [50, 50, 50], 1, 1e-2, 0.1, 2e4, use_s0=True,
                            retrain=True, constant_len=T, drive_dir=".").model


@torch.no_grad()
def frictionless_init(dis):
    """Start the discriminator at the frictionless equilibrium: sigma = alpha, mu = gamma_bar alpha^2 s (constant outputs:
    zero last-layer weights, biases set) and S_0 = (beta - mu_bar) T, so that the terminal condition holds in mean."""
    mu_bar = float(DEM.GAMMA_BAR * DEM.ALPHA ** 2 * DEM.S)
    for k in range(T):
        last = dis.model[k].layer_lst[-1]; last.weight.zero_(); last.bias.fill_(float(DEM.ALPHA))
        last = dis.model[T + k].layer_lst[-1]; last.weight.zero_(); last.bias.fill_(mu_bar)
    s0 = dis.model[-1].s_0
    s0.weight.fill_((DEM.BETA - mu_bar) * DEM.TR); s0.bias.zero_()


def save_checkpoint(path, gen, dis, **meta):
    torch.save(dict(bench=BENCH, generator=gen.state_dict(), discriminator=dis.state_dict(), meta=meta), path)


def load_checkpoint(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck["bench"] != BENCH:
        raise ValueError(f"{path} is a checkpoint for {ck['bench']}, not {BENCH}")
    gen, dis = new_generator(), new_discriminator()
    gen.load_state_dict(ck["generator"]); dis.load_state_dict(ck["discriminator"])
    return gen, dis, ck.get("meta", {})


def stacked_mlp(nets, X):
    """Evaluate K networks of identical shape on K inputs at once: X (K, M, d) -> (K, M, out)."""
    L = len(nets[0].layer_lst)
    Ws = [torch.stack([m.layer_lst[i].weight for m in nets]) for i in range(L)]
    bs = [torch.stack([m.layer_lst[i].bias for m in nets]) for i in range(L)]
    h = X
    for i in range(L - 1):
        h = torch.tanh(torch.baddbmm(bs[i].unsqueeze(1), h, Ws[i].transpose(1, 2)))
    return torch.baddbmm(bs[-1].unsqueeze(1), h, Ws[-1].transpose(1, 2))


# -------------------------------------------------------------------------------------------------------- simulation
def psi(u):
    """Inverse marginal cost up to scale: psi_q(u) = sign(u) |u|^{1/(q-1)} (identity for q = 2)."""
    return u if Q == 2 else torch.sign(u) * torch.abs(u) ** (1 / (Q - 1))


def controls(gen, dW, grad):
    """Forward simulation of the holdings under the generator. Returns trading rates (M, K, N), holdings (M, K+1, N),
    network inputs (K, M, N+2) and the Brownian path (M, K+1)."""
    n = dW.shape[0]
    W = DEM.get_W(dW)
    one = torch.ones((n, 1))
    mu_bar = DEM.GAMMA_BAR * DEM.ALPHA ** 2 * DEM.S
    phi_t = (DEM.S * DEM.GAMMA_BAR / GAMMA).expand(n, N)
    phis, pdots, xs = [phi_t], [], []
    with torch.set_grad_enabled(grad):
        for t in range(T):
            phi_bar = mu_bar / GAMMA / DEM.ALPHA ** 2 - XI / DEM.ALPHA * W[:, t:t + 1]   # frictionless reference position
            x = torch.cat((phi_t - phi_bar, W[:, t:t + 1], one), dim=1)
            xs.append(x.detach())
            a = gen((t, x))
            phi_t = phi_t + a * DT
            pdots.append(a); phis.append(phi_t)
    return torch.stack(pdots, dim=1), torch.stack(phis, dim=1), torch.stack(xs), W


def prices(dis, X, phi, W, dW, grad):
    """Candidate prices along the given states: mu (M, K), sigma (M, K), terminal stock price (M,), S_0."""
    n = dW.shape[0]
    with torch.set_grad_enabled(grad):
        sig = torch.abs(stacked_mlp(list(dis.model[:T]), torch.ones((T, 1, 1))))[:, 0, 0]
        sigma = sig.unsqueeze(0).expand(n, T)
        if KNOWN:   # closed-form drift: mu = N^{-1} sum_n gamma_n sigma (sigma phi_n + xi_n B)
            ph = phi[:, :-1, :].detach()
            mu = torch.sum(GAMMA * sigma[:, :, None] * (sigma[:, :, None] * ph + XI * W[:, :-1, None]), dim=2) / N
        else:
            mu = stacked_mlp(list(dis.model[T:2 * T]), X)[..., 0].T
        s0 = dis.model[-1](torch.ones((1, 1)))[0, 0]
        stock_T = s0 + torch.sum(mu * DT + sigma * dW, dim=1)
    return mu, sigma, stock_T, s0


def utility_terms(phi_dot, phi, mu, sigma, W):
    """Per-path, per-agent running cost sum_k [ -mu phi + gamma/2 (sigma phi + xi B)^2 + LAM/2 |a|^q ] dt: (M, N)."""
    ph = phi[:, :-1, :]
    c = -mu[:, :, None] * ph + GAMMA / 2 * (sigma[:, :, None] * ph + XI * W[:, :-1, None]) ** 2 + LAM / 2 * torch.abs(phi_dot) ** Q
    return c.sum(1) * DT


def driver(phi, mu, sigma, W):
    """Driver of the inventory adjoint: dY_n = b_n dt + Z_n dB, b_n = gamma_n sigma (sigma phi_n + xi_n B) - mu."""
    ph = phi[:, :-1, :]
    return GAMMA * sigma[:, :, None] * (sigma[:, :, None] * ph + XI * W[:, :-1, None]) - mu[:, :, None]


def terminal_target(W):
    return DEM.BETA * DEM.TR + DEM.ALPHA * W[:, -1]


# ------------------------------------------------------------------------------------- conditional expectations (D.1)
def features(u):
    one = torch.ones_like(u[..., :1])
    return torch.cat([one, u, u ** 2], dim=-1)


def ridge_V(Qlab, R, ridge=1e-3):
    """Cross-fitted ridge regression E-hat_k: Qlab (K', M, N) labels (with grad), R (K', M, p) states (no grad).
    Two folds; coefficients fitted on one fold are evaluated on the other.  Unpenalized intercept."""
    K1, M, p = R.shape
    half = M // 2
    folds = [slice(0, half), slice(half, M)]
    preds = []
    for fit, ev in [(folds[1], folds[0]), (folds[0], folds[1])]:
        A = R[:, fit].double()
        m = A.mean(1, keepdim=True); s = A.std(1, unbiased=False, keepdim=True).clamp_min(1e-6)
        def h(Xs):
            return features((Xs.double() - m) / s)
        H = h(A)
        Rm = torch.eye(H.shape[-1], dtype=torch.float64); Rm[0, 0] = 0
        G = H.transpose(1, 2) @ H + ridge * H.shape[1] * Rm
        Theta = torch.cholesky_solve(H.transpose(1, 2) @ Qlab[:, fit].double(), torch.linalg.cholesky(G))
        preds.append((h(R[:, ev]) @ Theta).to(Qlab.dtype))
    return torch.cat(preds, dim=1)


def martingale_cv(Qd, Rf, ridge=1e-3):
    """Martingale part of the fitted adjoint, one step at a time: cv_k = Yhat_{k+1}(R_{k+1}) - E[Yhat_{k+1}(R_{k+1}) | F_k],
    with Yhat_{k+1} the cross-fitted quadratic fit of the label at k+1.  phi_{k+1} is F_k-measurable and only B moves,
    so E[u_B^2 | F_k] = u_B(B_k)^2 + dt / s_B^2 is exact.  Qd (K, M, N) detached labels; Rf (K, M, p) states, last
    coordinate B.  Returns (K-1, M, N)."""
    K, M, p = Rf.shape
    jB2 = 2 * p                                           # column of u_B^2 in (1, u, u^2)
    half = M // 2
    folds = [slice(0, half), slice(half, M)]
    A = Rf[1:].double(); Rc = A.clone(); Rc[:, :, p - 1] = Rf[:-1, :, p - 1].double()   # (phi_{k+1}, B_k)
    out = []
    for fit, ev in [(folds[1], folds[0]), (folds[0], folds[1])]:
        Af = A[:, fit]
        m = Af.mean(1, keepdim=True); s = Af.std(1, unbiased=False, keepdim=True).clamp_min(1e-6)
        H = features((Af - m) / s)
        Rm = torch.eye(H.shape[-1], dtype=torch.float64); Rm[0, 0] = 0
        G = H.transpose(1, 2) @ H + ridge * H.shape[1] * Rm
        Theta = torch.cholesky_solve(H.transpose(1, 2) @ Qd[1:, fit].double(), torch.linalg.cholesky(G))
        Hn = features((A[:, ev] - m) / s)
        Hc = features((Rc[:, ev] - m) / s)
        Hc[:, :, jB2] = Hc[:, :, jB2] + DT / s[:, :, p - 1] ** 2
        out.append(((Hn - Hc) @ Theta).to(Qd.dtype))
    return torch.cat(out, dim=1)


def adjoint_plus(phi, mu, sigma, W):
    """Y^+_k = E-hat_k[L_{k+1} - Mtilde_k] for k = 0..K-2 (the trade at t_{K-1} has adjoint 0): returns (M, K, N)
    in the scaled form used by the clearing term (labels -dt sum_{j>k} b_j).  Differentiable in the prices."""
    b = driver(phi, mu, sigma, W)
    Qlab = -DT * torch.flip(torch.cumsum(torch.flip(b, dims=[1]), dim=1), dims=[1])       # L_k, k = 0..K-1
    R = torch.cat([phi[:, :T - 1, :], W[:, :T - 1, None]], dim=2).detach().permute(1, 0, 2)
    Rf = torch.cat([phi[:, :T, :], W[:, :T, None]], dim=2).detach().permute(1, 0, 2)
    cv = martingale_cv(Qlab.detach().permute(1, 0, 2), Rf)                                # (K-1, M, N)
    cum = torch.flip(torch.cumsum(torch.flip(cv, dims=[0]), dim=0), dims=[0])             # Mtilde_k
    Qnext = Qlab[:, 1:, :] - cum.permute(1, 0, 2)                                         # L_{k+1} - Mtilde_k
    Vhat = ridge_V(Qnext.permute(1, 0, 2), R).permute(1, 0, 2)
    return torch.cat([Vhat, torch.zeros_like(b[:, T - 1:T, :])], dim=1), b


# ---------------------------------------------------------------------------------------------------------- training
def make_opt(params, lr, step, decay=0.1):
    opt = torch.optim.Adam(params, lr=lr)
    return opt, torch.optim.lr_scheduler.StepLR(opt, step_size=step, gamma=decay)


def gen_phase(gen, dis, steps, batch, lr, seed, fixed_price_gen=None, kappa=0.0, sched_step=10000, log_every=500):
    """Algorithm 3.2. If fixed_price_gen is given, the prices are evaluated along the states of that (frozen)
    generator, so that they do not respond to the deviation (best-response check)."""
    torch.manual_seed(seed)
    opt, sch = make_opt(gen.parameters(), lr, sched_step)
    for p in dis.parameters():
        p.requires_grad_(False)
    t0 = time.time()
    for it in range(steps):
        opt.zero_grad()
        dW = torch.normal(0, np.sqrt(DT), (batch, T))
        lf = DEM.LossFactory(dW, normalize=True)          # normalize=True: agent weights omega_n = (max|xi| / |xi_n|)^2
        phi_dot, phi, X, W = controls(gen, dW, grad=True)
        if fixed_price_gen is None:
            mu, sigma, _, _ = prices(dis, X, phi, W, dW, grad=False)
        else:
            _, phi_b, X_b, _ = controls(fixed_price_gen, dW, grad=False)
            mu, sigma, _, _ = prices(dis, X_b, phi_b, W, dW, grad=False)
        loss = lf.utility_loss(phi_dot, phi, mu.detach(), sigma.detach(), power=Q)
        if kappa > 0:   # initialization only: clearing penalty of the earlier implementation
            loss = loss + kappa * lf.clearing_loss(phi_dot, power=2)
        loss.backward(); opt.step(); sch.step()
        if log_every and (it + 1) % log_every == 0:
            print(f"  gen {it + 1}/{steps} loss={loss.item():.5f} {(time.time() - t0) / (it + 1):.3f}s/step", flush=True)
    for p in dis.parameters():
        p.requires_grad_(True)


def dis_phase(gen, dis, steps, batch, lr, seed, mode="regression", wP_fixed=None, wfac=30.0, clear_norm="absolute",
              C_D=1.0, log_every=500):
    """Algorithm 3.3. Loss = w_P * P + C_D * C + 1e-3 (mean mu^2 + mean sigma^2), P the terminal-price error and C the
    clearing term.  w_P = sg(wfac * C_0 / P_0) is calibrated on the first batch when wP_fixed is None (learned drift);
    with known drift w_P = 1 and C = 0.  clear_norm="relative" divides C by sg(sum_k (sum_n |I_n|)^2).  Returns w_P."""
    torch.manual_seed(seed)
    opt, sch = make_opt(dis.parameters(), lr, 20000)
    for p in gen.parameters():
        p.requires_grad_(False)
    wP = 1.0 if KNOWN else wP_fixed
    t0 = time.time()
    for it in range(steps):
        opt.zero_grad()
        dW = torch.normal(0, np.sqrt(DT), (batch, T))
        phi_dot, phi, X, W = controls(gen, dW, grad=False)
        mu, sigma, stock_T, _ = prices(dis, X, phi, W, dW, grad=True)
        P = torch.mean((stock_T - terminal_target(W)) ** 2)
        reg = 1e-3 * torch.mean(sigma ** 2) + 1e-3 * torch.mean(mu ** 2)
        if KNOWN:
            C = torch.zeros(())
        elif mode == "aonly":   # clearing of the actual (frozen) trades: constant in the price parameters
            C = torch.sum((torch.sum(phi_dot, dim=2) / batch) ** 2)
        else:
            V, b = adjoint_plus(phi, mu, sigma, W)
            agg = torch.sum(psi(V / DT), dim=2)                                    # aggregate implied trade (M, K)
            C = torch.sum((agg / batch) ** 2)
            if clear_norm == "relative":
                Sc = torch.sum((torch.sum(torch.abs(psi(V / DT)), dim=2) / batch) ** 2)
                C = C / Sc.detach().clamp_min(1e-30)
            # mu_0 enters no first-order condition of the discrete problem (phi_0 is given): pin it by the clearing
            # condition at t_0, V_0 = Y^+_0 - dt b_0, with Y^+_0 and sigma_0 held fixed
            s0g = sigma[:, 0].detach()
            b0 = GAMMA * s0g[:, None] * (s0g[:, None] * phi[:, 0, :] + XI * W[:, 0:1]) - mu[:, 0:1]
            a0 = torch.sum(psi((V[:, 0, :].detach() - DT * b0) / DT), dim=1)
            anchor = torch.sum((a0 / batch) ** 2)
            C = C + (anchor / Sc.detach().clamp_min(1e-30) if clear_norm == "relative" else anchor)
        if wP is None:
            wP = float(wfac * C.detach() / P.detach())
        loss = wP * P + C_D * C + reg
        assert torch.isfinite(loss), "non-finite discriminator loss"
        loss.backward(); opt.step(); sch.step()
        if log_every and (it + 1) % log_every == 0:
            print(f"  dis {it + 1}/{steps} P={P.item():.3e} C={C.item():.3e} wP={wP:.3e} {(time.time() - t0) / (it + 1):.3f}s/step", flush=True)
    for p in gen.parameters():
        p.requires_grad_(True)
    return wP


# -------------------------------------------------------------------------------------------------------- evaluation
def eval_paths(n=None, seed=0):
    torch.manual_seed(seed)
    return torch.normal(0, np.sqrt(DT), (n or DEM.N_SAMPLE, T))


def reference(dW, lam=None):
    """Reference solution on the paths dW: Riccati ground truth (q = 2), leading order (2 agents, q = 3/2) or
    frictionless (10 agents, q = 3/2).  The leading order uses the cost parameter `lam` (default: lambda_eff)."""
    dfac = DEM.DynamicFactory(dW)
    if Q == 2:
        return "Ground Truth", dfac.ground_truth(*DEM.get_FH_exact())
    lam0 = DEM.LAM
    DEM.LAM = LAM_EFF if lam is None else lam
    try:
        out = dfac.leading_order(power=Q)
    finally:
        DEM.LAM = lam0
    return ("Leading Order" if N == 2 else "Frictionless"), out


@torch.no_grad()
def training_metrics(gen, dis, dW, ref):
    phi_dot, phi, X, W = controls(gen, dW, grad=False)
    mu, sigma, stock_T, s0 = prices(dis, X, phi, W, dW, grad=False)
    _, (_, _, mu_r, sigma_r, stock_r) = ref
    return dict(R_trade=float(torch.mean((phi_dot.sum(2) / N) ** 2)), P=float(torch.mean((stock_T - terminal_target(W)) ** 2)),
                S0=float(s0), mu0=float(mu[:, 0].mean()), sigma0=float(sigma[0, 0]),
                rmse_mu=float(torch.sqrt(torch.mean((mu - mu_r) ** 2))), rmse_sigma=float(torch.sqrt(torch.mean((sigma - sigma_r) ** 2))),
                utility=float(DEM.LossFactory(dW).utility_loss(phi_dot, phi, mu, sigma, power=Q)))


@torch.no_grad()
def table_row(gen, dis, br_paths=20000):
    """Columns of the diagnostics table on the evaluation paths (seed 0, 3000 paths): total utility J_sum = sum_n J_n (J is the
    same quantity in the normalization of DeepEquilibriumModels.utility_loss_stats, J = J_sum / (N K T), kept for comparison
    with the previous version), clearing error R_trade, gross trading, relative clearing rho_trade, terminal-price error,
    S_0, holdings gap E|sum_n phi_n,T - s|, mu_0, sigma_0.  On seed 1 (br_paths paths), with the regressed adjoint
    Y^+_n along the states of the learned controls a (Section 3.3):
      rho_Ham  (key rel_ham_clearing) = clearing of the Hamiltonian-implied trades I_n(Y^+_n), relative to the gross trading;
               this is the clearing of the best responses only if a is a best response (Theorem 3.6(ii));
      rho_cons (key rel_cons) = (E sum_k sum_n |a_n - I_n(Y^+_n)|^2 / E sum_k sum_n |a_n|^2)^(1/2), the deviation of the
               learned controls from the Hamiltonian maximizers; it includes the regression error of Y^+."""
    dW = eval_paths()
    lf = DEM.LossFactory(dW)
    a, phi, X, W = controls(gen, dW, grad=False)
    mu, sig, sT, s0 = prices(dis, X, phi, W, dW, grad=False)
    R = float(((a.sum(2) / N) ** 2).mean()); G = float(((a.abs().sum(2) / N) ** 2).mean())
    row = dict(bench=BENCH, J_sum=-float(utility_terms(a, phi, mu, sig, W).sum(1).mean()),
               J=-float(lf.utility_loss_stats(a, phi, mu, sig, power=Q)[0]), clearing=R, gross=G,
               rel_clearing=float(np.sqrt(R / G)), stock=float(torch.mean((sT - terminal_target(W)) ** 2)), S0=float(s0),
               holdings_gap=float(torch.mean(torch.abs(phi[:, -1, :].sum(1) - DEM.S))), mu0=float(mu[:, 0].mean()),
               sigma0=float(sig[:, 0].mean()))
    dWr = eval_paths(br_paths, seed=1)
    a2, phi, X, W = controls(gen, dWr, grad=False)
    mu, sig, _, _ = prices(dis, X, phi, W, dWr, grad=False)
    row.update(hamiltonian_consistency(a2, phi, mu, sig, W))
    return row


@torch.no_grad()
def hamiltonian_consistency(a, phi, mu, sig, W):
    """rho_Ham and rho_cons of table_row for given trades a, holdings phi and prices (mu, sigma) on the paths W."""
    V, _ = adjoint_plus(phi, mu, sig, W)
    I = psi(V[:, :T - 1] / LAM_EFF)
    A = a[:, :T - 1]
    RB = float(((I.sum(2) / N) ** 2).mean()); G = float(((A.abs().sum(2) / N) ** 2).mean())
    return dict(ham_clearing=RB, rel_ham_clearing=float(np.sqrt(RB / G)),
                rel_cons=float(torch.sqrt(((A - I) ** 2).sum((1, 2)).mean() / (A ** 2).sum((1, 2)).mean())))


@torch.no_grad()
def agent_values(gen, base_gen, dis, dW):
    """Per-agent expected utility J_n of `gen` under the price paths generated by `base_gen`."""
    _, phi_b, X_b, W = controls(base_gen, dW, grad=False)
    mu, sigma, _, _ = prices(dis, X_b, phi_b, W, dW, grad=False)
    phi_dot, phi, _, _ = controls(gen, dW, grad=False)
    return (-utility_terms(phi_dot, phi, mu, sigma, W)).mean(0)


def best_response_check(gen, dis, steps=2000, seed=7400, batch=1000, lr=1e-3, dW=None, log_every=1000):
    """Retrain a copy of the generator against the frozen final prices and report the per-agent utility gains."""
    dev = copy.deepcopy(gen)
    gen_phase(dev, dis, steps, batch, lr, seed, fixed_price_gen=gen, log_every=log_every)
    dW = eval_paths() if dW is None else dW
    J0 = agent_values(gen, gen, dis, dW); J1 = agent_values(dev, gen, dis, dW)
    gain = (J1 - J0).numpy()
    return dict(br_gain_max=float(gain.max()), br_gain_rel_max=float(np.max(gain / np.abs(J0.numpy()))),
                br_gain=[float(g) for g in gain])


@torch.no_grad()
def trajectories(gen, dis, dW):
    """Trading rates, holdings, mu and sigma on the paths dW."""
    a, phi, X, W = controls(gen, dW, grad=False)
    mu, sig, _, _ = prices(dis, X, phi, W, dW, grad=False)
    return a, phi, mu, sig
