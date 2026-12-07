import numpy as np

import scipy.sparse as sp
from scipy.optimize import minimize
from sksparse.cholmod import cho_factor


def star_inv(sc, k):
    return sp.diags(1.0 / sc[k].star.diagonal())


def build_precision(sc, kappa, k, alpha, dim, a=1, b=1):
    assert k <= dim

    if k == 0:
        S = kappa ** 2 * sc[0].star + a * sc[0].d.T * sc[1].star * sc[0].d
    elif k == dim:
        S = kappa ** 2 * sc[k].star + b * sc[k].star * sc[k - 1].d * star_inv(sc, k - 1) * sc[k - 1].d.T * sc[k].star
    else:
        S = kappa ** 2 * sc[k].star + a * sc[k].d.T * sc[k + 1].star * sc[k].d + b * sc[k].star * sc[
            k - 1].d * star_inv(sc,
                                k - 1) * \
            sc[k - 1].d.T * sc[k].star

    Q = S.copy()

    si_k = star_inv(sc, k)

    for i in range(alpha - 1):
        Q = Q * si_k * S

    return Q, S


def sample_from_precision(sc, S, k, alpha, n_samples=1, rng=None):
    rng = np.random.default_rng() if rng is None else rng
    C = sp.csr_matrix(sc[k].star)
    n = C.shape[0]
    f = cho_factor(sp.csc_matrix(S))
    Z = rng.standard_normal((n, n_samples))  # all samples at once

    if alpha % 2 == 0:
        X = f.solve(np.sqrt(C.diagonal())[:, None] * Z)
        n_iter = alpha // 2 - 1
    else:
        W = f.solve(Z, system="Lt")  # L^T W = Z, no permutation
        X = np.empty_like(W)
        X[f.get_perm()] = W  # X = P^T W
        n_iter = (alpha - 1) // 2

    for _ in range(n_iter):
        X = f.solve(C @ X)
    X = X.T
    return X[0] if n_samples == 1 else X


def posterior_variance(f, n, idx=None, chunk=500):
    """Diagonal of Qp^{-1} at nodes `idx` (all nodes if None), via a factorised Qp."""
    idx = np.arange(n) if idx is None else np.asarray(idx)
    var = np.empty(len(idx))
    for s in range(0, len(idx), chunk):
        cols = idx[s:s + chunk]
        m = len(cols)
        E = np.zeros((n, m))
        E[cols, np.arange(m)] = 1.0
        X = f.solve(E)
        var[s:s + m] = X[cols, np.arange(m)]
    return var


def condition(Q, A, y, tau2, return_var=False, var_idx=None, chunk=500):
    A = sp.csr_matrix(A)
    Qp = (Q + (A.T @ A) / tau2).tocsc()
    f = cho_factor(Qp)
    mean = f.solve(A.T @ y / tau2)
    if not return_var:
        return mean
    return mean, posterior_variance(f, Qp.shape[0], idx=var_idx, chunk=chunk)


def fit_kappa(sc, k, A, y, tau2, kappa0, sigma0):
    """Max marginal likelihood estimate of kappa (alpha = 2), with sigma fitted alongside."""
    star = sp.csc_matrix(sc[k].star)
    K = sp.csr_matrix(star.shape)
    if k < sc.complex_dimension():
        K = K + sc[k].d.T @ sc[k + 1].star @ sc[k].d
    if k > 0:
        K = K + star @ sc[k - 1].d @ sc[k - 1].star_inv @ sc[k - 1].d.T @ star

    A = sp.csr_matrix(A)
    AtA, b = A.T @ A / tau2, A.T @ y / tau2
    star_inv = sp.diags(1 / star.diagonal())
    n = star.shape[0]

    S0 = (star + K).tocsc()
    fS = cho_factor(S0)
    fP = cho_factor((S0 @ star_inv @ S0 + AtA).tocsc())

    def logdet_solve(f, M, rhs=None):
        f.factorize(M)
        ld = f.logdet()
        return ld if rhs is None else (ld, f.solve(rhs))

    def nll(theta):
        kappa, sigma = np.exp(theta)
        s2 = (kappa * sigma) ** 2
        S = (kappa ** 2 * star + K).tocsc()
        logdet_Q = 2 * logdet_solve(fS, S) - np.log(star.diagonal()).sum() - n * np.log(s2)
        logdet_P, mu = logdet_solve(fP, (S @ star_inv @ S / s2 + AtA).tocsc(), b)
        return -0.5 * (logdet_Q - logdet_P + b @ mu)

    res = minimize(nll, np.log([kappa0, sigma0]), method="Nelder-Mead")
    return np.exp(res.x[0])


def prior_sqrt(sc, k, kappa, alpha):
    """Sparse L with L L^T = scale * Q_alpha, for any integer alpha."""
    star = sp.csr_matrix(sc[k].star)
    s = star.diagonal()
    star_inv = sp.diags(1 / s)

    blocks = [kappa * sp.diags(np.sqrt(s))]  # kappa^2 star
    if k > 0:
        blocks.append(star @ sc[k - 1].d @ sp.diags(1 / np.sqrt(sc[k - 1].star.diagonal())))
    if k < sc.complex_dimension():
        blocks.append(sc[k].d.T @ sp.diags(np.sqrt(sc[k + 1].star.diagonal())))
    LS = sp.hstack(blocks).tocsr()  # LS LS^T = S
    S = (LS @ LS.T).tocsr()

    if alpha % 2:  # alpha = 2m + 1
        L = LS
        for _ in range(alpha // 2):
            L = S @ (star_inv @ L)
    else:  # alpha = 2m
        L = sp.diags(1 / np.sqrt(s))
        for _ in range(alpha // 2 - 1):
            L = star_inv @ (S @ L)
        L = S @ L
    return L.tocsr()


def estimate_sigma2(sc, k, S, alpha, A, y, noise_sd, n_samples=200, seed=0):
    """
    Prior amplitude sigma2 (Q -> Q / sigma2) such that the prior variance of A x at the
    observation points matches var(y) minus the noise variance (a moment estimate).
    """
    Xp = np.atleast_2d(sample_from_precision(sc, S, k, alpha, n_samples, np.random.default_rng(seed)))
    prior_var_obs = np.mean(np.var(np.asarray(sp.csr_matrix(A) @ Xp.T), axis=1))  # mean var of A x
    signal_var = max(np.var(np.asarray(y, float)) - noise_sd ** 2, 1e-12 * np.var(y))
    return signal_var / prior_var_obs


def sample_from_posterior(sc, k, kappa, alpha, Q, A, y, noise_sd, sigma2=1.0, n_samples=1, seed=None):
    """
    Posterior mean and samples of a k-cochain under the Whittle-Matern prior
    x ~ N(0, Q^{-1}), Q = build_precision(sc, kappa, k, alpha), observed as
    y = A x + eps, eps ~ N(0, noise_sd^2 I).

    sc        : pydec simplicial complex (with Hodge stars constructed)
    k, kappa, alpha, a, b : model, as in build_precision
    A         : (n_obs, n_k) observation matrix (e.g. Whitney evaluation)
    y         : (n_obs,) observations
    noise_sd  : observation noise standard deviation (same units as y)
    n_samples : number of posterior samples
    seed      : random seed (None for a fresh one)

    Returns (mean, samples): mean (n_k,), samples (n_samples, n_k), or (n_k,) if n_samples == 1.
    Each sample is mean + Qp^{-1} (L_Q z1 + A^T z2 / noise_sd) with Qp = Q + A^T A / noise_sd^2.
    """
    A = sp.csr_matrix(A)
    y = np.asarray(y, float).ravel()
    if A.shape[0] != len(y):
        raise ValueError(f"A has {A.shape[0]} rows but y has {len(y)} entries")
    tau2 = noise_sd ** 2
    Q = Q / sigma2
    LQ = prior_sqrt(sc, k, kappa, alpha) / np.sqrt(sigma2)
    f = cho_factor((Q + (A.T @ A) / tau2).tocsc())
    mean = f.solve(A.T @ y / tau2)

    rng = np.random.default_rng(seed)
    z1 = rng.standard_normal((LQ.shape[1], n_samples))
    z2 = rng.standard_normal((A.shape[0], n_samples))
    X = (mean[:, None] + f.solve(LQ @ z1 + A.T @ z2 / noise_sd)).T
    return mean, (X[0] if n_samples == 1 else X)


def posterior_variance_mc(f, LQ, A, tau2, n_samples=300, seed=0):
    """Monte Carlo diag(Qp^{-1}) from the existing factorisation f of Qp."""
    rng = np.random.default_rng(seed)
    z1 = rng.standard_normal((LQ.shape[1], n_samples))
    z2 = rng.standard_normal((A.shape[0], n_samples))
    X = f.solve(LQ @ z1 + A.T @ z2 / np.sqrt(tau2))  # (n, n_samples) posterior samples
    return (X ** 2).mean(1)
