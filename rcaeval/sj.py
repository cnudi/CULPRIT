"""Schkoda & Janzing (AISTATS 2026), "Root Cause Analysis of Outliers in Unknown Cyclic Graphs", our implementation
(no code was released): the precision matrix Theta of normal data maps an outlier x to xi = Theta x; the e-value of
node i is e_i = xi_i^2 / Theta_ii (mean 1 when xi_i is distributed as in normal data); e-BH (Wang & Ramdas, 2022)
selects nodes at false-discovery level alpha, and nodes whose own squared z-score is below tau (0.25, their default)
are dropped, since a root cause must itself be anomalous (their Theorem 3.2).

Time series: the outlier sample at step t is z_t = (x_t, x_{t-1}, ..., x_{t-lags}); with Theta the precision of z in
normal data, the x_t block of Theta z_t is S&J's statistic applied to x_t given its past (for a linear structural
model with lagged effects it equals (I - A_0)' Sigma_N^{-1} times the innovation). A window's e-value is the mean of
its steps' e-values: under the null the steps' innovations are independent with the normal law, so the product is
a test martingale (an e-value) that accumulates evidence over the window, which a mean of e-values would not; its
z-score is the mean of the steps' squared z-scores.
Theta is the inverse sample covariance (S&J's second estimator), with a 1e-6 ridge.
"""
import numpy as np


def stack(X, lags):
    T = len(X)
    return np.hstack([X[lags - k:T - k] for k in range(lags + 1)])


class SJ:
    def __init__(self, X_tr, lags=2, ridge=1e-6):
        self.lags, self.d = lags, X_tr.shape[1]
        Z = stack(np.asarray(X_tr, float), lags)
        self.mu = Z.mean(0)
        S = np.cov(Z, rowvar=False)
        S += ridge * np.trace(S) / len(S) * np.eye(len(S))
        self.Theta = np.linalg.inv(S)
        self.diag = np.diag(self.Theta)[:self.d]
        self.xm, self.xs = X_tr.mean(0), X_tr.std(0) + 1e-12

    def evalues(self, hist, win):
        """hist: at least `lags` steps before the window; win: L x d. Returns (log e, z2), each of length d."""
        X = np.vstack([np.asarray(hist, float)[-self.lags:], np.asarray(win, float)])
        Z = stack(X, self.lags)                                     # one row per window step
        xi = (Z - self.mu) @ self.Theta.T
        with np.errstate(divide="ignore"):
            loge = np.log(xi[:, :self.d] ** 2 / self.diag).sum(0)
        z2 = (((np.asarray(win, float) - self.xm) / self.xs) ** 2).mean(0)
        return loge, z2

    def select(self, hist, win, alpha=0.1, tau=0.25):
        loge, z2 = self.evalues(hist, win)
        m = len(loge)
        order = np.argsort(-loge)
        ks = [k for k in range(1, m + 1) if np.log(k) + loge[order[k - 1]] >= np.log(m / alpha)]   # e-BH
        chosen = order[:max(ks)] if ks else np.array([], int)
        return sorted(int(i) for i in chosen if z2[i] >= tau)
