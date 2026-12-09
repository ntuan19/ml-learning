"""Week 2 build evaluator: checks weeks/w02/build/out/results.json against the targets.

    python weeks/w02/build/evaluate.py                # reads weeks/w02/build/out/
    python weeks/w02/build/evaluate.py --out DIR      # reads DIR/

It recomputes the references itself: scipy's Gamma fit, the exact binomial coverage, the
z-test sample size, scikit-learn's unpenalized logistic regression on the same Titanic
features, and the Hessian standard errors. Simulation results (false-positive rates,
power, coverage) are checked against ranges about 3 standard errors wide around their
true values, so an honest run with any seed passes and the classic mistakes fail.
Prints one line per check, then `build target: PASS` or `FAIL`. Exit code 0 on PASS.
Handout: weeks/w02/build/BUILD.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.special import expit, ndtri

HERE = Path(__file__).resolve().parent
SEED = 2026
GAMMA_TRUE = (2.5, 1.7)
N_BINOM = 40
P_GRID = np.linspace(0.01, 0.99, 99)
POCOCK = {2: 2.178, 5: 2.413, 10: 2.555}   # Pocock (1977) constants, alpha = 0.05 two-sided


def load_titanic():
    """Identical to starter.py: intercept, class_2, class_3, male, age, log_fare, sibsp, parch."""
    from sklearn.datasets import fetch_openml

    df = fetch_openml("titanic", version=1, as_frame=True, parser="liac-arff").frame
    age = df["age"].fillna(df["age"].median()).to_numpy(float)
    fare = df["fare"].fillna(df["fare"].median()).to_numpy(float)
    cols = [
        (df["pclass"] == 2).to_numpy(float),
        (df["pclass"] == 3).to_numpy(float),
        (df["sex"] == "male").to_numpy(float),
        age,
        np.log1p(fare),
        df["sibsp"].to_numpy(float),
        df["parch"].to_numpy(float),
    ]
    for j in (3, 4, 5, 6):
        cols[j] = (cols[j] - cols[j].mean()) / cols[j].std()
    X = np.column_stack([np.ones(len(df))] + cols)
    y = (df["survived"].astype(str) == "1").to_numpy(float)
    return X, y


def exact_coverage(method: str) -> np.ndarray:
    k = np.arange(N_BINOM + 1)
    n = N_BINOM
    z = ndtri(0.975)
    ph = k / n
    if method == "wald":
        h = z * np.sqrt(ph * (1 - ph) / n)
        lo, hi = np.clip(ph - h, 0, 1), np.clip(ph + h, 0, 1)
    elif method == "wilson":
        den = 1 + z**2 / n
        c = (ph + z**2 / (2 * n)) / den
        h = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / den
        lo, hi = c - h, c + h
    else:
        lo = np.where(k == 0, 0.0, stats.beta.ppf(0.025, k + 0.5, n - k + 0.5))
        hi = np.where(k == n, 1.0, stats.beta.ppf(0.975, k + 0.5, n - k + 0.5))
    pmf = stats.binom.pmf(k[None, :], n, P_GRID[:, None])
    inside = (lo[None, :] <= P_GRID[:, None]) & (P_GRID[:, None] <= hi[None, :])
    return (pmf * inside).sum(axis=1)


def observed_info_se(x: np.ndarray, k: float, theta: float) -> np.ndarray:
    """Standard errors from a central-difference Hessian of scipy's Gamma log-likelihood."""
    ll = lambda p: stats.gamma.logpdf(x, p[0], scale=p[1]).sum()
    p0, h = np.array([k, theta]), 1e-4
    H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            ei, ej = np.eye(2)[i] * h, np.eye(2)[j] * h
            H[i, j] = (ll(p0 + ei + ej) - ll(p0 + ei - ej) - ll(p0 - ei + ej) + ll(p0 - ei - ej)) / (4 * h * h)
    return np.sqrt(np.diag(np.linalg.inv(-H)))


def evaluate(out: Path) -> bool:
    path = out / "results.json"
    if not path.exists():
        print(f"FAIL: {path} not found. Run `python weeks/w02/build/starter.py` first.")
        return False
    r = json.loads(path.read_text())
    rows: list[tuple[str, str, bool]] = []

    def check(name, value, passed):
        rows.append((name, value, bool(passed)))

    def get(*keys):
        d = r
        for k in keys:
            d = d[k]
        return d

    def safe(name, fn):
        try:
            fn()
        except (KeyError, TypeError, ValueError, IndexError) as e:
            check(name, f"missing or malformed ({type(e).__name__}: {e})", False)

    # ---------------- Part A
    x = np.random.default_rng(SEED).gamma(GAMMA_TRUE[0], GAMMA_TRUE[1], size=500)
    a_ref, _, sc_ref = stats.gamma.fit(x, floc=0)

    def part_a_gamma():
        g = get("A", "gamma")
        rel = max(abs(g["k"] - a_ref) / a_ref, abs(g["theta"] - sc_ref) / sc_ref)
        check("A1 Gamma MLE (k, theta) vs scipy.stats.gamma.fit, max rel. error <= 1e-8", f"{rel:.1e}", rel <= 1e-8)
        check("A2 Newton steps for k <= 8", str(g["n_iter"]), int(g["n_iter"]) <= 8)
        se_ref = observed_info_se(x, a_ref, sc_ref)
        rel = float(np.max(np.abs(np.array([g["se_k"], g["se_theta"]]) - se_ref) / se_ref))
        check("A3 Wald SEs vs observed information (finite differences), rel. <= 1e-4", f"{rel:.1e}", rel <= 1e-4)
        check("A4 Wald coverage of k in [0.935, 0.965] (2,000 samples of n = 100)",
              f"{g['coverage_k']:.3f}", 0.935 <= g["coverage_k"] <= 0.965)
        check("A4 Wald coverage of theta in [0.915, 0.950]",
              f"{g['coverage_theta']:.3f}", 0.915 <= g["coverage_theta"] <= 0.950)

    def part_a_binom():
        bc = get("A", "binomial_coverage")
        for m in ("wald", "wilson", "jeffreys"):
            err = float(np.max(np.abs(np.array(bc[m]["curve"]) - exact_coverage(m))))
            check(f"A5 exact coverage curve, {m}: max error <= 1e-9", f"{err:.1e}", err <= 1e-9)
        bb = get("A", "beta_bernoulli_3_of_3")
        ok = np.allclose([bb["mle"], bb["map"], bb["posterior_mean"]], [1.0, 0.8, 5 / 7], atol=1e-12)
        check("A6 Beta(2, 2) prior, 3 of 3: MLE 1, MAP 0.8, posterior mean 5/7",
              f"{bb['mle']:.3f}, {bb['map']:.3f}, {bb['posterior_mean']:.3f}", ok)

    safe("A1-A4 Gamma", part_a_gamma)
    safe("A5-A6 binomial", part_a_binom)

    # ---------------- Part B
    def part_b():
        b = get("B")
        check("B1 users per arm for 10% -> 12% (alpha 0.05, power 0.8) = 3841", str(b["n_per_arm"]), b["n_per_arm"] == 3841)
        check("B2 A/A false-positive rate at that n in [0.045, 0.055]", f"{b['fpr_fixed']:.4f}",
              0.045 <= b["fpr_fixed"] <= 0.055)
        check("B3 power at that n in [0.785, 0.815]", f"{b['power_fixed']:.4f}", 0.785 <= b["power_fixed"] <= 0.815)
        pk = {int(k): v for k, v in b["peeking"].items()}
        check("B4 peeking at 1.96 over 10 looks: FPR in [0.175, 0.205]", f"{pk[10]['naive']:.4f}",
              0.175 <= pk[10]["naive"] <= 0.205)
        naive = [pk[k]["naive"] for k in sorted(pk)]
        check("B4 peeking FPR grows with the number of looks", " < ".join(f"{v:.3f}" for v in naive),
              all(u < v for u, v in zip(naive, naive[1:])) and len(naive) >= 4)
        for k, c in POCOCK.items():
            check(f"B5 Pocock boundary, {k} looks, within 0.02 of {c}", f"{pk[k]['boundary']:.3f}",
                  abs(pk[k]["boundary"] - c) <= 0.02)
        worst = max(abs(v["pocock"] - 0.05) for v in pk.values())
        check("B5 A/A FPR with the Pocock boundary in [0.043, 0.057] at every number of looks",
              ", ".join(f"{k}: {pk[k]['pocock']:.3f}" for k in sorted(pk)), worst <= 0.007)
        mm = b["many_metrics"]
        check("B6 20 A/A metrics, any p < 0.05: rate in [0.62, 0.66] (theory 1 - 0.95^20 = 0.642)",
              f"{mm['raw']:.3f}", 0.62 <= mm["raw"] <= 0.66)
        check("B6 ... with Bonferroni and with BH: both in [0.04, 0.06]",
              f"{mm['bonferroni']:.3f}, {mm['bh']:.3f}", 0.04 <= mm["bonferroni"] <= 0.06 and 0.04 <= mm["bh"] <= 0.06)

    safe("B Part B", part_b)

    # ---------------- Part C
    def part_c():
        from sklearn.linear_model import LogisticRegression

        c = get("C")
        X, y = load_titanic()
        ref = LogisticRegression(C=np.inf, fit_intercept=False, solver="newton-cholesky", tol=1e-12,
                                 max_iter=1000).fit(X, y).coef_[0]
        w, se = np.array(c["w"]), np.array(c["se"])
        err = float(np.max(np.abs(w - ref)))
        check("C1 Titanic coefficients vs sklearn (unpenalized), max |diff| <= 1e-6", f"{err:.1e}", err <= 1e-6)
        p = expit(X @ ref)
        se_ref = np.sqrt(np.diag(np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X)))
        rel = float(np.max(np.abs(se - se_ref) / se_ref))
        check("C2 standard errors = sqrt(diag(H^-1)) of the summed NLL, rel. <= 1e-6", f"{rel:.1e}", rel <= 1e-6)
        ratio = np.array(c["bootstrap_se"]) / se
        check("C3 bootstrap SE / Wald SE in [0.8, 1.25] for every coefficient",
              f"{ratio.min():.2f} to {ratio.max():.2f}", bool(np.all((ratio >= 0.8) & (ratio <= 1.25))))
        cov = np.array(c["coverage"])
        check("C4 synthetic Wald coverage in [0.93, 0.97] for every coefficient (>= 1,000 datasets)",
              ", ".join(f"{v:.3f}" for v in cov), bool(np.all((cov >= 0.93) & (cov <= 0.97))) and c["coverage_n_rep"] >= 1000)
        idx = np.random.default_rng(SEED).permutation(len(y))
        tr, te = idx[: int(0.7 * len(y))], idx[int(0.7 * len(y)):]
        w_tr = LogisticRegression(C=np.inf, fit_intercept=False, solver="newton-cholesky", tol=1e-12,
                                  max_iter=1000).fit(X[tr], y[tr]).coef_[0]
        pt = expit(X[te] @ w_tr)
        b = np.minimum((pt * 10).astype(int), 9)
        cnt = np.bincount(b, minlength=10)
        acc = np.bincount(b, weights=y[te], minlength=10) / np.maximum(cnt, 1)
        conf = np.bincount(b, weights=pt, minlength=10) / np.maximum(cnt, 1)
        ece_ref = float(np.sum(cnt / len(pt) * np.abs(acc - conf)))
        brier_ref = float(np.mean((pt - y[te]) ** 2))
        t = c["test"]
        check("C5 test-set ECE (10 equal-width bins) matches the reference within 1e-6",
              f"{t['ece']:.4f} (reference {ece_ref:.4f})", abs(t["ece"] - ece_ref) <= 1e-6)
        check("C5 test-set Brier score matches the reference within 1e-6",
              f"{t['brier']:.4f} (reference {brier_ref:.4f})", abs(t["brier"] - brier_ref) <= 1e-6)

    safe("C Part C", part_c)
    check("C6 figures.png exists", str((out / "figures.png").exists()), (out / "figures.png").exists())

    width = max(len(n) for n, _, _ in rows)
    for name, value, passed in rows:
        print(f"{'PASS' if passed else 'FAIL'}  {name:<{width}}  {value}")
    ok = all(p for _, _, p in rows)
    print(f"\nbuild target: {'PASS' if ok else 'FAIL'} ({sum(p for _, _, p in rows)}/{len(rows)} checks)")
    return ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "out", help="folder written by starter.py")
    args = ap.parse_args(argv)
    return 0 if evaluate(args.out) else 1


if __name__ == "__main__":
    sys.exit(main())
