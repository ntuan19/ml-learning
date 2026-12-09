"""Week 2 build: MLE and MAP, an A/B-test simulator, and logistic regression with honest
error bars.

    python weeks/w02/build/starter.py            # writes weeks/w02/build/out/
    python weeks/w02/build/evaluate.py           # PASS/FAIL against the targets

Fill in every TODO (each raises NotImplementedError until you do). Data loading, the
seeds, main() and saving are done for you; don't change the seeds, the Titanic features or
the output file names, because evaluate.py relies on them. Handout: weeks/w02/build/BUILD.md.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.linalg import cho_factor, cho_solve
from scipy.special import digamma, expit, ndtri, polygamma

HERE = Path(__file__).resolve().parent
SEED = 2026            # every simulation below derives its generator from this seed
GAMMA_TRUE = (2.5, 1.7)  # shape k and scale theta of the Part A data
N_BINOM = 40           # sample size for the exact binomial coverage study
P_GRID = np.linspace(0.01, 0.99, 99)


# =============================================================================
# Part A: maximum likelihood and MAP
# =============================================================================
def gamma_data(n: int = 500, seed: int = SEED) -> np.ndarray:
    """The Part A sample: n draws from Gamma(shape=2.5, scale=1.7)."""
    return np.random.default_rng(seed).gamma(GAMMA_TRUE[0], GAMMA_TRUE[1], size=n)


def gamma_mle(x: np.ndarray, tol: float = 1e-12, max_iter: int = 50) -> tuple[float, float, int]:
    """Gamma(shape k, scale theta) MLE by Newton's method on the profile score.

    Setting the theta-derivative of the log-likelihood to zero gives theta = mean(x) / k.
    Substituting it leaves one equation in k (notes §3.4):
        f(k) = log k - digamma(k) - s = 0,   s = log(mean(x)) - mean(log x) > 0.
    Start from Minka's approximation k0 = (3 - s + sqrt((s - 3)^2 + 24 s)) / (12 s) and
    iterate k <- k - f(k) / f'(k) with f'(k) = 1/k - trigamma(k) (polygamma(1, k)).
    Returns (k, theta, n_iter).
    """
    raise NotImplementedError("TODO: gamma_mle")


def gamma_wald_se(n: int, k: float, theta: float) -> tuple[float, float]:
    """Standard errors of (k, theta) from the Fisher information of n observations.

    Per observation, I(k, theta) = [[trigamma(k), 1/theta], [1/theta, k/theta^2]].
    The covariance of the MLE is (n I)^{-1}; return the square roots of its diagonal.
    """
    raise NotImplementedError("TODO: gamma_wald_se")


def gamma_coverage(n_rep: int = 2000, n: int = 100, seed: int = SEED + 1) -> tuple[float, float]:
    """Fraction of n_rep simulated samples (size n) whose 95% Wald intervals cover k and theta."""
    raise NotImplementedError("TODO: gamma_coverage")


def binomial_interval(k: np.ndarray, n: int, method: str) -> tuple[np.ndarray, np.ndarray]:
    """95% interval for a binomial proportion from k successes in n trials (k may be an array).

    "wald":     phat +- 1.96 sqrt(phat (1 - phat) / n), clipped to [0, 1].
    "wilson":   invert the score test: center (phat + z^2/2n) / (1 + z^2/n),
                half-width z sqrt(phat(1 - phat)/n + z^2/4n^2) / (1 + z^2/n).
    "jeffreys": quantiles 0.025 and 0.975 of the Beta(k + 1/2, n - k + 1/2) posterior, with
                lo = 0 when k = 0 and hi = 1 when k = n (Brown, Cai and DasGupta 2001).
    Use z = Phi^{-1}(0.975) exactly (scipy.special.ndtri), not 1.96, for wilson and wald.
    """
    raise NotImplementedError("TODO: binomial_interval")


def exact_coverage(method: str, n: int = N_BINOM, p_grid: np.ndarray = P_GRID) -> np.ndarray:
    """Exact coverage at each p: sum over k = 0..n of Binom(k; n, p) * [lo_k <= p <= hi_k].

    No simulation: the interval depends on the data only through k, so you can enumerate.
    Returns an array shaped like p_grid.
    """
    raise NotImplementedError("TODO: exact_coverage")


def beta_bernoulli(k: int, n: int, a: float, b: float) -> dict:
    """Posterior Beta(a + k, b + n - k): its mode (MAP), mean, and the MLE k / n."""
    raise NotImplementedError("TODO: beta_bernoulli")


# =============================================================================
# Part B: an A/B-test simulator
# =============================================================================
def sample_size_per_arm(p0: float, p1: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Your Exercise 4 (copy it in)."""
    raise NotImplementedError("TODO: sample_size_per_arm")


def two_proportion_z(conv_a, n_a, conv_b, n_b):
    """Pooled two-proportion z statistic (from debug drill D1). Arguments broadcast."""
    p_pool = (conv_a + conv_b) / (n_a + n_b)
    return (conv_b / n_b - conv_a / n_a) / np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))


def ab_pvalues(p_a: float, p_b: float, n_per_arm: int, n_exp: int, rng: np.random.Generator) -> np.ndarray:
    """Two-sided p-values of n_exp independent fixed-horizon A/B tests (vectorized, no loop)."""
    raise NotImplementedError("TODO: ab_pvalues")


def pocock_boundary(n_looks: int, alpha: float = 0.05, n_sim: int = 200_000, seed: int = 0) -> float:
    """The FIXED version of debug drill D1 (copy it in once you have found the bug)."""
    raise NotImplementedError("TODO: pocock_boundary")


def peeking_rejects(p_a: float, p_b: float, users_per_look: int, n_looks: int, boundary: float,
                    n_exp: int, rng: np.random.Generator) -> np.ndarray:
    """(n_exp,) bool: did |z| on the cumulative data cross `boundary` at any of the looks?"""
    raise NotImplementedError("TODO: peeking_rejects")


def benjamini_hochberg(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Your Exercise 3, applied to each row of a 2-D array of p-values. Returns bool rejections."""
    raise NotImplementedError("TODO: benjamini_hochberg")


def many_metrics_fwer(n_metrics: int, n_per_arm: int, n_exp: int, rng: np.random.Generator) -> dict:
    """A/A tests that each report n_metrics independent conversion metrics (all null).

    Returns the fraction of experiments with at least one "significant" metric: raw p < 0.05,
    Bonferroni (p < 0.05 / n_metrics) and BH at q = 0.05.
    """
    raise NotImplementedError("TODO: many_metrics_fwer")


# =============================================================================
# Part C: logistic regression with honest error bars
# =============================================================================
TITANIC_FEATURES = ["class_2", "class_3", "male", "age", "log_fare", "sibsp", "parch"]


def load_titanic():
    """Titanic (1,309 passengers) from OpenML as (X, y, names); X has an intercept column.

    Features: 2nd- and 3rd-class indicators (1st class is the baseline), male, age (the
    263 missing ages filled with the median), log(1 + fare) (one missing fare filled with
    the median), sibsp and parch. age, log_fare, sibsp and parch are z-scored, so each
    coefficient is the change in log-odds per standard deviation. The columns `boat` and
    `body` are never used: they are recorded after the outcome (target leakage).
    The first call downloads about 100 kB into ~/scikit_learn_data (or $SCIKIT_LEARN_DATA).
    """
    from sklearn.datasets import fetch_openml

    df = fetch_openml("titanic", version=1, as_frame=True, parser="liac-arff").frame
    age = df["age"].fillna(df["age"].median()).to_numpy(float)
    fare = df["fare"].fillna(df["fare"].median()).to_numpy(float)
    cols = {
        "class_2": (df["pclass"] == 2).to_numpy(float),
        "class_3": (df["pclass"] == 3).to_numpy(float),
        "male": (df["sex"] == "male").to_numpy(float),
        "age": age,
        "log_fare": np.log1p(fare),
        "sibsp": df["sibsp"].to_numpy(float),
        "parch": df["parch"].to_numpy(float),
    }
    for c in ("age", "log_fare", "sibsp", "parch"):
        cols[c] = (cols[c] - cols[c].mean()) / cols[c].std()
    X = np.column_stack([np.ones(len(df))] + [cols[c] for c in TITANIC_FEATURES])
    y = (df["survived"].astype(str) == "1").to_numpy(float)
    return X, y, ["intercept"] + TITANIC_FEATURES


def fit_logistic(X: np.ndarray, y: np.ndarray, lam: float = 0.0, tol: float = 1e-10,
                 max_iter: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Your Exercise 9: Newton's method from w = 0; returns (w, se), se = sqrt(diag(H^{-1}))."""
    raise NotImplementedError("TODO: fit_logistic")


def bootstrap_se(X: np.ndarray, y: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Standard deviation (ddof=1) of the coefficients over n_boot case resamples (rows of X, y)."""
    raise NotImplementedError("TODO: bootstrap_se")


def wald_coverage(n_rep: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Per-coefficient coverage of 95% Wald intervals on synthetic data with known w.

    Design [1, x1, x2, x3] with corr(x1, x2) = 0.8, true w = (-0.5, 0.8, -0.4, 0.6).
    """
    raise NotImplementedError("TODO: wald_coverage")


def reliability(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> dict:
    """Reliability-diagram statistics with n_bins equal-width bins on [0, 1].

    Bin b holds the predictions in [b/n_bins, (b+1)/n_bins) (the last bin includes 1.0).
    Returns per-bin count, mean prediction ("confidence") and mean outcome ("accuracy"),
    and ECE = sum_b (count_b / n) |accuracy_b - confidence_b| over nonempty bins.
    """
    raise NotImplementedError("TODO: reliability")


def calibration_split(X, y, seed: int = SEED):
    """70/30 split of the Titanic rows with a fixed permutation (evaluate.py uses the same)."""
    idx = np.random.default_rng(seed).permutation(len(y))
    cut = int(0.7 * len(y))
    return idx[:cut], idx[cut:]


def plot_figures(out: Path, cov: dict, rel: dict, peek_curve: dict) -> None:
    """Three panels: exact binomial coverage, the reliability diagram, FPR versus looks."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for m, c in zip(("wald", "wilson", "jeffreys"), ("#c0392b", "#1f5fa8", "#5b8c3a")):
        ax[0].plot(P_GRID, cov[m], color=c, lw=1.4, label=m)
    ax[0].axhline(0.95, color="0.4", ls="--", lw=1)
    ax[0].set(xlabel="true p", ylabel="exact coverage", ylim=(0.75, 1.0),
              title=f"95% binomial intervals, n = {N_BINOM}")
    ax[0].legend(frameon=False)
    ax[0].text(0.5, 0.765, f"Wald falls to {min(cov['wald']):.2f} near p = 0 and 1 (off the chart)",
               ha="center", fontsize=8, color="#c0392b")
    centers = (np.arange(10) + 0.5) / 10
    nz = np.array(rel["count"]) > 0
    ax[1].plot([0, 1], [0, 1], color="0.4", ls="--", lw=1)
    ax[1].bar(centers[nz], np.array(rel["accuracy"])[nz], width=0.09, color="#1f5fa8", alpha=0.8,
              label="observed survival rate")
    ax[1].plot(np.array(rel["confidence"])[nz], np.array(rel["accuracy"])[nz], "o", color="#0b2e59",
               label="(mean prediction, rate)")
    ax[1].set(xlabel="predicted P(survive)", ylabel="observed fraction survived",
              title=f"Titanic test reliability, ECE = {rel['ece']:.3f}")
    ax[1].legend(frameon=False, loc="upper left")
    ks = list(peek_curve)
    ax[2].plot(ks, [peek_curve[k]["naive"] for k in ks], "o-", color="#c0392b", label="|z| > 1.96 at every look")
    ax[2].plot(ks, [peek_curve[k]["pocock"] for k in ks], "o-", color="#1f5fa8", label="Pocock boundary")
    ax[2].axhline(0.05, color="0.4", ls="--", lw=1)
    ax[2].set(xlabel="number of looks", ylabel="A/A false-positive rate", title="Peeking", xticks=ks)
    ax[2].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figures.png", dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "out", help="output folder")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res: dict = {}

    # ---- Part A
    x = gamma_data()
    k, theta, it = gamma_mle(x)
    se_k, se_t = gamma_wald_se(len(x), k, theta)
    cov_k, cov_t = gamma_coverage()
    cov = {m: exact_coverage(m) for m in ("wald", "wilson", "jeffreys")}
    res["A"] = {
        "gamma": {"k": k, "theta": theta, "n_iter": it, "se_k": se_k, "se_theta": se_t,
                  "coverage_k": cov_k, "coverage_theta": cov_t},
        "binomial_coverage": {m: {"mean": float(c.mean()), "min": float(c.min()), "curve": c.tolist()}
                              for m, c in cov.items()},
        "beta_bernoulli_3_of_3": beta_bernoulli(3, 3, 2.0, 2.0),
    }

    # ---- Part B
    rng = np.random.default_rng(SEED + 2)
    n = sample_size_per_arm(0.10, 0.12)
    fpr = float(np.mean(ab_pvalues(0.10, 0.10, n, 20_000, rng) < 0.05))
    power = float(np.mean(ab_pvalues(0.10, 0.12, n, 20_000, rng) < 0.05))
    curve = {}
    for looks in (1, 2, 5, 10, 20):
        c = pocock_boundary(looks)
        per_look = int(np.ceil(n / looks))
        curve[looks] = {
            "boundary": c,
            "naive": float(peeking_rejects(0.10, 0.10, per_look, looks, ndtri(0.975), 20_000, rng).mean()),
            "pocock": float(peeking_rejects(0.10, 0.10, per_look, looks, c, 20_000, rng).mean()),
            "pocock_power": float(peeking_rejects(0.10, 0.12, per_look, looks, c, 20_000, rng).mean()),
        }
    res["B"] = {"n_per_arm": n, "fpr_fixed": fpr, "power_fixed": power, "peeking": curve,
                "many_metrics": many_metrics_fwer(20, 2000, 10_000, rng)}

    # ---- Part C
    X, y, names = load_titanic()
    w, se = fit_logistic(X, y)
    rng = np.random.default_rng(SEED + 3)
    bse = bootstrap_se(X, y, 1000, rng)
    wc = wald_coverage(1000, 400, rng)
    tr, te = calibration_split(X, y)
    w_tr, _ = fit_logistic(X[tr], y[tr])
    p_te = expit(X[te] @ w_tr)
    rel = reliability(p_te, y[te])
    eps = 1e-12
    res["C"] = {
        "names": names, "w": w.tolist(), "se": se.tolist(), "bootstrap_se": bse.tolist(),
        "coverage": wc.tolist(), "coverage_n_rep": 1000,
        "test": {"ece": rel["ece"], "brier": float(np.mean((p_te - y[te]) ** 2)),
                 "log_loss": float(-np.mean(y[te] * np.log(p_te + eps) + (1 - y[te]) * np.log(1 - p_te + eps))),
                 "accuracy": float(np.mean((p_te > 0.5) == y[te])), "reliability": rel},
    }
    res["runtime_s"] = round(time.time() - t0, 1)
    (args.out / "results.json").write_text(json.dumps(res, indent=1))
    plot_figures(args.out, cov, rel, curve)
    print(f"wrote {args.out / 'results.json'} and figures.png in {res['runtime_s']} s")
    print(f"A  gamma k = {k:.4f} +- {se_k:.4f}, theta = {theta:.4f} +- {se_t:.4f}; "
          f"Wald coverage {cov_k:.3f} / {cov_t:.3f}")
    print("A  binomial mean/min coverage: " + ", ".join(
        f"{m} {c.mean():.3f}/{c.min():.3f}" for m, c in cov.items()))
    print(f"B  n = {n} per arm; A/A FPR {fpr:.3f}; power {power:.3f}; "
          f"10 looks: naive {curve[10]['naive']:.3f}, Pocock {curve[10]['pocock']:.3f}")
    print(f"B  20 metrics: {res['B']['many_metrics']}")
    print("C  " + ", ".join(f"{nm} {a:+.3f} ({s:.3f}, boot {b:.3f})" for nm, a, s, b in zip(names, w, se, bse)))
    print(f"C  coverage {np.round(wc, 3)}; test ECE {rel['ece']:.3f}, Brier {res['C']['test']['brier']:.4f}")


if __name__ == "__main__":
    main()
