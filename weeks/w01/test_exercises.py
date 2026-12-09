"""Tests for Week 1: run `pytest weeks/w01 -q`, or one exercise with `-k <name>`.

References used: NumPy/SciPy linear algebra, scikit-learn's PCA, PyTorch autograd
(float64), and small cases you can check by hand. Every test fails against the
blank stubs and the buggy debug files; see `python check.py --verify weeks/w01`.
"""
import numpy as np
import pytest
import torch
from sklearn.decomposition import PCA

from mlgrade import load

ex = load(__file__)
dbg_ret = load(__file__, "debug_retrieval")
dbg_gd = load(__file__, "debug_linreg_gd")


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _spd_with_spectrum(eigs, seed=0):
    """Symmetric matrix Q diag(eigs) Q^T with a random orthogonal Q; returns (A, Q)."""
    n = len(eigs)
    Q, _ = np.linalg.qr(_rng(seed).normal(size=(n, n)))
    return (Q * np.asarray(eigs, dtype=float)) @ Q.T, Q


def _vandermonde(deg: int = 12, m: int = 60) -> np.ndarray:
    """Polynomial-fit design matrix on [0, 1]; cond ~ 1e8 for deg = 12."""
    return np.vander(np.linspace(0.0, 1.0, m), deg, increasing=True)


# ---------------------------------------------------------------------------
# Exercise 1: project
# ---------------------------------------------------------------------------
def test_project_hand_example():
    p, r = ex.project(np.array([1.0, 2.0, 3.0]), np.ones((3, 1)))
    assert np.allclose(p, [2.0, 2.0, 2.0]), "projection onto the all-ones line is the mean"
    assert np.allclose(r, [-1.0, 0.0, 1.0])


def test_project_fixes_vectors_already_in_column_space():
    A = _rng(1).normal(size=(8, 3))
    b = A @ np.array([1.0, -2.0, 0.5])
    p, r = ex.project(b, A)
    assert np.allclose(p, b, atol=1e-12), "b in col(A) must project to itself"
    assert np.linalg.norm(r) < 1e-12
    p2, _ = ex.project(p, A)
    assert np.allclose(p2, p, atol=1e-12), "projection must be idempotent: P(Pb) = Pb"


def test_project_matches_least_squares_fit():
    rng = _rng(2)
    A, b = rng.normal(size=(20, 4)), rng.normal(size=20)
    p, r = ex.project(b, A)
    w = np.linalg.lstsq(A, b, rcond=None)[0]
    assert p.shape == r.shape == (20,)
    assert np.allclose(p, A @ w, atol=1e-10)
    assert np.allclose(p + r, b)


def test_project_residual_orthogonal_even_when_ill_conditioned():
    A = _vandermonde()
    b = _rng(3).normal(size=A.shape[0])
    _, r = ex.project(b, A)
    rel = np.linalg.norm(A.T @ r) / (np.linalg.norm(A) * np.linalg.norm(b))
    assert rel < 1e-12, (
        f"relative |A^T r| = {rel:.1e}: use p = Q (Q^T b) from QR; inv(A^T A) gives ~7e-4 here"
    )


# ---------------------------------------------------------------------------
# Exercise 2: numerical_jacobian
# ---------------------------------------------------------------------------
def test_numerical_jacobian_linear_map_is_the_matrix():
    M = _rng(4).normal(size=(3, 5))
    J = ex.numerical_jacobian(lambda x: M @ x, _rng(5).normal(size=5))
    assert J.shape == (3, 5), "Jacobian of R^5 -> R^3 is (3, 5): rows = outputs"
    assert np.allclose(J, M, atol=1e-8)


def test_numerical_jacobian_scalar_function_gives_one_row():
    x = np.array([0.5, -1.0, 2.0])
    J = ex.numerical_jacobian(lambda v: float(v @ v), x)
    assert J.shape == (1, 3)
    assert np.allclose(J[0], 2 * x, atol=1e-8)


def test_numerical_jacobian_uses_central_differences():
    x = np.array([0.3, -0.7, 1.1])
    J = ex.numerical_jacobian(lambda v: np.sin(3 * v), x, eps=1e-4)
    err = np.abs(J - np.diag(3 * np.cos(3 * x))).max()
    assert err < 1e-6, f"error {err:.1e}: a forward difference has O(eps) error (~4e-4 here)"


def test_numerical_jacobian_integer_point_is_not_a_zero_jacobian():
    J = ex.numerical_jacobian(lambda v: v**2, np.array([1, 2, 3]))
    assert np.allclose(J, np.diag([2.0, 4.0, 6.0]), atol=1e-6), (
        "an int array silently drops the step (np.zeros_like(x) is int, so eps becomes 0): cast x to float64"
    )


def test_numerical_jacobian_does_not_modify_x():
    x = np.array([0.3, 0.7, 1.1, 3.3])  # x + eps - 2 eps + eps != x in float64 for these
    x0 = x.copy()
    ex.numerical_jacobian(lambda v: v**2, x)
    assert np.array_equal(x, x0), "perturb a copy (x + e), never x itself, not even 'temporarily'"


# ---------------------------------------------------------------------------
# Exercise 3: rank_and_nullspace
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("m,k,n", [(5, 3, 7), (8, 2, 4), (6, 6, 6), (3, 1, 9)])
def test_rank_and_nullspace_matches_numpy_rank(m, k, n):
    rng = _rng(m * 100 + n)
    A = rng.normal(size=(m, k)) @ rng.normal(size=(k, n))
    r, N = ex.rank_and_nullspace(A)
    assert isinstance(r, (int, np.integer)) and r == np.linalg.matrix_rank(A)
    assert N.shape == (n, n - r), "rank-nullity: dim null(A) = n - rank(A)"


def test_rank_and_nullspace_basis_is_orthonormal_and_annihilated():
    rng = _rng(6)
    A = rng.normal(size=(4, 2)) @ rng.normal(size=(2, 6))
    _, N = ex.rank_and_nullspace(A)
    assert np.allclose(N.T @ N, np.eye(N.shape[1]), atol=1e-12), "basis must be orthonormal"
    assert np.abs(A @ N).max() < 1e-12 * np.abs(A).max() * 10


def test_rank_and_nullspace_rtol_decides_tiny_singular_values():
    rng = _rng(7)
    U, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    V, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    A = (U * np.array([1.0, 1e-3, 1e-14])) @ V.T
    r_default, _ = ex.rank_and_nullspace(A)
    assert r_default == 3, "default rtol = max(m, n) * eps ~ 7e-16 keeps sigma = 1e-14"
    r, N = ex.rank_and_nullspace(A, rtol=1e-10)
    assert r == 2 and N.shape == (3, 1)
    assert abs(abs(N[:, 0] @ V[:, 2]) - 1.0) < 1e-8, "null vector = last right singular vector"


@pytest.mark.parametrize("scale", [1e-20, 1e20])
def test_rank_and_nullspace_tolerance_is_relative_to_sigma_max(scale):
    rng = _rng(34)
    A = scale * (rng.normal(size=(5, 2)) @ rng.normal(size=(2, 4)))
    r, N = ex.rank_and_nullspace(A)
    assert r == 2 and N.shape == (4, 2), (
        f"rank {r} at scale {scale:g}: the cutoff is rtol * sigma_max, not rtol on its own"
    )


def test_rank_and_nullspace_zero_matrix():
    r, N = ex.rank_and_nullspace(np.zeros((3, 4)))
    assert r == 0 and N.shape == (4, 4)
    assert np.allclose(N.T @ N, np.eye(4))


# ---------------------------------------------------------------------------
# Exercise 4: lstsq_qr
# ---------------------------------------------------------------------------
def test_lstsq_qr_matches_numpy():
    rng = _rng(8)
    X, y = rng.normal(size=(50, 5)), rng.normal(size=50)
    w = ex.lstsq_qr(X, y)
    assert w.shape == (5,)
    assert np.allclose(w, np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-10)


def test_lstsq_qr_multiple_right_hand_sides():
    rng = _rng(9)
    X, Y = rng.normal(size=(40, 4)), rng.normal(size=(40, 3))
    W = ex.lstsq_qr(X, Y)
    assert W.shape == (4, 3)
    assert np.allclose(W, np.linalg.lstsq(X, Y, rcond=None)[0], atol=1e-10)


def test_lstsq_qr_residual_orthogonal_to_columns():
    rng = _rng(10)
    X, y = rng.normal(size=(30, 6)), rng.normal(size=30)
    r = y - X @ ex.lstsq_qr(X, y)
    assert np.abs(X.T @ r).max() < 1e-10, "normal equations X^T r = 0 must hold at the solution"


def test_lstsq_qr_is_accurate_where_normal_equations_fail():
    X = _vandermonde()
    w_true = _rng(0).normal(size=X.shape[1])
    w = ex.lstsq_qr(X, X @ w_true)
    rel = np.linalg.norm(w - w_true) / np.linalg.norm(w_true)
    assert rel < 1e-6, (
        f"relative error {rel:.1e}: QR loses ~cond(X) = 1e8; solving X^T X w = X^T y "
        "loses cond(X)^2 = 1e16 and gives ~7e-2 here"
    )


# ---------------------------------------------------------------------------
# Exercise 5: softmax_jacobian
# ---------------------------------------------------------------------------
def _torch_softmax_jacobian(z: np.ndarray) -> np.ndarray:
    zt = torch.tensor(z, dtype=torch.float64)
    return torch.autograd.functional.jacobian(lambda t: torch.softmax(t, dim=-1), zt).numpy()


def test_softmax_jacobian_matches_torch_autograd():
    z = _rng(11).normal(size=5)
    J = ex.softmax_jacobian(z)
    assert J.shape == (5, 5)
    assert np.allclose(J, _torch_softmax_jacobian(z), atol=1e-12)


def test_softmax_jacobian_batched():
    z = _rng(12).normal(size=(2, 3, 4))
    J = ex.softmax_jacobian(z)
    assert J.shape == (2, 3, 4, 4), "leading dims are batch dims; output is (..., k, k)"
    for i in range(2):
        for j in range(3):
            assert np.allclose(J[i, j], _torch_softmax_jacobian(z[i, j]), atol=1e-12)


def test_softmax_jacobian_is_symmetric_with_zero_row_sums():
    J = ex.softmax_jacobian(_rng(13).normal(size=6))
    assert np.allclose(J, J.T, atol=1e-15), "diag(s) - s s^T is symmetric"
    assert np.allclose(J.sum(axis=1), 0.0, atol=1e-15), "J 1 = 0: adding c to all logits changes nothing"


def test_softmax_jacobian_is_stable_for_huge_logits():
    J = ex.softmax_jacobian(np.array([1000.0, 0.0, -1000.0]))
    assert np.all(np.isfinite(J)), "subtract max(z) before exp, or exp(1000) overflows to inf"
    assert np.allclose(J, 0.0, atol=1e-15), "a one-hot softmax is saturated: zero Jacobian"
    J2 = ex.softmax_jacobian(np.array([1000.0, 1000.0]))
    assert np.allclose(J2, [[0.25, -0.25], [-0.25, 0.25]])


def test_softmax_jacobian_shifts_each_row_by_its_own_max():
    z = np.array([[1000.0, 999.0, 998.0], [0.0, -1.0, -2.0]])
    J = ex.softmax_jacobian(z)
    assert np.all(np.isfinite(J)), "shift by max over the LAST axis per row; z - z.max() underflows row 2 to 0/0"
    ref = _torch_softmax_jacobian(np.array([0.0, -1.0, -2.0]))
    assert np.allclose(J[0], ref, atol=1e-12) and np.allclose(J[1], ref, atol=1e-12)


def test_softmax_jacobian_shift_invariant():
    z = _rng(14).normal(size=4)
    assert np.allclose(ex.softmax_jacobian(z + 37.0), ex.softmax_jacobian(z), atol=1e-14)


# ---------------------------------------------------------------------------
# Exercise 6: relu_neuron_grad (Parr & Howard, sections 5-6)
# ---------------------------------------------------------------------------
def _torch_neuron(w, b, X, y):
    wt = torch.tensor(w, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(b, dtype=torch.float64, requires_grad=True)
    act = torch.relu(torch.tensor(X) @ wt + bt)
    C = torch.mean((torch.tensor(y) - act) ** 2)
    C.backward()
    return C.item(), wt.grad.numpy(), bt.grad.item()


def test_relu_neuron_grad_matches_torch_autograd():
    rng = _rng(15)
    X, y, w = rng.normal(size=(40, 3)), rng.normal(size=40), rng.normal(size=3)
    C, dw, db = ex.relu_neuron_grad(w, 0.1, X, y)
    assert ((X @ w + 0.1) > 0).sum() not in (0, 40), "test needs a mix of active and inactive units"
    C_ref, dw_ref, db_ref = _torch_neuron(w, 0.1, X, y)
    assert np.isclose(C, C_ref, atol=1e-12)
    assert dw.shape == (3,) and np.allclose(dw, dw_ref, atol=1e-12)
    assert np.isclose(db, db_ref, atol=1e-12)


def test_relu_neuron_grad_hand_example():
    C, dw, db = ex.relu_neuron_grad(
        np.array([1.0, -1.0]), 0.5, np.array([[1.0, 0.0], [0.0, 2.0]]), np.array([1.0, 0.0])
    )
    # z = [1.5, -1.5]; activation = [1.5, 0]; e = [0.5, 0]; only sample 0 is active.
    assert np.isclose(C, 0.125)
    assert np.allclose(dw, [0.5, 0.0]) and np.isclose(db, 0.5)


def test_relu_neuron_grad_passes_no_gradient_at_the_kink():
    X, y = np.array([[1.0, 1.0], [2.0, 0.0]]), np.array([0.5, 1.0])
    C, dw, db = ex.relu_neuron_grad(np.array([1.0, -1.0]), 0.0, X, y)
    # z = [0, 2] exactly: sample 0 sits on the kink, where d max(0, z)/dz = 0 (as in torch.relu).
    assert np.isclose(C, 0.625)
    assert np.allclose(dw, [2.0, 0.0]) and np.isclose(db, 1.0), "mask with z > 0, not z >= 0"


def test_relu_neuron_grad_is_zero_when_every_unit_is_off():
    rng = _rng(16)
    X, y = rng.normal(size=(10, 4)), rng.normal(size=10)
    C, dw, db = ex.relu_neuron_grad(rng.normal(size=4), -1e3, X, y)
    assert np.isclose(C, np.mean(y**2)), "dead neuron predicts 0 everywhere"
    assert np.allclose(dw, 0.0) and db == 0.0, "no gradient flows through max(0, z) for z <= 0"


def test_relu_neuron_grad_all_active_is_the_linear_regression_gradient():
    rng = _rng(17)
    X, y, w = rng.uniform(0.1, 1.0, size=(12, 3)), rng.normal(size=12), np.ones(3)
    _, dw, db = ex.relu_neuron_grad(w, 0.2, X, y)
    e = X @ w + 0.2 - y
    assert np.allclose(dw, 2 / 12 * X.T @ e) and np.isclose(db, 2 / 12 * e.sum())


# ---------------------------------------------------------------------------
# Exercise 7: power_iteration
# ---------------------------------------------------------------------------
def test_power_iteration_matches_eigh():
    A, Q = _spd_with_spectrum([10.0, 3.0, 1.0, -2.0, 0.5], seed=18)
    lam, v = ex.power_iteration(A)
    assert np.isclose(lam, 10.0, atol=1e-8)
    assert abs(abs(v @ Q[:, 0]) - 1.0) < 1e-8, "v must align with the top eigenvector"


def test_power_iteration_keeps_the_sign_of_a_negative_dominant_eigenvalue():
    A, Q = _spd_with_spectrum([-7.0, 3.0, 1.0], seed=19)
    lam, v = ex.power_iteration(A)
    assert np.isclose(lam, -7.0, atol=1e-8), "dominant = largest |lambda|; return the Rayleigh quotient"
    assert np.linalg.norm(A @ v - lam * v) < 1e-7


def test_power_iteration_returns_unit_vector_with_sign_convention():
    A, _ = _spd_with_spectrum([4.0, 1.0, 0.5, 0.1], seed=20)
    _, v = ex.power_iteration(A)
    assert np.isclose(np.linalg.norm(v), 1.0)
    assert v[np.argmax(np.abs(v))] > 0, "largest-|.| entry must be positive"


def test_power_iteration_sign_convention_makes_the_seed_irrelevant():
    A, _ = _spd_with_spectrum([5.0, 2.0, 1.0, 0.5], seed=35)
    results = [ex.power_iteration(A, seed=s) for s in range(6)]
    for lam, v in results[1:]:
        assert np.isclose(lam, results[0][0], atol=1e-9)
        assert np.allclose(v, results[0][1], atol=1e-8), (
            "different random starts must give the same v: flip v so its largest-|.| entry is positive"
        )


# ---------------------------------------------------------------------------
# Exercise 8: pca_svd
# ---------------------------------------------------------------------------
def _correlated_data(n=100, d=6, seed=21):
    rng = _rng(seed)
    return rng.normal(size=(n, d)) @ rng.normal(size=(d, d)) + rng.normal(size=d) * 5


def test_pca_svd_matches_sklearn():
    X = _correlated_data()
    comps, var, ratio, scores = ex.pca_svd(X, 3)
    ref = PCA(n_components=3, svd_solver="full").fit(X)
    assert comps.shape == (3, 6) and scores.shape == (100, 3)
    assert np.allclose(comps, ref.components_, atol=1e-10), "same sign rule as sklearn's svd_flip"
    assert np.allclose(var, ref.explained_variance_, rtol=1e-10), "divide S^2 by n - 1"
    assert np.allclose(ratio, ref.explained_variance_ratio_, atol=1e-12)
    assert np.allclose(scores, ref.transform(X), atol=1e-9)


def test_pca_svd_components_orthonormal_and_scores_uncorrelated():
    X = _correlated_data(seed=22)
    comps, var, _, scores = ex.pca_svd(X, 4)
    assert np.allclose(comps @ comps.T, np.eye(4), atol=1e-12)
    assert np.allclose(np.cov(scores, rowvar=False), np.diag(var), atol=1e-9), (
        "scores along principal directions are uncorrelated, with variance = eigenvalue"
    )


def test_pca_svd_reconstruction_error_is_the_discarded_variance():
    X = _correlated_data(seed=23)
    n = X.shape[0]
    comps, var, ratio, scores = ex.pca_svd(X, 2)
    total = var[0] / ratio[0]
    resid = (X - X.mean(axis=0)) - scores @ comps
    assert np.isclose((resid**2).sum(), (n - 1) * (total - var.sum()), rtol=1e-9), (
        "Eckart-Young: the squared error of the rank-k reconstruction is the sum of the dropped sigma^2"
    )


def test_pca_svd_keeps_the_digits_of_a_tiny_variance_direction():
    rng = _rng(36)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    X = (rng.normal(size=(200, 3)) * np.array([1.0, 1e-3, 1e-8])) @ Q.T  # cond(X_c) ~ 1e8
    _, var, _, _ = ex.pca_svd(X, 3)
    ref = PCA(n_components=3, svd_solver="full").fit(X).explained_variance_
    assert np.allclose(var, ref, rtol=1e-6, atol=0.0), (
        f"smallest variance {var[-1]:.3e} vs {ref[-1]:.3e}: eigh of the covariance squares cond(X_c) "
        "to 1e16 and loses every digit of it; take the SVD of X_c"
    )


def test_pca_svd_wide_data():
    X = _rng(24).normal(size=(5, 20))
    comps, var, ratio, scores = ex.pca_svd(X, 3)
    ref = PCA(n_components=3, svd_solver="full").fit(X)
    assert np.allclose(comps, ref.components_, atol=1e-10)
    assert np.allclose(ratio, ref.explained_variance_ratio_, atol=1e-12)


# ---------------------------------------------------------------------------
# Exercise 9: ridge_path_svd
# ---------------------------------------------------------------------------
def test_ridge_path_svd_matches_regularized_normal_equations():
    rng = _rng(25)
    X, y = rng.normal(size=(30, 5)), rng.normal(size=30)
    lams = np.array([1e-3, 0.1, 1.0, 10.0, 100.0])
    W = ex.ridge_path_svd(X, y, lams)
    assert W.shape == (5, 5)
    for lam, w in zip(lams, W):
        ref = np.linalg.solve(X.T @ X + lam * np.eye(5), X.T @ y)
        assert np.allclose(w, ref, atol=1e-10), f"wrong ridge solution at lambda = {lam}"


@pytest.mark.parametrize("scale", [1.0, 1e6])
def test_ridge_path_svd_lambda_zero_is_the_min_norm_solution(scale):
    rng = _rng(26)
    X = scale * (rng.normal(size=(20, 3)) @ rng.normal(size=(3, 6)))  # rank 3, 6 columns
    y = rng.normal(size=20)
    W = ex.ridge_path_svd(X, y, np.array([0.0, 1.0]))
    assert np.all(np.isfinite(W)), "lambda = 0 with zero singular values: drop them, don't divide by 0"
    ref = np.linalg.pinv(X) @ y
    err = np.linalg.norm(W[0] - ref) / np.linalg.norm(ref)
    assert err < 1e-8, (
        f"relative error {err:.1e} at scale {scale:g}: the cutoff is max(n, d) * eps * s_max, relative to s_max"
    )


def test_ridge_path_svd_lambda_zero_full_rank_equals_lstsq():
    rng = _rng(27)
    X, y = rng.normal(size=(25, 4)), rng.normal(size=25)
    W = ex.ridge_path_svd(X, y, np.array([0.0]))
    assert np.allclose(W[0], np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-12)


def test_ridge_path_svd_norm_shrinks_as_lambda_grows():
    rng = _rng(28)
    X, y = rng.normal(size=(5, 12)), rng.normal(size=5)  # wide: more features than samples
    W = ex.ridge_path_svd(X, y, np.logspace(-3, 3, 7))
    norms = np.linalg.norm(W, axis=1)
    assert W.shape == (7, 12)
    assert np.all(np.diff(norms) < 0), "||w(lambda)|| must strictly decrease with lambda"


# ---------------------------------------------------------------------------
# Exercise 10: matmul_backward
# ---------------------------------------------------------------------------
def _torch_matmul_grads(A, B, G):
    At = torch.tensor(A, requires_grad=True)
    Bt = torch.tensor(B, requires_grad=True)
    (At @ Bt).backward(torch.tensor(G))
    return At.grad.numpy(), Bt.grad.numpy()


@pytest.mark.parametrize(
    "a_shape,b_shape",
    [((3, 4), (4, 2)), ((5, 3, 4), (5, 4, 2)), ((2, 1, 3, 4), (5, 4, 6)), ((3, 4), (7, 4, 2)),
     ((5, 3, 4), (1, 4, 2))],
    ids=["2d", "batched", "broadcast-4d-vs-3d", "broadcast-2d-vs-3d", "B-batch-stretched-from-1"],
)
def test_matmul_backward_matches_torch_autograd(a_shape, b_shape):
    rng = _rng(29)
    A, B = rng.normal(size=a_shape), rng.normal(size=b_shape)
    G = rng.normal(size=np.matmul(A, B).shape)
    gA, gB = ex.matmul_backward(A, B, G)
    assert gA.shape == A.shape and gB.shape == B.shape, "gradients must have the input shapes"
    rA, rB = _torch_matmul_grads(A, B, G)
    assert np.allclose(gA, rA, atol=1e-12) and np.allclose(gB, rB, atol=1e-12)


def test_matmul_backward_satisfies_the_trace_identity():
    rng = _rng(30)
    A, B, G = rng.normal(size=(3, 4)), rng.normal(size=(4, 2)), rng.normal(size=(3, 2))
    dA, dB = rng.normal(size=A.shape), rng.normal(size=B.shape)
    gA, gB = ex.matmul_backward(A, B, G)
    # dL = <G, dC> with dC = dA B + A dB (product rule) must equal <gA, dA> + <gB, dB>.
    assert np.isclose(np.sum(G * (dA @ B + A @ dB)), np.sum(gA * dA) + np.sum(gB * dB))


# ---------------------------------------------------------------------------
# Debug drill D1: debug_retrieval.py
# ---------------------------------------------------------------------------
def _brute_sq_dists(Q, K):
    return np.array([[np.sum((q - k) ** 2) for k in K] for q in Q])


def test_debug_retrieval_matches_brute_force_for_equal_sized_batches():
    rng = _rng(31)
    Q, K = rng.normal(size=(6, 4)) * 3, rng.normal(size=(6, 4))
    assert np.allclose(dbg_ret.pairwise_sq_dists(Q, K), _brute_sq_dists(Q, K), atol=1e-10)


def test_debug_retrieval_handles_unequal_batch_sizes():
    rng = _rng(32)
    Q, K = rng.normal(size=(4, 3)), rng.normal(size=(7, 3))
    D = dbg_ret.pairwise_sq_dists(Q, K)
    assert D.shape == (4, 7)
    assert np.allclose(D, _brute_sq_dists(Q, K), atol=1e-10)


def test_debug_retrieval_recall_on_paired_embeddings():
    Q, K = dbg_ret.make_pairs()
    assert dbg_ret.recall_at_1(Q, K) >= 0.95, "a brute-force loop gets 1.0 on this data"


def test_debug_retrieval_swapping_arguments_transposes_distances():
    rng = _rng(33)
    Q, K = rng.normal(size=(5, 3)) * 2, rng.normal(size=(5, 3))
    assert np.allclose(dbg_ret.pairwise_sq_dists(Q, K), dbg_ret.pairwise_sq_dists(K, Q).T, atol=1e-10)


# ---------------------------------------------------------------------------
# Debug drill D2: debug_linreg_gd.py
# ---------------------------------------------------------------------------
def test_debug_linreg_gd_standardize_gives_unit_variance_columns():
    X, _ = dbg_gd.make_data()
    Z, _, _ = dbg_gd.standardize(X)
    assert np.allclose(Z.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(Z.std(axis=0), 1.0, rtol=1e-2), "every column (not the whole array) needs std 1"


def test_debug_linreg_gd_matches_lstsq():
    X, y = dbg_gd.make_data()
    w, b, _ = dbg_gd.fit_gd(X, y)
    ref = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), y, rcond=None)[0]
    assert np.allclose(w, ref[1:], rtol=1e-6) and np.isclose(b, ref[0], rtol=1e-6)


def test_debug_linreg_gd_reaches_the_optimal_loss():
    X, y = dbg_gd.make_data()
    _, _, losses = dbg_gd.fit_gd(X, y)
    A = np.column_stack([np.ones(len(X)), X])
    opt = np.mean((A @ np.linalg.lstsq(A, y, rcond=None)[0] - y) ** 2)
    assert losses[-1] <= opt * (1 + 1e-6), f"final loss {losses[-1]:.4g} vs optimum {opt:.4g}"
