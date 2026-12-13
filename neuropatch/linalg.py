"""Pure-Python linear algebra & information theory utilities (zero dependencies)."""

from __future__ import annotations

import math
import random
from typing import List, Tuple

Vector = List[float]
Matrix = List[List[float]]


def zeros_vec(n: int) -> Vector:
    return [0.0] * n


def zeros_mat(rows: int, cols: int) -> Matrix:
    return [[0.0] * cols for _ in range(rows)]


def eye(n: int, scale: float = 1.0) -> Matrix:
    m = zeros_mat(n, n)
    for i in range(n):
        m[i][i] = scale
    return m


def clone_mat(a: Matrix) -> Matrix:
    return [row[:] for row in a]


def dot(u: Vector, v: Vector) -> float:
    return sum(x * y for x, y in zip(u, v))


def vec_norm(u: Vector) -> float:
    return math.sqrt(sum(x * x for x in u))


def normalize(u: Vector, eps: float = 1e-12) -> Vector:
    n = vec_norm(u)
    if n < eps:
        return [0.0] * len(u)
    return [x / n for x in u]


def vec_add(u: Vector, v: Vector, scale_v: float = 1.0) -> Vector:
    return [x + scale_v * y for x, y in zip(u, v)]


def vec_sub(u: Vector, v: Vector) -> Vector:
    return [x - y for x, y in zip(u, v)]


def mat_vec(a: Matrix, x: Vector) -> Vector:
    return [sum(a_ij * x_j for a_ij, x_j in zip(row, x)) for row in a]


def mat_t_vec(a: Matrix, x: Vector) -> Vector:
    cols = len(a[0])
    out = [0.0] * cols
    for i, row in enumerate(a):
        xi = x[i]
        for j, val in enumerate(row):
            out[j] += val * xi
    return out


def mat_add(a: Matrix, b: Matrix, scale_b: float = 1.0) -> Matrix:
    return [
        [x + scale_b * y for x, y in zip(ra, rb)]
        for ra, rb in zip(a, b)
    ]


def mat_sub(a: Matrix, b: Matrix) -> Matrix:
    return [[x - y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def outer(u: Vector, v: Vector, scale: float = 1.0) -> Matrix:
    return [[scale * ui * vj for vj in v] for ui in u]


def frobenius_norm(a: Matrix) -> float:
    return math.sqrt(sum(val * val for row in a for val in row))


def row_norms(a: Matrix) -> Vector:
    return [vec_norm(row) for row in a]


def flatten_mats(mats: List[Matrix]) -> Vector:
    out: Vector = []
    for m in mats:
        for row in m:
            out.extend(row)
    return out


def cosine_similarity(u: Vector, v: Vector, eps: float = 1e-12) -> float:
    nu = vec_norm(u)
    nv = vec_norm(v)
    if nu < eps or nv < eps:
        return 0.0
    return dot(u, v) / (nu * nv)


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def relu(u: Vector) -> Vector:
    return [x if x > 0.0 else 0.0 for x in u]


def tanh_vec(u: Vector) -> Vector:
    return [math.tanh(x) for x in u]


def softmax(logits: Vector) -> Vector:
    m = max(logits)
    exps = [math.exp(max(-50.0, min(50.0, x - m))) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def kl_divergence(p: Vector, q: Vector, eps: float = 1e-12) -> float:
    """Compute KL(p || q) for two discrete probability distributions."""
    total = 0.0
    for pi, qi in zip(p, q):
        p_c = max(pi, eps)
        q_c = max(qi, eps)
        total += p_c * math.log(p_c / q_c)
    return max(0.0, total)


def rank1_orthogonal_project(w: Matrix, u: Vector, alpha: float) -> Matrix:
    """Distribution-preserving Rank-1 orthogonal ablation: W' = W - alpha * u u^T W."""
    u_hat = normalize(u)
    if vec_norm(u_hat) < 1e-12:
        return clone_mat(w)
    # u^T W -> vector of length cols
    ut_w = mat_t_vec(w, u_hat)
    delta = outer(u_hat, ut_w, scale=-alpha)
    return mat_add(w, delta)


def truncated_svd(
    a: Matrix, k: int, n_iter: int = 18, seed: int = 42
) -> Tuple[List[Vector], List[float], List[Vector]]:
    """Compute top-k singular triplets (U, S, V) via power iteration + deflation."""
    rng = random.Random(seed)
    rows = len(a)
    cols = len(a[0])
    k = min(k, rows, cols)
    residual = clone_mat(a)
    u_list: List[Vector] = []
    s_list: List[float] = []
    v_list: List[Vector] = []

    for _ in range(k):
        v = normalize([rng.gauss(0.0, 1.0) for _ in range(cols)])
        for _ in range(n_iter):
            u_raw = mat_vec(residual, v)
            u_norm = vec_norm(u_raw)
            if u_norm < 1e-12:
                break
            u = [x / u_norm for x in u_raw]
            v_raw = mat_t_vec(residual, u)
            v_norm = vec_norm(v_raw)
            if v_norm < 1e-12:
                break
            v = [x / v_norm for x in v_raw]
        u_raw = mat_vec(residual, v)
        sigma = vec_norm(u_raw)
        if sigma < 1e-10:
            break
        u = [x / sigma for x in u_raw]
        u_list.append(u)
        s_list.append(sigma)
        v_list.append(v)
        # Deflate residual -= sigma * u v^T
        residual = mat_add(residual, outer(u, v, scale=-sigma))

    return u_list, s_list, v_list


def reconstruct_from_svd(
    u_list: List[Vector], s_list: List[float], v_list: List[Vector], rows: int, cols: int
) -> Matrix:
    out = zeros_mat(rows, cols)
    for u, s, v in zip(u_list, s_list, v_list):
        for i in range(rows):
            su_i = s * u[i]
            row_out = out[i]
            for j in range(cols):
                row_out[j] += su_i * v[j]
    return out
