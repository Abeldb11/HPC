"""Fast sanity checks for the paper's headline quantitative claims."""

import jax
import jax.numpy as jnp
from jax import random

from hopfield.analysis import flip_exact, hamming, p_bit_error, random_patterns
from hopfield.model import run, store


def test_p_bit_error_matches_paper():
    # Paper prints P = 0.0091 for N=100, n=10 (exact erfc value is ~0.00921)
    p = p_bit_error(n=10, N=100)
    assert abs(p - 0.0091) < 2e-4


def test_capacity_ordering_n5_vs_n30():
    key = random.PRNGKey(10)
    N = 100

    def recall_rate(n: int, k: jax.Array) -> float:
        k_pat, k_run = random.split(k)
        P = random_patterns(k_pat, n=n, N=N)
        T = store(P)
        keys = random.split(k_run, n)
        res = jax.vmap(lambda v, rk: run(T, v, rk, n_sweeps=15))(P, keys)
        errs = jax.vmap(hamming)(res.V, P)
        return float(jnp.mean(errs <= 2))

    k5, k30 = random.split(key)
    rate_5 = recall_rate(5, k5)
    rate_30 = recall_rate(30, k30)
    assert rate_5 > 0.9
    assert rate_30 < 0.2


def test_basin_of_attraction_n30_n5():
    key = random.PRNGKey(20)
    N, n = 30, 5
    n_sets = 10
    hits = 0
    total = 0

    for s in range(n_sets):
        ks = random.fold_in(key, s)
        k_pat, k_flip, k_run = random.split(ks, 3)
        P = random_patterns(k_pat, n=n, N=N)
        T = store(P)
        for idx in range(n):
            for d in (1, 2, 3):
                kf = random.fold_in(k_flip, idx * 10 + d)
                kr = random.fold_in(k_run, idx * 10 + d)
                V0 = flip_exact(kf, P[idx], d)
                res = run(T, V0, kr, n_sweeps=15)
                if int(hamming(res.V, P[idx])) == 0:
                    hits += 1
                total += 1

    assert hits / total > 0.85