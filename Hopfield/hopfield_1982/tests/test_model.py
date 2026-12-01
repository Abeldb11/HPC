"""Exact mathematical and structural tests for hopfield.model."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from hopfield.analysis import random_patterns
from hopfield.model import (
    clip,
    energy,
    is_fixed,
    one_way,
    pm1_threshold,
    run,
    store,
)

jax.config.update("jax_enable_x64", True)


def test_store_matches_eq2_and_is_symmetric_zero_diag():
    key = random.PRNGKey(0)
    P = random_patterns(key, n=6, N=15)
    T = store(P)

    assert T.dtype == jnp.int32
    assert jnp.array_equal(T, T.T)
    assert jnp.all(jnp.diag(T) == 0)

    # Brute-force double loop of Eq. 2
    P_np = np.asarray(P)
    N = P_np.shape[1]
    T_ref = np.zeros((N, N), dtype=np.int32)
    for i in range(N):
        for j in range(N):
            if i != j:
                T_ref[i, j] = np.sum((2 * P_np[:, i] - 1) * (2 * P_np[:, j] - 1))
    np.testing.assert_array_equal(np.asarray(T), T_ref)


def test_eq8_energy_delta_single_flip():
    key = random.PRNGKey(1)
    k1, k2, k3 = random.split(key, 3)
    P = random_patterns(k1, n=4, N=20)
    T = store(P)
    V = random_patterns(k2, n=1, N=20)[0]
    U = random.normal(k3, (20,))

    for threshold in (0.0, U):
        e0 = energy(T, V, threshold)
        h = T @ V - threshold
        for i in range(20):
            V_flip = V.at[i].set(1 - V[i])
            dV = V_flip[i] - V[i]
            de_actual = energy(T, V_flip, threshold) - e0
            de_expected = -dV * h[i]
            np.testing.assert_allclose(de_actual, de_expected, atol=1e-10)


def test_run_symmetric_energy_monotone_and_fixed_point():
    key = random.PRNGKey(2)
    k1, k2, k3 = random.split(key, 3)
    P = random_patterns(k1, n=4, N=30)
    T = store(P)
    V0 = random_patterns(k2, n=1, N=30)[0]

    res = run(T, V0, k3, n_sweeps=20)
    e0 = energy(T, V0)
    trace = jnp.concatenate([jnp.array([e0]), res.energy_trace])
    assert jnp.all(jnp.diff(trace) <= 1e-12)
    assert bool(res.converged)
    assert bool(is_fixed(T, res.V))


def test_01_and_pm1_equivalence_all_states():
    key = random.PRNGKey(3)
    N = 6
    P = random_patterns(key, n=3, N=N)
    T = store(P)
    theta = pm1_threshold(T)

    # Enumerate all 2^N states and verify identical single-site updates
    for s in range(1 << N):
        V01 = jnp.array([(s >> b) & 1 for b in range(N)], dtype=jnp.int32)
        S_pm1 = 2 * V01 - 1
        h01 = T @ V01
        h_pm1 = T @ S_pm1 - theta

        new01 = jnp.where(h01 > 0, 1, jnp.where(h01 < 0, 0, V01))
        new_pm1 = jnp.where(h_pm1 > 0, 1, jnp.where(h_pm1 < 0, -1, S_pm1))
        assert jnp.array_equal(2 * new01 - 1, new_pm1)


def test_single_stored_pattern_is_fixed_point():
    key = random.PRNGKey(4)
    P = random_patterns(key, n=1, N=25)
    T = store(P)
    assert bool(is_fixed(T, P[0]))


def test_clamp_reproducibility_and_vmap():
    key = random.PRNGKey(5)
    k1, k2, k3 = random.split(key, 3)
    P = random_patterns(k1, n=4, N=20)
    T = store(P)
    V0_batch = random_patterns(k2, n=5, N=20)
    clamp = jnp.arange(20) < 6

    # Clamp holds bits fixed and same key gives identical trajectory
    r1 = run(T, V0_batch[0], k3, n_sweeps=10, clamp=clamp)
    r2 = run(T, V0_batch[0], k3, n_sweeps=10, clamp=clamp)
    assert jnp.array_equal(r1.V[:6], V0_batch[0, :6])
    assert jnp.array_equal(r1.V, r2.V)
    assert jnp.array_equal(r1.energy_trace, r2.energy_trace)

    # vmap over starts agrees with Python loop
    keys = random.split(k3, 5)
    vmapped = jax.vmap(lambda v, k: run(T, v, k, n_sweeps=10, clamp=clamp))(V0_batch, keys)
    for idx in range(5):
        single = run(T, V0_batch[idx], keys[idx], n_sweeps=10, clamp=clamp)
        assert jnp.array_equal(vmapped.V[idx], single.V)
        assert jnp.allclose(vmapped.energy_trace[idx], single.energy_trace)


def test_variants_clip_and_one_way():
    key = random.PRNGKey(6)
    k1, k2 = random.split(key)
    P = random_patterns(k1, n=5, N=20)
    T = store(P)

    Tc = clip(T)
    assert jnp.all((Tc == -1) | (Tc == 0) | (Tc == 1))
    assert jnp.array_equal(Tc == 0, T == 0)
    assert jnp.array_equal(Tc > 0, T > 0)
    assert jnp.array_equal(Tc < 0, T < 0)

    To = one_way(k2, T)
    nonzero_orig = T != 0
    kept_ij = To != 0
    kept_ji = To.T != 0
    # For every originally nonzero pair, exactly one direction is kept
    assert jnp.all(jnp.where(nonzero_orig, kept_ij ^ kept_ji, True))
    assert jnp.all(jnp.diag(To) == 0)