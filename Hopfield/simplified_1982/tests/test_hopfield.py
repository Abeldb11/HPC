import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from jax import random

from experiments import p_bit_error, random_patterns
from hopfield import energy, is_fixed, run, store, sweep


def _python_sweep_ref(T, V, key, U=0.0, lo=0):
    """Plain Python reference loop for sweep (Milestone M1 verification)."""
    N = V.shape[0]
    sites = np.asarray(random.randint(key, (N,), 0, N))
    U_arr = np.broadcast_to(np.asarray(U), (N,))
    T_np = np.asarray(T)
    state = np.array(V, copy=True)
    for i in sites:
        h = float(np.dot(T_np[i], state) - U_arr[i])
        if h > 0:
            state[i] = 1
        elif h < 0:
            state[i] = lo
    return jnp.asarray(state, dtype=V.dtype)


def test_store_exact_eq2():
    """1. store is symmetric, zero-diagonal, and matches brute-force Eq. 2."""
    key = random.PRNGKey(0)
    P = random_patterns(key, n=6, N=15)
    T = store(P)

    assert T.dtype == jnp.int32
    assert jnp.array_equal(T, T.T)
    assert jnp.all(jnp.diag(T) == 0)

    P_np = np.asarray(P)
    expected = np.zeros((15, 15), dtype=np.int32)
    for i in range(15):
        for j in range(15):
            if i != j:
                expected[i, j] = sum(
                    (2 * P_np[s, i] - 1) * (2 * P_np[s, j] - 1) for s in range(6)
                )
    assert np.array_equal(np.asarray(T), expected)


def test_energy_difference_eq8():
    """2. Eq. 8: ΔE from flipping neuron i equals -ΔV_i * ((T @ V)_i - U_i)."""
    key = random.PRNGKey(1)
    k1, k2, k3 = random.split(key, 3)
    P = random_patterns(k1, n=5, N=20)
    T = store(P)
    V = random.randint(k2, (20,), 0, 2)
    U_rand = random.normal(k3, (20,))

    for U in (0.0, U_rand):
        U_arr = jnp.broadcast_to(jnp.asarray(U), V.shape)
        E0 = energy(T, V, U_arr)
        h = T @ V - U_arr
        for i in range(20):
            V_flip = V.at[i].set(1 - V[i])
            dV = V_flip[i] - V[i]
            dE_actual = energy(T, V_flip, U_arr) - E0
            dE_expected = -dV * h[i]
            assert jnp.allclose(dE_actual, dE_expected, atol=1e-10)


def test_energy_monotonic_and_fixed_point():
    """3. Energy is non-increasing along run, sweep matches Python ref, and ends at a fixed point."""
    key = random.PRNGKey(2)
    k1, k2, k3 = random.split(key, 3)
    P = random_patterns(k1, n=4, N=30)
    T = store(P)
    V0 = random.randint(k2, (30,), 0, 2)

    # Check JAX sweep against plain Python reference loop
    V_jax = sweep(T, V0, k3)
    V_ref = _python_sweep_ref(T, V0, k3)
    assert jnp.array_equal(V_jax, V_ref)

    E0 = energy(T, V0)
    V_final, energies = run(T, V0, k3, n_sweeps=25)
    trace = jnp.concatenate([jnp.array([E0]), energies])
    assert jnp.all(jnp.diff(trace) <= 1e-10)
    assert bool(is_fixed(T, V_final))


def test_01_and_pm1_equivalence():
    """4. 0/1 coding (U=0) gives identical updates to ±1 coding (θ_i = -Σ_j T_ij)."""
    key = random.PRNGKey(3)
    k1, k2, k3 = random.split(key, 3)
    P = random_patterns(k1, n=5, N=25)
    T = store(P)
    V0 = random.randint(k2, (25,), 0, 2)
    S0 = 2 * V0 - 1
    theta = -jnp.sum(T, axis=1)

    V_final, _ = run(T, V0, k3, n_sweeps=15, U=0.0, lo=0)
    S_final, _ = run(T, S0, k3, n_sweeps=15, U=theta, lo=-1)
    assert jnp.array_equal(2 * V_final - 1, S_final)


def test_single_pattern_is_fixed_point():
    """5. With n=1, the stored pattern is a fixed point."""
    key = random.PRNGKey(4)
    P = random_patterns(key, n=1, N=40)
    T = store(P)
    assert bool(is_fixed(T, P[0]))


def test_reproducibility_and_vmap_parity():
    """6. Same key gives identical trajectory; vmap over trials matches a Python loop."""
    key = random.PRNGKey(5)
    P = random_patterns(key, n=4, N=20)
    T = store(P)
    keys = random.split(random.PRNGKey(6), 8)
    V0s = random.randint(random.PRNGKey(7), (8, 20), 0, 2)

    # Reproducibility
    V_a, E_a = run(T, V0s[0], keys[0], n_sweeps=10)
    V_b, E_b = run(T, V0s[0], keys[0], n_sweeps=10)
    assert jnp.array_equal(V_a, V_b)
    assert jnp.array_equal(E_a, E_b)

    # vmap vs Python loop
    V_vmap, E_vmap = jax.vmap(lambda v, k: run(T, v, k, n_sweeps=10))(V0s, keys)
    for idx in range(8):
        V_loop, E_loop = run(T, V0s[idx], keys[idx], n_sweeps=10)
        assert jnp.array_equal(V_vmap[idx], V_loop)
        assert jnp.allclose(E_vmap[idx], E_loop, atol=1e-10)


def test_p_bit_error_eq10():
    """7. p_bit_error(100, 10) matches Hopfield's printed value (~0.0091)."""
    p = p_bit_error(n=10, N=100)
    assert abs(p - 0.0091) < 2e-4