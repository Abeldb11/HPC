"""Core Hopfield (1982) model, asynchronous dynamics, and weight variants."""

from typing import NamedTuple

import jax.numpy as jnp
from jax import Array, lax, random


class Result(NamedTuple):
    """Output of an asynchronous Hopfield dynamics run."""

    V: Array
    energy_trace: Array
    converged: Array


def store(patterns: Array) -> Array:
    """Build Hebbian weight matrix T_ij = sum_s (2V_i^s - 1)(2V_j^s - 1), T_ii = 0 (Eq. 2).

    Args:
        patterns: Binary array of shape (n, N) with entries in {0, 1}.

    Returns:
        Symmetric int32 weight matrix of shape (N, N) with zero diagonal.
    """
    xi = 2 * patterns.astype(jnp.int32) - 1
    T = xi.T @ xi
    return T - jnp.diag(jnp.diag(T))


def energy(T: Array, V: Array, U: Array | float = 0.0) -> Array:
    """Compute Hopfield energy E = -1/2 sum_{i!=j} T_ij V_i V_j + sum_i U_i V_i (Eq. 7)."""
    return -0.5 * (V @ T @ V) + jnp.sum(U * V)


def is_fixed(
    T: Array,
    V: Array,
    U: Array | float = 0.0,
    lo: int = 0,
    clamp: Array | None = None,
) -> Array:
    """Return True if no unclamped neuron would change state under Eq. 1."""
    N = V.shape[0]
    U_vec = jnp.broadcast_to(U, (N,))
    clamp_mask = jnp.zeros(N, dtype=bool) if clamp is None else clamp
    h = T @ V - U_vec
    new = jnp.where(h > 0, 1, jnp.where(h < 0, lo, V))
    new = jnp.where(clamp_mask, V, new)
    return jnp.all(new == V)


def sweep(
    T: Array,
    V: Array,
    key: Array,
    U: Array | float = 0.0,
    lo: int = 0,
    clamp: Array | None = None,
) -> Array:
    """Perform one asynchronous sweep of N random-site updates with replacement (Eq. 1)."""
    N = V.shape[0]
    U_vec = jnp.broadcast_to(U, (N,))
    clamp_mask = jnp.zeros(N, dtype=bool) if clamp is None else clamp
    sites = random.randint(key, (N,), 0, N)

    def step(state: Array, i: Array) -> tuple[Array, None]:
        h = T[i] @ state - U_vec[i]
        new = jnp.where(h > 0, 1, jnp.where(h < 0, lo, state[i]))
        new = jnp.where(clamp_mask[i], state[i], new)
        return state.at[i].set(new), None

    final_V, _ = lax.scan(step, V, sites)
    return final_V


def run(
    T: Array,
    V0: Array,
    key: Array,
    n_sweeps: int = 20,
    U: Array | float = 0.0,
    lo: int = 0,
    clamp: Array | None = None,
) -> Result:
    """Run n_sweeps of asynchronous updates from V0 and record energy after each sweep."""
    N = V0.shape[0]
    U_vec = jnp.broadcast_to(U, (N,))
    clamp_mask = jnp.zeros(N, dtype=bool) if clamp is None else clamp

    def body(state: Array, k: Array) -> tuple[Array, Array]:
        state = sweep(T, state, k, U_vec, lo, clamp_mask)
        return state, energy(T, state, U_vec)

    V, E = lax.scan(body, V0, random.split(key, n_sweeps))
    return Result(V=V, energy_trace=E, converged=is_fixed(T, V, U_vec, lo=lo, clamp=clamp_mask))


def clip(T: Array) -> Array:
    """Clip synaptic weights to {-1, 0, +1} via algebraic sign."""
    return jnp.sign(T)


def one_way(key: Array, T: Array) -> Array:
    """Keep exactly one random direction per (i, j) synapse pair, zeroing the opposite."""
    keep_upper = random.bernoulli(key, 0.5, T.shape)
    mask = jnp.triu(keep_upper, k=1) | jnp.tril(~keep_upper.T, k=-1)
    return jnp.where(mask, T, 0)


def pm1_threshold(T: Array) -> Array:
    """Return theta_i = -sum_j T_ij, the exact +-1 equivalent of 0/1 coding with U = 0."""
    return -jnp.sum(T, axis=1)


def random_asymmetric(key: Array, N: int) -> Array:
    """Sample an N x N asymmetric weight matrix with entries ~ U[-1, 1] and zero diagonal."""
    T = random.uniform(key, (N, N), minval=-1.0, maxval=1.0)
    return T - jnp.diag(jnp.diag(T))