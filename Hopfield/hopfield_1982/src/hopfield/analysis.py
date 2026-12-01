"""Pattern generation, recall metrics, and Hopfield (1982) noise theory."""

import math

import jax.numpy as jnp
import numpy as np
from jax import Array, random


def random_patterns(key: Array, n: int, N: int) -> Array:
    """Sample n i.i.d. binary patterns of length N from Bernoulli(0.5)."""
    return random.bernoulli(key, 0.5, (n, N)).astype(jnp.int32)


def flip_exact(key: Array, pattern: Array, d: int) -> Array:
    """Flip exactly d distinct bits of a {0, 1} pattern."""
    N = pattern.shape[0]
    if d == 0:
        return pattern
    idx = random.permutation(key, N)[:d]
    return pattern.at[idx].set(1 - pattern[idx])


def hamming(a: Array, b: Array) -> Array:
    """Return Hamming distance between two patterns."""
    return jnp.sum(a != b)


def error_histogram(errors: np.ndarray) -> tuple[list[str], np.ndarray]:
    """Bin error counts into the Fig. 2 categories: 0..9, 10-19, 20-29, 30-39, 40-49, >49."""
    arr = np.asarray(errors, dtype=int)
    labels = [str(k) for k in range(10)] + ["10-19", "20-29", "30-39", "40-49", ">49"]
    counts = np.zeros(len(labels), dtype=float)
    for k in range(10):
        counts[k] = np.sum(arr == k)
    counts[10] = np.sum((arr >= 10) & (arr <= 19))
    counts[11] = np.sum((arr >= 20) & (arr <= 29))
    counts[12] = np.sum((arr >= 30) & (arr <= 39))
    counts[13] = np.sum((arr >= 40) & (arr <= 49))
    counts[14] = np.sum(arr > 49)
    total = counts.sum()
    probs = counts / total if total > 0 else counts
    return labels, probs


def p_bit_error(n: int, N: int) -> float:
    """Per-bit one-step error probability from Eq. 10: P = Phi(-(N/2) / sigma)."""
    if n <= 1:
        return 0.0
    sigma = math.sqrt((n - 1) * N / 2.0)
    z = (N / 2.0) / sigma
    return 0.5 * math.erfc(z / math.sqrt(2.0))