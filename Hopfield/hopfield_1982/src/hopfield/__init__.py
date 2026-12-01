"""Hopfield (1982) associative memory model in JAX."""

from hopfield.analysis import (
    error_histogram,
    flip_exact,
    hamming,
    p_bit_error,
    random_patterns,
)
from hopfield.model import (
    Result,
    clip,
    energy,
    is_fixed,
    one_way,
    pm1_threshold,
    random_asymmetric,
    run,
    store,
    sweep,
)

__all__ = [
    "Result",
    "clip",
    "energy",
    "error_histogram",
    "flip_exact",
    "hamming",
    "is_fixed",
    "one_way",
    "p_bit_error",
    "pm1_threshold",
    "random_asymmetric",
    "random_patterns",
    "run",
    "store",
    "sweep",
]