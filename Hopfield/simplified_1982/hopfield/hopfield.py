import jax
import jax.numpy as jnp
from jax import lax, random


def store(P: jax.Array) -> jax.Array:
    """Hebbian storage (Eq. 2) for binary patterns P of shape (n, N) in {0, 1}."""
    xi = (2 * P - 1).astype(jnp.int32)
    T = xi.T @ xi
    return T - jnp.diag(jnp.diag(T))


def energy(T: jax.Array, V: jax.Array, U: jax.Array | float = 0.0) -> jax.Array:
    """Network energy (Eq. 7) including threshold term."""
    Vf = V.astype(jnp.result_type(T, V, jnp.float32))
    Tf = T.astype(Vf.dtype)
    Uf = jnp.broadcast_to(jnp.asarray(U, dtype=Vf.dtype), Vf.shape)
    return -0.5 * (Vf @ Tf @ Vf) + jnp.sum(Uf * Vf)


def sweep(
    T: jax.Array,
    V: jax.Array,
    key: jax.Array,
    U: jax.Array | float = 0.0,
    lo: int = 0,
) -> jax.Array:
    """N asynchronous updates at random sites with replacement (Eq. 1)."""
    N = V.shape[0]
    U_arr = jnp.broadcast_to(jnp.asarray(U), V.shape)
    sites = random.randint(key, (N,), 0, N)

    def step(state, i):
        h = jnp.dot(T[i], state) - U_arr[i]
        new_val = jnp.where(h > 0, 1, jnp.where(h < 0, lo, state[i]))
        return state.at[i].set(new_val.astype(state.dtype)), None

    final_V, _ = lax.scan(step, V, sites)
    return final_V


def run(
    T: jax.Array,
    V0: jax.Array,
    key: jax.Array,
    n_sweeps: int = 20,
    U: jax.Array | float = 0.0,
    lo: int = 0,
) -> tuple[jax.Array, jax.Array]:
    """Run n_sweeps asynchronous sweeps, returning (V_final, energy_per_sweep)."""
    U_arr = jnp.broadcast_to(jnp.asarray(U), V0.shape)

    def body(V, k):
        V_next = sweep(T, V, k, U_arr, lo=lo)
        return V_next, energy(T, V_next, U_arr)

    return lax.scan(body, V0, random.split(key, n_sweeps))


def is_fixed(T: jax.Array, V: jax.Array, U: jax.Array | float = 0.0) -> jax.Array:
    """Return True if no neuron would change state under Eq. 1."""
    U_arr = jnp.broadcast_to(jnp.asarray(U), V.shape)
    h = T @ V - U_arr
    return jnp.all(jnp.where(V == 1, h >= 0, h <= 0))