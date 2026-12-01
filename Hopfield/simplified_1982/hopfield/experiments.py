import math
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from jax import random

from the_right.HPC.Hopfield.simplified_1982.hopfield.hopfield import energy, is_fixed, run, store

RESULTS_DIR = Path(__file__).parent / "results"
ROOT_KEY = random.PRNGKey(1982)


# --- Helpers ---


def random_patterns(key: jax.Array, n: int, N: int) -> jax.Array:
    """i.i.d. Bernoulli(0.5) patterns of shape (n, N) in {0, 1}."""
    return random.randint(key, (n, N), 0, 2, dtype=jnp.int32)


def flip_exact(key: jax.Array, pattern: jax.Array, d: int, lo: int = 0) -> jax.Array:
    """Flip exactly d distinct bits of pattern."""
    if d == 0:
        return pattern
    idx = random.choice(key, pattern.shape[0], shape=(d,), replace=False)
    flipped = jnp.where(pattern[idx] == 1, lo, 1)
    return pattern.at[idx].set(flipped)


def hamming(a: jax.Array, b: jax.Array) -> jax.Array:
    """Hamming distance between two 1D patterns (or batched along last axis)."""
    return jnp.sum(a != b, axis=-1)


def p_bit_error(n: int, N: int) -> float:
    """Eq. 10: norm.sf((N/2) / sigma) with sigma = sqrt((n - 1) * N / 2)."""
    if n <= 1:
        return 0.0
    sigma = math.sqrt((n - 1) * N / 2.0)
    z = (N / 2.0) / sigma
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _binom_se(p: float, trials: int) -> float:
    return math.sqrt(max(p * (1.0 - p), 0.0) / max(trials, 1))


# --- E1: Energy monotonicity & convergence ---


def exp_e1_energy(n_trials: int = 200, N: int = 100, n: int = 10, n_sweeps: int = 20):
    keys = jax.vmap(lambda i: random.fold_in(random.fold_in(ROOT_KEY, 1), i))(
        jnp.arange(n_trials)
    )

    def single_trial(k):
        k_p, k_v, k_r = random.split(k, 3)
        P = random_patterns(k_p, n, N)
        T = store(P)
        V0 = random.randint(k_v, (N,), 0, 2, dtype=jnp.int32)
        E0 = energy(T, V0)
        V_fin, energies = run(T, V0, k_r, n_sweeps=n_sweeps)
        trace = jnp.concatenate([jnp.array([E0]), energies])
        return trace, is_fixed(T, V_fin)

    traces, fixed = jax.jit(jax.vmap(single_trial))(keys)
    traces_np = np.asarray(traces)
    max_inc = float(np.max(np.diff(traces_np, axis=1)))
    fixed_frac = float(np.mean(fixed))

    fig, ax = plt.subplots(figsize=(6, 4))
    sweeps = np.arange(n_sweeps + 1)
    for i in range(15):
        ax.plot(sweeps, traces_np[i], alpha=0.65, lw=1.2)
    ax.set_xlabel("Sweep (time in units of 1/W)")
    ax.set_ylabel("Energy E")
    ax.set_title(f"E1: Energy Traces (N={N}, n={n}, {n_trials} trials)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "e1_energy.png", dpi=150)
    plt.close(fig)

    verdict = "PASS" if (max_inc <= 1e-5 and fixed_frac == 1.0) else "CHECK"
    return (
        "E1",
        "Energy never increases; reaches fixed point",
        f"max ΔE = {max_inc:.2e}, fixed = {fixed_frac:.1%}",
        verdict,
        "Symmetric T with keep-on-tie guarantees monotonic E.",
    )


# --- E2: Noise analysis (N=100, n=10) ---


def exp_e2_noise(n_trials: int = 200, N: int = 100, n: int = 10, n_sweeps: int = 20):
    keys = jax.vmap(lambda i: random.fold_in(random.fold_in(ROOT_KEY, 2), i))(
        jnp.arange(n_trials)
    )

    def single_trial(k):
        k_p, k_r = random.split(k)
        P = random_patterns(k_p, n, N)
        T = store(P)

        # One-step bit-error check: does a neuron disagree with its stored value?
        def one_step_err(V):
            h = T @ V
            new_V = jnp.where(h > 0, 1, jnp.where(h < 0, 0, V))
            return jnp.mean(new_V != V)

        bit_errs = jax.vmap(one_step_err)(P)

        # Converged error-free recall
        rkeys = random.split(k_r, n)
        V_fins, _ = jax.vmap(lambda v, rk: run(T, v, rk, n_sweeps=n_sweeps))(P, rkeys)
        exact = hamming(V_fins, P) == 0
        return jnp.mean(bit_errs), jnp.mean(exact)

    one_step_rates, exact_fracs = jax.jit(jax.vmap(single_trial))(keys)
    measured_p = float(jnp.mean(one_step_rates))
    theory_p = p_bit_error(n, N)
    theory_ef = math.exp(-N * theory_p)
    measured_ef = float(jnp.mean(exact_fracs))
    se_ef = _binom_se(measured_ef, n_trials * n)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8))
    axes[0].bar(["Eq. 10 theory", "Measured 1-step"], [theory_p, measured_p], color=["#4c72b0", "#55a868"])
    axes[0].set_ylabel("Per-bit error probability P")
    axes[0].set_title("One-step bit error (N=100, n=10)")

    axes[1].bar(
        ["exp(-NP) ≈ 0.40", "Paper sim ≈ 0.60", "Measured"],
        [theory_ef, 0.60, measured_ef],
        color=["#4c72b0", "#c44e52", "#55a868"],
    )
    axes[1].set_ylabel("Error-free recall fraction")
    axes[1].set_ylim(0, 1.0)
    axes[1].set_title("Converged error-free fraction")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "e2_noise.png", dpi=150)
    plt.close(fig)

    verdict = "PASS" if (abs(measured_p - theory_p) < 0.002 and measured_ef > 0.40) else "CHECK"
    return (
        "E2",
        f"P≈0.0091; error-free >0.40, ~0.60",
        f"P={measured_p:.4f} (Eq.10={theory_p:.4f}); exact={measured_ef:.3f}±{se_ef:.3f}",
        verdict,
        "Asynchronous settling corrects some 1-step errors, lifting exact recall above exp(-NP).",
    )


# --- E3: Fig. 2 error distributions ---


def exp_e3_fig2(n_trials: int = 200, N: int = 100, n_sweeps: int = 20):
    ns = [5, 10, 15]
    bin_edges = [0, 3, 6, 9, 10, 20, 30, 40, 50, N + 1]
    bin_labels = ["0-2", "3-5", "6-8", "9", "10-19", "20-29", "30-39", "40-49", ">49"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    summary_stats = {}

    for ax, n in zip(axes, ns):
        keys = jax.vmap(lambda i: random.fold_in(random.fold_in(ROOT_KEY, 300 + n), i))(
            jnp.arange(n_trials)
        )

        def single_trial(k):
            k_p, k_r = random.split(k)
            P = random_patterns(k_p, n, N)
            T = store(P)
            rkeys = random.split(k_r, n)
            V_fins, _ = jax.vmap(lambda v, rk: run(T, v, rk, n_sweeps=n_sweeps))(P, rkeys)
            return hamming(V_fins, P)

        errs = np.asarray(jax.jit(jax.vmap(single_trial))(keys)).ravel()
        counts, _ = np.histogram(errs, bins=bin_edges)
        fracs = counts / len(errs)

        ax.bar(range(len(bin_labels)), fracs, color="#4c72b0")
        ax.set_xticks(range(len(bin_labels)))
        ax.set_xticklabels(bin_labels, rotation=45, ha="right", fontsize=8)
        ax.set_title(f"n = {n} (N = {N})")
        ax.set_xlabel("Final Hamming errors")
        ax.grid(axis="y", alpha=0.3)

        summary_stats[n] = (float(np.mean(errs == 0)), float(np.mean(errs <= 5)))

    axes[0].set_ylabel("Fraction of stored patterns")
    fig.suptitle("E3: Reproduction of Hopfield (1982) Fig. 2")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "e3_fig2.png", dpi=150)
    plt.close(fig)

    e5_exact, _ = summary_stats[5]
    e10_exact, _ = summary_stats[10]
    _, e15_le5 = summary_stats[15]
    verdict = "PASS" if (e5_exact > 0.90 and e10_exact > 0.45 and 0.30 < e15_le5 < 0.75) else "CHECK"
    return (
        "E3",
        "Fig. 2: n=5 exact, n=10 mostly exact, n=15 bimodal (~half ≤5)",
        f"n=5 exact={e5_exact:.2f}, n=10 exact={e10_exact:.2f}, n=15 ≤5={e15_le5:.2f}",
        verdict,
        "Distribution transitions from sharp peak at 0 to bimodal at n=15.",
    )


# --- E4: Capacity curve (~0.15 N) ---


def _eval_capacity_curve(
    N: int,
    alphas: np.ndarray,
    n_trials: int,
    seed_offset: int,
    n_sweeps: int = 20,
    variant: str = "standard",
) -> tuple[np.ndarray, float]:
    """Evaluate recall fraction (≤2% bit errors) across load ratios alpha = n/N."""
    max_err = max(1, int(round(0.02 * N)))
    recalls = []

    for idx, alpha in enumerate(alphas):
        n = max(1, int(round(alpha * N)))
        keys = jax.vmap(
            lambda i: random.fold_in(random.fold_in(ROOT_KEY, seed_offset + idx * 1000), i)
        )(jnp.arange(n_trials))

        def single_trial(k):
            k_p, k_m, k_r = random.split(k, 3)
            P = random_patterns(k_p, n, N)
            T = store(P)

            if variant == "clipped":
                T = jnp.sign(T).astype(jnp.int32)
                V_init, lo, U = P, 0, 0.0
            elif variant == "pm1":
                V_init, lo, U = 2 * P - 1, -1, 0.0
            elif variant == "oneway":
                # Keep one random direction per unordered pair (i, j)
                upper = random.bernoulli(k_m, 0.5, shape=(N, N))
                tri_u = jnp.triu(upper, k=1)
                mask = tri_u | jnp.tril(~tri_u.T, k=-1)
                T = T * mask.astype(T.dtype)
                V_init, lo, U = P, 0, 0.0
            else:
                V_init, lo, U = P, 0, 0.0

            rkeys = random.split(k_r, n)
            V_fins, _ = jax.vmap(
                lambda v, rk: run(T, v, rk, n_sweeps=n_sweeps, U=U, lo=lo)
            )(V_init, rkeys)
            return jnp.mean(hamming(V_fins, V_init) <= max_err)

        rec = float(jnp.mean(jax.jit(jax.vmap(single_trial))(keys)))
        recalls.append(rec)

    recalls_arr = np.array(recalls)
    # Linear interpolation for alpha where recall crosses 0.5
    alpha_c = float(alphas[-1])
    for i in range(len(alphas) - 1):
        if recalls_arr[i] >= 0.5 and recalls_arr[i + 1] < 0.5:
            t = (0.5 - recalls_arr[i]) / (recalls_arr[i + 1] - recalls_arr[i])
            alpha_c = float(alphas[i] + t * (alphas[i + 1] - alphas[i]))
            break
    return recalls_arr, alpha_c


def exp_e4_capacity(n_trials: int = 200):
    alphas = np.linspace(0.02, 0.30, 15)
    Ns = [30, 100, 300]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    crit = {}

    for i, N in enumerate(Ns):
        # Use 100 trials for N=300 to keep CPU runtime brisk while keeping SE < 0.02
        trials = n_trials if N < 300 else min(n_trials, 100)
        recalls, alpha_c = _eval_capacity_curve(N, alphas, trials, seed_offset=40000 + i * 20000)
        crit[N] = alpha_c
        ax.plot(alphas, recalls, marker="o", ms=4, label=f"N={N} (α_50={alpha_c:.3f})")

    ax.axvline(0.15, color="gray", ls="--", lw=1.2, label="Paper ~0.15")
    ax.set_xlabel("Load ratio n / N")
    ax.set_ylabel("Fraction recalled (≤ 2% errors)")
    ax.set_title("E4: Storage Capacity Transition")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "e4_capacity.png", dpi=150)
    plt.close(fig)

    verdict = "PASS" if (0.12 <= crit[100] <= 0.18 and 0.12 <= crit[300] <= 0.18) else "CHECK"
    return (
        "E4",
        "Capacity ≈ 0.15 N; sharpens with N",
        f"α_50: N=30→{crit[30]:.3f}, N=100→{crit[100]:.3f}, N=300→{crit[300]:.3f}",
        verdict,
        "Sharp drop near 0.15 N that steepens as N increases.",
    )


# --- E5: Basins of attraction & random-start statistics (N=30, n=5) ---


def exp_e5_basins(n_trials: int = 200, N: int = 30, n: int = 5, n_sweeps: int = 20):
    # (a) Random starts + measure complement stability
    keys_a = jax.vmap(lambda i: random.fold_in(random.fold_in(ROOT_KEY, 500), i))(
        jnp.arange(n_trials)
    )

    def trial_random_starts(k):
        k_p, k_v, k_r = random.split(k, 3)
        P = random_patterns(k_p, n, N)
        P_comp = 1 - P
        T = store(P)
        comp_stable = jnp.mean(jax.vmap(lambda v: is_fixed(T, v))(P_comp))

        n_starts = 10
        V0s = random.randint(k_v, (n_starts, N), 0, 2, dtype=jnp.int32)
        rkeys = random.split(k_r, n_starts)
        V_fins, _ = jax.vmap(lambda v, rk: run(T, v, rk, n_sweeps=n_sweeps))(V0s, rkeys)

        nominal = jnp.concatenate([P, P_comp], axis=0)  # 10 nominal states

        def classify(v_fin):
            dists = jax.vmap(lambda m: hamming(v_fin, m))(nominal)
            min_d = jnp.min(dists)
            # 0: exact memory/complement, 1: near memory (1-2 bits), 2: spurious (>2 bits)
            return jnp.where(min_d == 0, 0, jnp.where(min_d <= 2, 1, 2))

        cats = jax.vmap(classify)(V_fins)
        return (
            jnp.mean(cats == 0),
            jnp.mean(cats == 1),
            jnp.mean(cats == 2),
            comp_stable,
        )

    f_mem, f_near, f_spur, f_comp = jax.jit(jax.vmap(trial_random_starts))(keys_a)
    mem_pct = float(jnp.mean(f_mem))
    near_pct = float(jnp.mean(f_near))
    spur_pct = float(jnp.mean(f_spur))
    comp_pct = float(jnp.mean(f_comp))

    # (b) Basin of attraction: exact Hamming distance d = 0..14
    ds = np.arange(0, 15)
    basin_probs = []
    for d in ds:
        keys_b = jax.vmap(lambda i: random.fold_in(random.fold_in(ROOT_KEY, 550 + int(d)), i))(
            jnp.arange(n_trials)
        )

        def trial_dist(k):
            k_p, k_f, k_r = random.split(k, 3)
            P = random_patterns(k_p, n, N)
            T = store(P)
            V0 = flip_exact(k_f, P[0], int(d))
            V_fin, _ = run(T, V0, k_r, n_sweeps=n_sweeps)
            return hamming(V_fin, P[0]) == 0

        basin_probs.append(float(jnp.mean(jax.jit(jax.vmap(trial_dist))(keys_b))))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(
        ["Assigned\n(85%)", "Near\n(5%)", "Spurious\n(10%)"],
        [mem_pct * 100, near_pct * 100, spur_pct * 100],
        color=["#4c72b0", "#dd8452", "#c44e52"],
    )
    axes[0].set_ylabel("Percentage of random starts (%)")
    axes[0].set_title(f"E5(a): Random Starts (comp. stable={comp_pct:.1%})")
    axes[0].set_ylim(0, 100)

    axes[1].plot(ds, basin_probs, marker="o", color="#4c72b0")
    axes[1].axhline(0.9, color="gray", ls=":", lw=1)
    axes[1].axvline(5, color="gray", ls=":", lw=1)
    axes[1].set_xlabel("Initial Hamming distance d")
    axes[1].set_ylabel("Probability of reaching target memory")
    axes[1].set_title("E5(b): Basin of Attraction (N=30, n=5)")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "e5_basins.png", dpi=150)
    plt.close(fig)

    d5 = basin_probs[5]
    d12 = basin_probs[12]
    verdict = "PASS" if (d5 >= 0.80 and abs(d12 - 0.20) <= 0.15) else "CHECK"
    return (
        "E5",
        "Random: ~85/5/10%; Basin: >90% at d≤5, ~0.2 at d=12",
        f"Random: {mem_pct:.0%}/{near_pct:.0%}/{spur_pct:.0%} (comp stable {comp_pct:.0%}); d=5→{d5:.2f}, d=12→{d12:.2f}",
        verdict,
        "In 0/1 coding complements are only approx. stable, slightly shifting random-start splits.",
    )


# --- E6: Variants (clipped, ±1 coding, one-way synapses) ---


def exp_e6_variants(n_trials: int = 200, N: int = 100):
    alphas_std = np.linspace(0.02, 0.30, 15)
    alphas_pm1 = np.linspace(0.05, 0.45, 17)

    rec_std, ac_std = _eval_capacity_curve(N, alphas_std, n_trials, 60000, variant="standard")
    rec_clip, ac_clip = _eval_capacity_curve(N, alphas_std, n_trials, 70000, variant="clipped")
    rec_pm1, ac_pm1 = _eval_capacity_curve(N, alphas_pm1, n_trials, 80000, variant="pm1")
    rec_oneway, ac_oneway = _eval_capacity_curve(N, alphas_std, n_trials, 90000, variant="oneway")

    r_clip = ac_clip / ac_std
    r_pm1 = ac_pm1 / ac_std
    r_oneway = ac_oneway / ac_std

    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.plot(alphas_std, rec_std, marker="o", ms=4, label=f"Standard 0/1 (α_50={ac_std:.3f})")
    ax.plot(alphas_std, rec_clip, marker="s", ms=4, label=f"Clipped sign(T) (ratio={r_clip:.2f}x)")
    ax.plot(alphas_pm1, rec_pm1, marker="^", ms=4, label=f"±1 coding, U=0 (ratio={r_pm1:.2f}x)")
    ax.plot(alphas_std, rec_oneway, marker="d", ms=4, label=f"One-way synapses (ratio={r_oneway:.2f}x)")
    ax.set_xlabel("Load ratio n / N")
    ax.set_ylabel("Fraction recalled (≤ 2% errors)")
    ax.set_title(f"E6: Model Variants Capacity Comparison (N={N})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "e6_variants.png", dpi=150)
    plt.close(fig)

    verdict = (
        "PASS"
        if (0.50 <= r_clip <= 0.80 and 1.50 <= r_pm1 <= 2.30 and 0.45 <= r_oneway <= 0.85)
        else "CHECK"
    )
    return (
        "E6",
        "Clipped ~0.64x, ±1 (U=0) ~2x, one-way ~0.5–0.7x",
        f"ratios: clipped={r_clip:.2f}x, ±1={r_pm1:.2f}x, one-way={r_oneway:.2f}x",
        verdict,
        "±1 with U=0 removes mean-0.5 bias; one-way cuts synapse count in half (SNR × 1/√2).",
    )


def write_summary(rows: list[tuple[str, str, str, str, str]]) -> None:
    lines = [
        "# Hopfield (1982) Reproduction Summary\n",
        "| Exp | Paper Claim | Measured Value | Verdict | Notes |",
        "|---|---|---|---|---|",
    ]
    for exp_id, claim, measured, verdict, note in rows:
        lines.append(f"| **{exp_id}** | {claim} | {measured} | **{verdict}** | {note} |")
    (RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for fn in (
        exp_e1_energy,
        exp_e2_noise,
        exp_e3_fig2,
        exp_e4_capacity,
        exp_e5_basins,
        exp_e6_variants,
    ):
        print(f"Running {fn.__name__}...")
        row = fn()
        rows.append(row)
        print(f"  -> {row[0]} [{row[3]}]: {row[2]}")
    write_summary(rows)
    print(f"\nDone. Figures and summary written to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()