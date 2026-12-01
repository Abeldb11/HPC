"""Reproduce the quantitative experiments from Hopfield (1982).

Usage:
    python experiments/reproduce.py [--only NAME] [--quick|--full] [--seed 0]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from jax import random

from hopfield.analysis import error_histogram, flip_exact, hamming, p_bit_error, random_patterns
from hopfield.model import clip, energy, one_way, pm1_threshold, random_asymmetric, run, store


def _binom_se(p: float, trials: int) -> float:
    return math.sqrt(max(p * (1.0 - p), 0.0) / max(trials, 1))


def exp_energy(key: jax.Array, outdir: Path, full: bool) -> dict:
    """(a) Symmetric energy monotonicity; (b) N=30 random asymmetric T stability."""
    n_matrices = 20 if full else 5
    n_starts = 50
    N = 30

    # (a) Symmetric T energy traces
    k_sym, k_asym = random.split(key)
    P = random_patterns(k_sym, n=4, N=N)
    T_sym = store(P)
    k_starts, k_runs = random.split(k_sym)
    V0s = random_patterns(k_starts, n=10, N=N)
    sym_res = jax.vmap(lambda v, k: run(T_sym, v, k, n_sweeps=20))(V0s, random.split(k_runs, 10))
    e0s = jax.vmap(lambda v: energy(T_sym, v))(V0s)
    traces = jnp.concatenate([e0s[:, None], sym_res.energy_trace], axis=1)
    monotone = bool(jnp.all(jnp.diff(traces, axis=1) <= 1e-9))

    # (b) Random asymmetric T
    fixed_rates = []
    distinct_counts = []
    for m in range(n_matrices):
        km = random.fold_in(k_asym, m)
        k_t, k_v, k_r = random.split(km, 3)
        T_asym = random_asymmetric(k_t, N)
        V0_asym = random_patterns(k_v, n=n_starts, N=N)
        res = jax.vmap(lambda v, k: run(T_asym, v, k, n_sweeps=20))(
            V0_asym, random.split(k_r, n_starts)
        )
        fixed_rates.append(float(jnp.mean(res.converged)))
        unique_states = {tuple(row.tolist()) for row in np.asarray(res.V)}
        distinct_counts.append(len(unique_states))

    mean_fixed = float(np.mean(fixed_rates))
    mean_distinct = float(np.mean(distinct_counts))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for row in np.asarray(traces):
        ax1.plot(row, alpha=0.8)
    ax1.set_title("Symmetric T: Energy Traces (N=30, n=4)")
    ax1.set_xlabel("Sweep")
    ax1.set_ylabel("Energy E")

    ax2.bar(["Fixed-point rate", "Distinct end states / 10"], [mean_fixed, mean_distinct / 10.0])
    ax2.set_title(f"Asymmetric T (N=30, {n_starts} starts x {n_matrices} matrices)")
    ax2.set_ylim(0, 1.1)
    fig.tight_layout()
    fig.savefig(outdir / "energy.png", dpi=150)
    plt.close(fig)

    ok = monotone and (mean_fixed > 0.5)
    return {
        "claim": "Symmetric E monotone; asymmetric T settles mostly to few fixed points",
        "paper_value": "Monotone; 2-3 end states in 50 trials",
        "measured": f"monotone={monotone}, fixed={mean_fixed:.2f}, distinct={mean_distinct:.1f}",
        "ok": ok,
    }


def exp_fig2(key: jax.Array, outdir: Path, full: bool) -> dict:
    """Reproduce Fig. 2 error histograms (N=100, n=5,10,15) and Eq. 10 one-step bit error."""
    N = 100
    ns = [5, 10, 15]
    n_sets = 200 if full else 15
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)

    exact_rates = {}
    one_step_p10 = 0.0

    for ax, n in zip(axes, ns, strict=True):
        all_errs = []
        one_step_errs = []
        for s in range(n_sets):
            ks = random.fold_in(key, n * 10000 + s)
            k_p, k_r = random.split(ks)
            P = random_patterns(k_p, n=n, N=N)
            T = store(P)

            if n == 10:
                h = P @ T.T
                pred = jnp.where(h > 0, 1, jnp.where(h < 0, 0, P))
                one_step_errs.append(float(jnp.mean(pred != P)))

            res = jax.vmap(lambda v, k: run(T, v, k, n_sweeps=20))(P, random.split(k_r, n))
            errs = jax.vmap(hamming)(res.V, P)
            all_errs.extend(np.asarray(errs).tolist())

        all_errs_np = np.asarray(all_errs)
        exact_rates[n] = float(np.mean(all_errs_np == 0))
        if n == 10:
            one_step_p10 = float(np.mean(one_step_errs))

        labels, probs = error_histogram(all_errs_np)
        ax.bar(range(len(labels)), probs, width=0.8)
        ax.set_ylabel("Probability")
        ax.set_title(f"N={N}, n={n} (exact={exact_rates[n]:.2f})")

    axes[-1].set_xticks(range(len(labels)))
    axes[-1].set_xticklabels(labels, rotation=45, ha="right")
    axes[-1].set_xlabel("Number of Errors in State")
    fig.tight_layout()
    fig.savefig(outdir / "fig2.png", dpi=150)
    plt.close(fig)

    p_theory = p_bit_error(10, 100)
    se = _binom_se(exact_rates[10], n_sets * 10)
    ok = (
        exact_rates[5] > 0.90
        and exact_rates[10] > 0.40 - 2 * se
        and abs(one_step_p10 - p_theory) < 0.005
    )
    return {
        "claim": "Fig. 2 histograms & Eq. 10 (N=100, n=10)",
        "paper_value": f"P_1step~{p_theory:.4f}, exact(n=10)~0.60 (>0.40)",
        "measured": f"P_1step={one_step_p10:.4f}, exact(5/10/15)="
        f"{exact_rates[5]:.2f}/{exact_rates[10]:.2f}/{exact_rates[15]:.2f}",
        "ok": ok,
    }


def _capacity_curve(
    key: jax.Array,
    N: int,
    alphas: np.ndarray,
    n_sets: int,
    mode: str = "standard",
) -> np.ndarray:
    rates = []
    for idx, alpha in enumerate(alphas):
        n = max(1, int(round(alpha * N)))
        good = []
        for s in range(n_sets):
            ks = random.fold_in(key, idx * 10000 + s)
            k_p, k_t, k_r = random.split(ks, 3)
            P = random_patterns(k_p, n=n, N=N)
            T = store(P)
            lo = 0
            U = 0.0
            V_init = P

            if mode == "clip":
                T = clip(T)
            elif mode == "one_way":
                T = one_way(k_t, T)
            elif mode == "pm1_zero":
                lo = -1
                V_init = 2 * P - 1
            elif mode == "pm1_equiv":
                lo = -1
                U = pm1_threshold(T)
                V_init = 2 * P - 1

            res = jax.vmap(lambda v, k: run(T, v, k, n_sweeps=15, U=U, lo=lo))(
                V_init, random.split(k_r, n)
            )
            errs = jax.vmap(hamming)(res.V, V_init)
            good.append(float(jnp.mean(errs <= max(1, int(0.05 * N)))))
        rates.append(float(np.mean(good)))
    return np.asarray(rates)


def exp_capacity(key: jax.Array, outdir: Path, full: bool) -> dict:
    """Capacity transition near n/N = 0.15 across N in {30, 100, 300}."""
    Ns = [30, 100, 300] if full else [30, 100]
    alphas = np.linspace(0.02, 0.30, 15 if full else 8)
    n_sets = 40 if full else 6

    fig, ax = plt.subplots(figsize=(7, 4.5))
    half_points = {}
    for i, N in enumerate(Ns):
        rates = _capacity_curve(random.fold_in(key, i), N, alphas, n_sets)
        ax.plot(alphas, rates, marker="o", label=f"N={N}")
        below = np.where(rates < 0.5)[0]
        half_points[N] = float(alphas[below[0]]) if len(below) > 0 else float(alphas[-1])

    ax.axvline(0.15, color="k", linestyle="--", alpha=0.6, label="0.15 N (paper)")
    ax.set_xlabel("Load n / N")
    ax.set_ylabel("Fraction recalled (<= 5% errors)")
    ax.set_title("Capacity Transition")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "capacity.png", dpi=150)
    plt.close(fig)

    c100 = half_points[100]
    return {
        "claim": "Capacity ~ 0.15 N",
        "paper_value": "0.15",
        "measured": ", ".join(f"N={k}:{v:.2f}" for k, v in half_points.items()),
        "ok": 0.10 <= c100 <= 0.22,
    }


def exp_basin(key: jax.Array, outdir: Path, full: bool) -> dict:
    """N=30, n=5 basins of attraction, random starts, and complement stability."""
    N, n = 30, 5
    n_sets = 100 if full else 10
    distances = [0, 2, 4, 5, 8, 10, 12]

    assigned_hits = 0
    near_hits = 0
    total_rand = 0
    comp_stable = 0
    total_comp = 0
    dist_hits = {d: 0 for d in distances}
    dist_total = {d: 0 for d in distances}

    for s in range(n_sets):
        ks = random.fold_in(key, s)
        k_p, k_rand, k_d, k_r = random.split(ks, 4)
        P = random_patterns(k_p, n=n, N=N)
        T = store(P)
        targets = jnp.concatenate([P, 1 - P], axis=0)

        # (a) Random starts
        V_rand = random_patterns(k_rand, n=20, N=N)
        res_rand = jax.vmap(lambda v, k: run(T, v, k, n_sweeps=20))(V_rand, random.split(k_r, 20))
        for v in res_rand.V:
            dists = jax.vmap(lambda t: hamming(v, t))(targets)
            min_d = int(jnp.min(dists))
            if min_d == 0:
                assigned_hits += 1
            elif min_d <= 2:
                near_hits += 1
            total_rand += 1

        # (b) Exact-distance starts
        for d in distances:
            for idx in range(n):
                kf = random.fold_in(k_d, d * 100 + idx)
                kr = random.fold_in(k_r, d * 100 + idx + 500)
                V0 = flip_exact(kf, P[idx], d)
                res = run(T, V0, kr, n_sweeps=20)
                if int(hamming(res.V, P[idx])) == 0:
                    dist_hits[d] += 1
                dist_total[d] += 1

        # (c) Complement stability
        comp_res = jax.vmap(lambda v, k: run(T, v, k, n_sweeps=5))(1 - P, random.split(k_r, n))
        comp_stable += int(jnp.sum(jax.vmap(hamming)(comp_res.V, 1 - P) == 0))
        total_comp += n

    frac_assigned = assigned_hits / total_rand
    frac_near = near_hits / total_rand
    frac_comp = comp_stable / total_comp
    curve = [dist_hits[d] / dist_total[d] for d in distances]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(distances, curve, marker="o")
    ax.axhline(0.90, color="g", linestyle="--", alpha=0.5, label="90% (d<=5)")
    ax.axhline(0.20, color="r", linestyle="--", alpha=0.5, label="20% (d=12)")
    ax.set_xlabel("Initial Hamming Distance d")
    ax.set_ylabel("Probability of Reaching Nearest Memory")
    ax.set_title("Basin of Attraction (N=30, n=5)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "basin.png", dpi=150)
    plt.close(fig)

    p_d5 = dist_hits[5] / dist_total[5]
    p_d12 = dist_hits[12] / dist_total[12]
    ok = (p_d5 > 0.80) and (abs(p_d12 - 0.20) < 0.15)
    return {
        "claim": "N=30, n=5 basins (>90% at d<=5, ~0.2 at d=12; ~85% random)",
        "paper_value": "d=5:>0.90, d=12:~0.20, rand:~0.85",
        "measured": f"d=5:{p_d5:.2f}, d=12:{p_d12:.2f}, rand:{frac_assigned:.2f} "
        f"(near:{frac_near:.2f}, comp_stable:{frac_comp:.2f})",
        "ok": ok,
    }


def exp_variants(key: jax.Array, outdir: Path, full: bool) -> dict:
    """Compare standard capacity against clipped, +-1 (U=0), and one-way synapses."""
    N = 100
    alphas = np.linspace(0.02, 0.36, 12 if full else 7)
    n_sets = 30 if full else 5
    modes = ["standard", "clip", "one_way", "pm1_zero"]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    caps = {}
    for i, mode in enumerate(modes):
        rates = _capacity_curve(random.fold_in(key, i), N, alphas, n_sets, mode=mode)
        ax.plot(alphas, rates, marker="o", label=mode)
        below = np.where(rates < 0.5)[0]
        caps[mode] = float(alphas[below[0]]) if len(below) > 0 else float(alphas[-1])

    ax.set_xlabel("Load n / N")
    ax.set_ylabel("Fraction recalled (<= 5% errors)")
    ax.set_title("Synaptic Variants Capacity Comparison (N=100)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "variants.png", dpi=150)
    plt.close(fig)

    base = max(caps["standard"], 1e-6)
    r_clip = caps["clip"] / base
    r_one = caps["one_way"] / base
    r_pm1 = caps["pm1_zero"] / base
    ok = (0.45 <= r_clip <= 0.85) and (0.35 <= r_one <= 0.70) and (r_pm1 >= 1.3)
    return {
        "claim": "Variant capacity ratios: clip ~0.64, one-way ~0.5, +-1 (U=0) ~2x",
        "paper_value": "clip:0.64, one_way:0.50, pm1:2.00",
        "measured": f"clip:{r_clip:.2f}, one_way:{r_one:.2f}, pm1:{r_pm1:.2f}",
        "ok": ok,
    }


EXPERIMENTS = {
    "energy": exp_energy,
    "fig2": exp_fig2,
    "capacity": exp_capacity,
    "basin": exp_basin,
    "variants": exp_variants,
}


def write_summary(rows: list[dict], outdir: Path) -> None:
    lines = [
        "# Hopfield (1982) Reproduction Summary",
        "",
        "| Experiment | Paper Claim | Paper Value | Measured | Pass |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        status = "PASS" if row["ok"] else "DEVIATION"
        lines.append(
            f"| `{row['name']}` | {row['claim']} | {row['paper_value']} | "
            f"{row['measured']} | {status} |"
        )
    (outdir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Hopfield (1982) experiments.")
    parser.add_argument("--only", choices=list(EXPERIMENTS.keys()), default=None)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true", help="Fast CI-sized run (default)")
    group.add_argument("--full", action="store_true", help="Full paper-scale run")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", type=Path, default=Path("results"))
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    root_key = random.PRNGKey(args.seed)
    selected = [args.only] if args.only else list(EXPERIMENTS.keys())

    rows = []
    for idx, name in enumerate(selected):
        print(f"Running {name} ({'full' if args.full else 'quick'})...")
        res = EXPERIMENTS[name](random.fold_in(root_key, idx), args.outdir, full=args.full)
        res["name"] = name
        rows.append(res)
        print(f"  -> {res['measured']} [{'PASS' if res['ok'] else 'DEVIATION'}]")

    write_summary(rows, args.outdir)
    print(f"Wrote figures and summary to {args.outdir}/")


if __name__ == "__main__":
    main()