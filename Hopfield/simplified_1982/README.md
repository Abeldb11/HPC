# Hopfield (1982) in JAX

A compact JAX implementation of J. J. Hopfield, *"Neural networks and physical systems with emergent collective computational abilities"*, PNAS 79, 2554–2558 (1982), reproducing the paper's core results and model variants.

## Structure

```text
.
├── hopfield/
│   ├── hopfield.py      # Core model: store (Eq. 2), energy (Eq. 7), sweep/run (Eq. 1), is_fixed
│   ├── experiments.py   # Experiments E1–E6, saves plots and summary.md to results/
│   └── results/         # Generated figures (e1–e6) + summary.md
├── tests/
│   └── test_hopfield.py # 7 exact unit tests (run in float64)
├── pyproject.toml       # Project metadata and pytest path configuration
└── README.md