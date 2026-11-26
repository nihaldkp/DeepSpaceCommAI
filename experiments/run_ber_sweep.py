"""Run a seeded empirical BPSK/QPSK BER curve at equal Eb/N0."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.metrics.ber_curve import simulate_ber_curve
from src.utils.data_sources import create_simulated_experiment_run


def main() -> None:
    results = simulate_ber_curve()
    output = create_simulated_experiment_run(
        "ber-sweep",
        root=Path(__file__).resolve().parents[1],
        metadata={"seed": 2033, "source": "simulation"},
    )
    results.to_csv(output / "ber_sweep.csv", index=False)
    figure, axis = plt.subplots(figsize=(8, 5))
    theory = results.drop_duplicates("eb_n0_db")
    axis.semilogy(
        theory["eb_n0_db"],
        theory["theoretical_ber"],
        "k--",
        label="Coherent BPSK/QPSK AWGN theory",
    )
    for modulation, group in results.groupby("modulation"):
        nonzero = group.loc[group["measured_ber"] > 0]
        axis.semilogy(
            nonzero["eb_n0_db"],
            nonzero["measured_ber"],
            "o-",
            label=f"{modulation} Monte Carlo",
        )
    axis.set(xlabel="Eb/N0 (dB)", ylabel="Bit error rate", ylim=(1e-6, 1.0))
    axis.grid(True, which="both", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "ber_sweep.png", dpi=160)
    print(results.to_string(index=False))
    print("Zero-error rows are reported as measured BER=0 and omitted from the log plot.")


if __name__ == "__main__":
    main()
