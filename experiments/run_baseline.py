"""Run a reproducible noise-free BPSK/QPSK end-to-end baseline."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics.communication import bit_error_rate, symbol_error_rate
from src.transmitter.bits import generate_bits
from src.transmitter.modulation import (
    demodulate_bpsk,
    demodulate_qpsk,
    modulate_bpsk,
    modulate_qpsk,
)
from src.transmitter.packet import deframe_packet, frame_packet
from src.utils.data_sources import create_simulated_experiment_run


def main() -> None:
    rng = np.random.default_rng(2026)
    payload = generate_bits(1024, rng)
    preamble = np.array([1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0], dtype=np.uint8)
    frame = frame_packet(payload, preamble)
    rows = []

    for name, modulate, demodulate, bits_per_symbol in (
        ("BPSK", modulate_bpsk, demodulate_bpsk, 1),
        ("QPSK", modulate_qpsk, demodulate_qpsk, 2),
    ):
        recovered_frame = demodulate(modulate(frame))
        recovered_payload = deframe_packet(recovered_frame, preamble)
        ber = bit_error_rate(frame, recovered_frame)
        ser = symbol_error_rate(frame, recovered_frame, bits_per_symbol)
        print(f"{name}: payload bits={recovered_payload.size}, BER={ber:.6f}, SER={ser:.6f}")
        if not np.array_equal(payload, recovered_payload):
            raise RuntimeError(f"{name} noise-free payload recovery failed")
        rows.append(
            {
                "modulation": name,
                "payload_bits": int(recovered_payload.size),
                "ber": ber,
                "ser": ser,
                "noise_free": True,
            }
        )
    output = create_simulated_experiment_run(
        "noise-free-baseline",
        root=Path(__file__).resolve().parents[1],
        metadata={"seed": 2026, "payload_bits": 1024},
    )
    pd.DataFrame(rows).to_csv(output / "baseline.csv", index=False)
    print(f"Saved simulation output under {output}")


if __name__ == "__main__":
    main()
