"""Analytical and Monte Carlo BER calculations for coherent uncoded signaling."""

import numpy as np
import pandas as pd
from scipy.special import erfc

from src.channel.noise import add_awgn
from src.metrics.communication import bit_error_rate
from src.transmitter.bits import generate_bits
from src.transmitter.modulation import (
    demodulate_bpsk,
    demodulate_qpsk,
    modulate_bpsk,
    modulate_qpsk,
)


def theoretical_bpsk_ber(eb_n0_db: float) -> float:
    """Return coherent uncoded BPSK BER in AWGN."""
    if not np.isfinite(eb_n0_db):
        raise ValueError("eb_n0_db must be finite")
    return float(0.5 * erfc(np.sqrt(10.0 ** (eb_n0_db / 10.0))))


def simulate_ber_curve(
    eb_n0_values_db: tuple[float, ...] = (-4, -2, 0, 2, 4, 6, 8, 10, 12),
    bit_count: int = 100_000,
    seed: int = 2033,
) -> pd.DataFrame:
    """Measure BER for BPSK/QPSK at equal Eb/N0 with reproducible noise."""
    if bit_count < 100 or bit_count % 2:
        raise ValueError("bit_count must be an even integer >= 100")
    rng = np.random.default_rng(seed)
    bits = generate_bits(bit_count, rng)
    rows = []
    for eb_n0_db in eb_n0_values_db:
        for name, order, modulate, demodulate in (
            ("BPSK", 1, modulate_bpsk, demodulate_bpsk),
            ("QPSK", 2, modulate_qpsk, demodulate_qpsk),
        ):
            symbols = modulate(bits)
            es_n0_db = eb_n0_db + 10.0 * np.log10(order)
            received = add_awgn(
                np.asarray(symbols, dtype=np.complex128), float(es_n0_db), rng
            )
            decoded = demodulate(received)
            errors = int(np.count_nonzero(decoded != bits))
            rows.append(
                {
                    "modulation": name,
                    "eb_n0_db": float(eb_n0_db),
                    "bit_count": bit_count,
                    "bit_errors": errors,
                    "measured_ber": bit_error_rate(bits, decoded),
                    "theoretical_ber": theoretical_bpsk_ber(float(eb_n0_db)),
                }
            )
    return pd.DataFrame(rows)
