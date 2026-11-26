"""Fixed, reliability-threshold, and ML-driven modulation policies."""

import math

import numpy as np
from scipy.special import erfc

from src.ai.dataset import FEATURE_COLUMNS
from src.ai.training import predict_success_probability


def required_eb_n0_db(payload_bits: int, target_packet_reliability: float) -> float:
    """Solve uncoded coherent BPSK/QPSK Eb/N0 for target AWGN packet success."""
    if payload_bits <= 0:
        raise ValueError("payload_bits must be positive")
    if not 0.0 < target_packet_reliability < 1.0:
        raise ValueError("target_packet_reliability must be between zero and one")

    def packet_reliability(eb_n0_db: float) -> float:
        eb_n0_linear = 10.0 ** (eb_n0_db / 10.0)
        bit_error = 0.5 * float(erfc(math.sqrt(eb_n0_linear)))
        return (1.0 - bit_error) ** payload_bits

    low, high = -20.0, 40.0
    for _ in range(80):
        middle = (low + high) / 2.0
        if packet_reliability(middle) < target_packet_reliability:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def rule_based_modulation(
    estimated_es_n0_db: float,
    payload_bits: int,
    target_packet_reliability: float = 0.90,
) -> str:
    """Choose the fastest modulation predicted to meet uncoded packet reliability.

    The channel observation is common symbol Es/N0. QPSK carries two bits at
    the same symbol energy, so its Eb/N0 is 3.0103 dB lower than BPSK.
    """
    threshold_eb_n0_db = required_eb_n0_db(
        payload_bits, target_packet_reliability
    )
    threshold_qpsk_es_n0_db = threshold_eb_n0_db + 10.0 * math.log10(2.0)
    return (
        "QPSK"
        if estimated_es_n0_db >= threshold_qpsk_es_n0_db
        else "BPSK"
    )


def ml_based_modulation(
    model: object,
    estimated_eb_n0_db: float,
    doppler_estimate_hz: float,
    drift_estimate_hz_s: float,
    tracking_confidence: float,
    frequency_residual_estimate_hz: float,
    history: dict[int, dict[str, float]],
    minimum_success_probability: float = 0.90,
) -> tuple[str, dict[str, float]]:
    """Select the fastest candidate meeting a predicted reliability constraint."""
    if not 0.0 < minimum_success_probability < 1.0:
        raise ValueError("minimum_success_probability must be between zero and one")
    predictions: dict[str, float] = {}
    for order, name in ((1, "BPSK"), (2, "QPSK")):
        state = history[order]
        features = {
            "snr_estimate_db": estimated_eb_n0_db,
            "modulation_order": float(order),
            "doppler_estimate_hz": doppler_estimate_hz,
            "drift_estimate_hz_s": drift_estimate_hz_s,
            "tracking_confidence": tracking_confidence,
            "frequency_residual_estimate_hz": frequency_residual_estimate_hz,
            "prior_ber": state["ber"],
            "prior_packet_success": state["success"],
        }
        if set(features) != set(FEATURE_COLUMNS):
            raise RuntimeError("adaptation feature schema no longer matches ML training")
        predictions[name] = predict_success_probability(model, features)
    eligible = [
        (name, probability)
        for name, probability in predictions.items()
        if probability >= minimum_success_probability
    ]
    if eligible:
        return max(eligible, key=lambda item: (item[0] == "QPSK", item[1]))[0], predictions
    expected_goodput = {
        "BPSK": predictions["BPSK"],
        "QPSK": 2.0 * predictions["QPSK"],
    }
    return max(expected_goodput, key=expected_goodput.get), predictions
