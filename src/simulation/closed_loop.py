"""One-packet-feedback AI/rule adaptive link using the integrated receiver."""

import numpy as np
import pandas as pd

from src.adaptation.policies import ml_based_modulation, rule_based_modulation
from src.receiver.pipeline import run_end_to_end


def run_closed_loop_simulation(
    model: object,
    policy: str = "ml",
    eb_n0_levels_db: tuple[float, ...] = (2.0, 6.0, 12.0),
    packets_per_level: int = 4,
    payload_bits: int = 128,
    seed: int = 2032,
    symbol_rate_hz: float = 1000.0,
) -> pd.DataFrame:
    """Use prior packet telemetry to select modulation for the next packet."""
    if policy not in ("ml", "rule"):
        raise ValueError("policy must be 'ml' or 'rule'")
    if packets_per_level <= 0 or not eb_n0_levels_db:
        raise ValueError("at least one packet per level is required")
    rng = np.random.default_rng(seed)
    current_estimate_db = eb_n0_levels_db[0]
    current_doppler_estimate_hz = 0.0
    current_drift_estimate_hz_s = 0.0
    current_tracking_confidence = 0.0
    current_frequency_residual_hz = 1.0
    history = {
        order: {"ber": 0.5, "success": 0.0, "count": 0}
        for order in (1, 2)
    }
    records = []
    packet_number = 0
    for level_index, true_eb_n0_db in enumerate(eb_n0_levels_db):
        for _ in range(packets_per_level):
            if policy == "rule":
                modulation = rule_based_modulation(
                    current_estimate_db, payload_bits, 0.90
                )
                probabilities = {}
            elif packet_number == 0:
                modulation = "BPSK"
                probabilities = {}
            else:
                modulation, probabilities = ml_based_modulation(
                    model,
                    current_estimate_db,
                    doppler_estimate_hz=current_doppler_estimate_hz,
                    drift_estimate_hz_s=current_drift_estimate_hz_s,
                    tracking_confidence=current_tracking_confidence,
                    frequency_residual_estimate_hz=current_frequency_residual_hz,
                    history=history,
                    minimum_success_probability=0.90,
                )

            result = run_end_to_end(
                payload_bits=payload_bits,
                modulation=modulation,
                eb_n0_db=true_eb_n0_db,
                doppler_offset_hz=12.0,
                seed=seed + packet_number,
                symbol_rate_hz=symbol_rate_hz,
            )
            observed_ber = 1.0 if result.ber is None else result.ber
            observed_success = int(result.packet_success)
            order = 1 if modulation == "BPSK" else 2
            state = history[order]
            state["ber"] = (
                state["ber"] * state["count"] + observed_ber
            ) / (state["count"] + 1)
            state["success"] = (
                state["success"] * state["count"] + observed_success
            ) / (state["count"] + 1)
            state["count"] += 1
            records.append(
                {
                    "packet": packet_number,
                    "channel_level": level_index,
                    "true_eb_n0_db": true_eb_n0_db,
                    "feedback_eb_n0_db": current_estimate_db,
                    "feedback_doppler_estimate_hz": current_doppler_estimate_hz,
                    "feedback_tracking_confidence": current_tracking_confidence,
                    "modulation": modulation,
                    "acquired": result.acquisition.detected,
                    "estimated_doppler_hz": result.frequency_estimate_hz,
                    "tracking_lock_fraction": (
                        float(np.mean(result.tracking.locked))
                        if result.tracking is not None
                        else 0.0
                    ),
                    "packet_success": observed_success,
                    "ber": observed_ber,
                    "predicted_p_bpsk": probabilities.get("BPSK", np.nan),
                    "predicted_p_qpsk": probabilities.get("QPSK", np.nan),
                }
            )
            current_estimate_db = float(true_eb_n0_db + rng.normal(0.0, 0.7))
            if result.frequency_estimate_hz is not None:
                frequency_change = (
                    result.frequency_estimate_hz - current_doppler_estimate_hz
                )
                current_drift_estimate_hz_s = frequency_change / (
                    (payload_bits + 32) / symbol_rate_hz
                )
                current_doppler_estimate_hz = result.frequency_estimate_hz
            if result.tracking is not None:
                current_tracking_confidence = float(np.mean(result.tracking.locked))
                current_frequency_residual_hz = float(
                    np.mean(np.abs(result.tracking.frequency_hz[-32:]))
                )
            packet_number += 1
    return pd.DataFrame(records)
