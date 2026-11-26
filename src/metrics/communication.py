"""Bit, symbol, packet, and delivered-throughput measurements."""

import numpy as np
from numpy.typing import NDArray


def _paired_bits(
    transmitted: NDArray[np.integer], received: NDArray[np.integer]
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    tx = np.asarray(transmitted)
    rx = np.asarray(received)
    if tx.ndim != 1 or rx.ndim != 1 or tx.size != rx.size:
        raise ValueError("transmitted and received bits must be equal-length vectors")
    if not np.isin(tx, (0, 1)).all() or not np.isin(rx, (0, 1)).all():
        raise ValueError("transmitted and received values must be binary")
    return tx.astype(np.uint8, copy=False), rx.astype(np.uint8, copy=False)


def bit_error_rate(transmitted: NDArray[np.integer], received: NDArray[np.integer]) -> float:
    """Return bit errors divided by the number of transmitted bits."""
    tx, rx = _paired_bits(transmitted, received)
    if tx.size == 0:
        raise ValueError("bit arrays must not be empty")
    return float(np.count_nonzero(tx != rx) / tx.size)


def symbol_error_rate(
    transmitted: NDArray[np.integer],
    received: NDArray[np.integer],
    bits_per_symbol: int,
) -> float:
    """Return the fraction of symbols containing one or more bit errors."""
    tx, rx = _paired_bits(transmitted, received)
    if bits_per_symbol <= 0 or tx.size == 0 or tx.size % bits_per_symbol:
        raise ValueError("bit length must be a positive multiple of bits_per_symbol")
    tx_symbols = tx.reshape(-1, bits_per_symbol)
    rx_symbols = rx.reshape(-1, bits_per_symbol)
    return float(np.mean(np.any(tx_symbols != rx_symbols, axis=1)))


def packet_error_rate(
    transmitted_packets: NDArray[np.integer],
    received_packets: NDArray[np.integer],
) -> float:
    """Return the fraction of packets with at least one bit error.

    Inputs are binary matrices with one packet per row.
    """
    tx = np.asarray(transmitted_packets)
    rx = np.asarray(received_packets)
    if tx.ndim != 2 or rx.shape != tx.shape or tx.shape[0] == 0 or tx.shape[1] == 0:
        raise ValueError("packet arrays must be non-empty, equal-shape binary matrices")
    if not np.isin(tx, (0, 1)).all() or not np.isin(rx, (0, 1)).all():
        raise ValueError("packet values must be binary")
    return float(np.mean(np.any(tx != rx, axis=1)))


def throughput_bps(
    payload_bits_per_packet: int,
    successful_packets: int,
    total_packets: int,
    packet_duration_s: float,
) -> float:
    """Calculate delivered payload throughput over the simulated packet interval."""
    if payload_bits_per_packet <= 0 or total_packets <= 0:
        raise ValueError("payload_bits_per_packet and total_packets must be positive")
    if not 0 <= successful_packets <= total_packets:
        raise ValueError("successful_packets must be between zero and total_packets")
    if not np.isfinite(packet_duration_s) or packet_duration_s <= 0:
        raise ValueError("packet_duration_s must be finite and positive")
    return float(
        successful_packets * payload_bits_per_packet / (total_packets * packet_duration_s)
    )
