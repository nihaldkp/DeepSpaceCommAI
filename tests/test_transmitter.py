import numpy as np
import pytest

from src.transmitter.bits import generate_bits
from src.transmitter.modulation import (
    demodulate_bpsk,
    demodulate_qpsk,
    modulate_bpsk,
    modulate_qpsk,
)
from src.transmitter.packet import deframe_packet, frame_packet


PREAMBLE = np.array([1, 1, 0, 1, 0, 0, 1, 0], dtype=np.uint8)


@pytest.mark.parametrize(
    ("modulate", "demodulate"),
    [(modulate_bpsk, demodulate_bpsk), (modulate_qpsk, demodulate_qpsk)],
)
def test_noise_free_modulation_round_trip(modulate, demodulate):
    bits = np.array([0, 1, 1, 0, 1, 1, 0, 0], dtype=np.uint8)
    np.testing.assert_array_equal(demodulate(modulate(bits)), bits)


def test_packet_round_trip_and_preamble_validation():
    payload = np.array([0, 1, 1, 0], dtype=np.uint8)
    frame = frame_packet(payload, PREAMBLE)
    np.testing.assert_array_equal(deframe_packet(frame, PREAMBLE), payload)
    with pytest.raises(ValueError, match="preamble"):
        deframe_packet(frame, PREAMBLE[::-1])


def test_qpsk_rejects_odd_bit_count():
    with pytest.raises(ValueError, match="even"):
        modulate_qpsk(np.array([1, 0, 1], dtype=np.uint8))


def test_bit_generator_is_reproducible():
    first = generate_bits(128, np.random.default_rng(7))
    second = generate_bits(128, np.random.default_rng(7))
    np.testing.assert_array_equal(first, second)
