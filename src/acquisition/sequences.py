"""Known synchronization sequences with explicit sequence properties."""

import numpy as np
from numpy.typing import NDArray


def maximum_length_sequence(order: int = 5) -> NDArray[np.int8]:
    """Generate an m-sequence for primitive polynomials of orders 2 through 8.

    The returned sequence uses the recurrence ``a[n+order] = a[n] XOR
    a[n+order-tap]`` for the listed primitive-polynomial tap offsets.
    """
    taps_by_order = {
        2: (1,),
        3: (1,),
        4: (1,),
        5: (2,),
        6: (1,),
        7: (1,),
        8: (2, 3, 4),
    }
    if order not in taps_by_order:
        raise ValueError("supported m-sequence orders are 2 through 8")
    state = [1] * order
    sequence = []
    for index in range(2**order - 1):
        sequence.append(state[index])
        feedback = state[index]
        for tap in taps_by_order[order]:
            feedback ^= state[index + tap]
        state.append(feedback)
    return np.asarray(sequence, dtype=np.int8)


def bipolar_m_sequence(order: int = 5) -> NDArray[np.float64]:
    """Return the m-sequence in antipodal (+1/-1) form."""
    return 1.0 - 2.0 * maximum_length_sequence(order)


def periodic_autocorrelation(sequence: NDArray[np.generic]) -> NDArray[np.float64]:
    """Return unnormalized periodic autocorrelation for each cyclic shift."""
    values = np.asarray(sequence)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("sequence must be a non-empty finite vector")
    return np.asarray(
        [np.vdot(values, np.roll(values, shift)).real for shift in range(values.size)],
        dtype=np.float64,
    )
