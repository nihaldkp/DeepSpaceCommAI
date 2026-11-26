import math

import pytest

from src.channel.link_budget import (
    BOLTZMANN_J_K,
    SPEED_OF_LIGHT_M_S,
    LinkParameters,
    calculate_link_budget,
    doppler_drift_hz_s,
    doppler_shift_hz,
    free_space_path_loss_db,
)


def test_free_space_path_loss_and_doppler_analytical_values():
    frequency_hz = SPEED_OF_LIGHT_M_S
    assert free_space_path_loss_db(1.0, frequency_hz) == pytest.approx(
        20.0 * math.log10(4.0 * math.pi)
    )
    assert doppler_shift_hz(frequency_hz, 1000.0) == pytest.approx(-1000.0)
    assert doppler_drift_hz_s(frequency_hz, 2.0) == pytest.approx(-2.0)


def test_link_budget_matches_thermal_noise_and_eb_n0_identity():
    parameters = LinkParameters(
        distance_m=1e9,
        carrier_frequency_hz=8.4e9,
        transmit_power_w=20.0,
        transmit_gain_dbi=45.0,
        receive_gain_dbi=60.0,
        system_noise_temperature_k=25.0,
        noise_bandwidth_hz=20_000.0,
        data_rate_bps=1_000.0,
    )
    result = calculate_link_budget(parameters)
    assert result.noise_power_w == pytest.approx(
        BOLTZMANN_J_K * 25.0 * 20_000.0
    )
    assert result.eb_n0_db == pytest.approx(result.snr_db + 10.0 * math.log10(20.0))


def test_link_budget_rejects_nonphysical_inputs():
    with pytest.raises(ValueError):
        LinkParameters(0, 1, 1, 0, 0, 1, 1, 1)
