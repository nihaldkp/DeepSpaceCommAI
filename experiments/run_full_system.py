"""Run link-budget-backed packets and a closed-loop ML feedback experiment."""

from pathlib import Path

import pandas as pd

from src.ai.dataset import create_simulation_dataset
from src.ai.training import evaluate_channel_models
from src.channel.link_budget import LinkParameters, calculate_link_budget
from src.receiver.pipeline import run_end_to_end
from src.simulation.closed_loop import run_closed_loop_simulation
from src.utils.config import load_simulation_config
from src.utils.data_sources import (
    create_simulated_experiment_run,
    persist_simulated_frame,
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output = create_simulated_experiment_run(
        "full-system",
        root=root,
        metadata={"packet_seed_start": 2040, "source": "simulation"},
    )
    config = load_simulation_config()
    link_parameters = LinkParameters(**config["link"])
    link = calculate_link_budget(link_parameters)
    rows = []
    packet_number = 0
    for modulation in ("BPSK", "QPSK"):
        for eb_n0_db in (0.0, 4.0, 8.0, 12.0):
            for repetition in range(8):
                result = run_end_to_end(
                    payload_bits=128,
                    modulation=modulation,
                    eb_n0_db=eb_n0_db,
                    doppler_offset_hz=12.0,
                    seed=2040 + packet_number,
                )
                rows.append(
                    {
                        "packet": packet_number,
                        "modulation": modulation,
                        "eb_n0_db": eb_n0_db,
                        "acquired": result.acquisition.detected,
                        "frequency_estimate_hz": result.frequency_estimate_hz,
                        "ber": result.ber,
                        "packet_success": result.packet_success,
                        "tracking_lock_fraction": (
                            float(result.tracking.locked.mean())
                            if result.tracking is not None
                            else 0.0
                        ),
                    }
                )
                packet_number += 1
    packet_results = pd.DataFrame(rows)
    packet_results.to_csv(output / "full_system_packet_results.csv", index=False)
    dataset = create_simulation_dataset(seed=2028, packets_per_scenario=40)
    evaluation = evaluate_channel_models(dataset, seed=2029)
    random_forest = next(
        item.model
        for item in evaluation.evaluations
        if item.name == "Random forest"
    )
    closed_loop = run_closed_loop_simulation(
        random_forest,
        policy="ml",
        eb_n0_levels_db=(2.0, 6.0, 12.0),
        packets_per_level=4,
        payload_bits=64,
        seed=2041,
    )
    closed_loop.to_csv(output / "closed_loop_feedback.csv", index=False)
    persist_simulated_frame(
        dataset,
        category="datasets",
        name="channel-quality-simulation",
        root=root,
        metadata={"seed": 2028, "packets_per_scenario": 40},
    )

    budget_packet = run_end_to_end(
        payload_bits=128,
        modulation="BPSK",
        link_parameters=link_parameters,
        doppler_offset_hz=12.0,
        seed=2042,
    )
    print(
        f"Link budget: FSPL={link.free_space_path_loss_db:.3f} dB, "
        f"received={link.received_power_dbw:.3f} dBW, "
        f"Eb/N0={link.eb_n0_db:.3f} dB."
    )
    print("Packet results:")
    print(
        packet_results.groupby(["modulation", "eb_n0_db"], as_index=False)
        .agg(
            acquisition_probability=("acquired", "mean"),
            ber=("ber", "mean"),
            packet_success_probability=("packet_success", "mean"),
        )
        .to_string(index=False)
    )
    print(
        f"Link-budget-backed packet: acquired={budget_packet.acquisition.detected}, "
        f"Eb/N0={budget_packet.eb_n0_db:.3f} dB, "
        f"BER={budget_packet.ber}, success={budget_packet.packet_success}."
    )
    print("Closed-loop feedback:")
    print(closed_loop.to_string(index=False))
    print(f"Saved full-system experiments under {output}")


if __name__ == "__main__":
    main()
