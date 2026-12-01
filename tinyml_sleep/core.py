"""Trace-driven evaluation primitives for quantile-based Wi-Fi sleep scheduling."""

from __future__ import annotations

import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, Sequence


class Forecaster(Protocol):
    def predict(self, history: Sequence[float]) -> float: ...


@dataclass(frozen=True)
class Packet:
    timestamp: float
    tx_bytes: int = 0
    rx_bytes: int = 0


@dataclass(frozen=True)
class EnergyProfile:
    """Power and airtime assumptions; energy is reported in joules."""

    tx_w: float = 0.400
    rx_w: float = 0.300
    idle_w: float = 0.050
    sleep_w: float = 0.001
    inference_j: float = 0.001
    tx_bps: float = 1_000_000.0
    rx_bps: float = 1_000_000.0

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative number")
        if self.tx_bps == 0 or self.rx_bps == 0:
            raise ValueError("tx_bps and rx_bps must be greater than zero")


@dataclass(frozen=True)
class BurstGate:
    """Skip model inference when the most recently observed IAT is too short."""

    threshold_s: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.threshold_s) or self.threshold_s < 0:
            raise ValueError("threshold_s must be a finite non-negative number")

    def is_burst(self, iat_s: float) -> bool:
        return iat_s < self.threshold_s


@dataclass(frozen=True)
class SimulationResult:
    packet_count: int
    inference_count: int
    warmup_skipped_count: int
    burst_skipped_count: int
    scheduled_sleep_count: int
    wakeup_miss_count: int
    wakeup_miss_rate: float
    p95_buffering_delay_s: float
    baseline_energy_j: float
    radio_energy_j: float
    mcu_energy_j: float
    optimized_energy_j: float
    net_energy_savings_j: float
    net_energy_savings_fraction: float


class RollingQuantileForecaster:
    """Dependency-free quantile baseline that can be replaced by a model adapter."""

    def __init__(self, quantile: float = 0.1, window: int = 64):
        if not 0 < quantile < 1:
            raise ValueError("quantile must be between zero and one")
        if window < 1:
            raise ValueError("window must be at least one")
        self.quantile = quantile
        self.window = window

    def predict(self, history: Sequence[float]) -> float:
        if not history:
            raise ValueError("at least one observed inter-arrival time is required")
        values = sorted(history[-self.window :])
        position = self.quantile * (len(values) - 1)
        lower = math.floor(position)
        upper = math.ceil(position)
        fraction = position - lower
        return values[lower] * (1 - fraction) + values[upper] * fraction


def pinball_loss(actual: float, predicted: float, quantile: float) -> float:
    """Asymmetric quantile loss for one target and one forecast."""
    if not math.isfinite(actual) or not math.isfinite(predicted):
        raise ValueError("actual and predicted must be finite")
    if not 0 < quantile < 1:
        raise ValueError("quantile must be between zero and one")
    error = actual - predicted
    return max(quantile * error, (quantile - 1) * error)


def load_trace(path: str | Path) -> list[Packet]:
    """Read CSV columns timestamp and optional tx_bytes/rx_bytes (or bytes as Rx)."""
    packets: list[Packet] = []
    with Path(path).open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or "timestamp" not in reader.fieldnames:
            raise ValueError("trace CSV must contain a timestamp column")
        for row_number, row in enumerate(reader, start=2):
            try:
                timestamp = float(row["timestamp"])
                rx_bytes = int(row.get("rx_bytes") or row.get("bytes") or 0)
                tx_bytes = int(row.get("tx_bytes") or 0)
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid packet values on CSV row {row_number}") from error
            if not math.isfinite(timestamp) or tx_bytes < 0 or rx_bytes < 0:
                raise ValueError(f"invalid packet values on CSV row {row_number}")
            if packets and timestamp <= packets[-1].timestamp:
                raise ValueError("packet timestamps must be strictly increasing")
            packets.append(Packet(timestamp, tx_bytes, rx_bytes))
    if not packets:
        raise ValueError("trace CSV contains no packets")
    return packets


def _percentile_95(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def simulate(
    packets: Sequence[Packet],
    forecaster: Forecaster,
    profile: EnergyProfile = EnergyProfile(),
    burst_gate: BurstGate = BurstGate(0.0),
) -> SimulationResult:
    """Evaluate sequential IAT forecasts and radio/MCU energy on a packet trace.

    Packets arriving while asleep are buffered until the planned wake time and
    then serviced as a batch. Their time in the buffer is included in the delay
    metric, and the radio remains in its sleep state until that wake time.
    """
    if not packets:
        raise ValueError("at least one packet is required")
    for packet in packets:
        if (
            not math.isfinite(packet.timestamp)
            or packet.tx_bytes < 0
            or packet.rx_bytes < 0
        ):
            raise ValueError("packet timestamps and byte counts must be valid")
    for previous, current in zip(packets, packets[1:]):
        if current.timestamp <= previous.timestamp:
            raise ValueError("packet timestamps must be strictly increasing")

    airtimes = [
        packet.tx_bytes * 8 / profile.tx_bps + packet.rx_bytes * 8 / profile.rx_bps
        for packet in packets
    ]
    tx_energy = sum(
        packet.tx_bytes * 8 / profile.tx_bps * profile.tx_w for packet in packets
    )
    rx_energy = sum(
        packet.rx_bytes * 8 / profile.rx_bps * profile.rx_w for packet in packets
    )
    history: list[float] = []
    sleep_seconds = 0.0
    idle_seconds = 0.0
    inference_count = 0
    warmup_skipped_count = 0
    burst_skipped_count = 0
    scheduled_sleep_count = 0
    wakeup_miss_count = 0
    buffering_delays: list[float] = []
    processed_through = -1
    batch_start = 0
    batch_end = 0
    service_time = packets[0].timestamp

    while True:
        for packet_index in range(processed_through + 1, batch_end + 1):
            if packet_index:
                history.append(
                    packets[packet_index].timestamp - packets[packet_index - 1].timestamp
                )
        service_time = max(service_time, packets[batch_start].timestamp)
        service_end = service_time + sum(airtimes[batch_start : batch_end + 1])
        processed_through = batch_end
        if batch_end == len(packets) - 1:
            break

        forecast = 0.0
        if history:
            required_history = getattr(forecaster, "lookback", 1)
            if len(history) < required_history:
                warmup_skipped_count += 1
            elif burst_gate.is_burst(history[-1]):
                burst_skipped_count += 1
            else:
                forecast = forecaster.predict(history)
                if not math.isfinite(forecast) or forecast < 0:
                    raise ValueError("forecaster must return a finite non-negative duration")
                inference_count += 1

        wake_time = max(service_end, packets[batch_end].timestamp + forecast)
        next_arrival = packets[batch_end + 1].timestamp
        if wake_time > service_end:
            scheduled_sleep_count += 1
            sleep_seconds += wake_time - service_end
            if next_arrival < wake_time:
                batch_start = batch_end + 1
                batch_end = batch_start
                while (
                    batch_end + 1 < len(packets)
                    and packets[batch_end + 1].timestamp < wake_time
                ):
                    batch_end += 1
                wakeup_miss_count += batch_end - batch_start + 1
                buffering_delays.extend(
                    wake_time - packets[index].timestamp
                    for index in range(batch_start, batch_end + 1)
                )
                service_time = wake_time
            else:
                idle_seconds += next_arrival - wake_time
                batch_start = batch_end + 1
                batch_end = batch_start
                service_time = next_arrival
        elif next_arrival < service_end:
            batch_start = batch_end + 1
            batch_end = batch_start
            while (
                batch_end + 1 < len(packets)
                and packets[batch_end + 1].timestamp < service_end
            ):
                batch_end += 1
            buffering_delays.extend(
                service_end - packets[index].timestamp
                for index in range(batch_start, batch_end + 1)
            )
            service_time = service_end
        else:
            idle_seconds += next_arrival - service_end
            batch_start = batch_end + 1
            batch_end = batch_start
            service_time = next_arrival

    radio_energy = (
        tx_energy
        + rx_energy
        + idle_seconds * profile.idle_w
        + sleep_seconds * profile.sleep_w
    )
    mcu_energy = inference_count * profile.inference_j
    optimized_energy = radio_energy + mcu_energy
    baseline_service_end = packets[0].timestamp
    baseline_idle_seconds = 0.0
    for packet, airtime in zip(packets, airtimes):
        service_start = max(packet.timestamp, baseline_service_end)
        baseline_idle_seconds += service_start - baseline_service_end
        baseline_service_end = service_start + airtime
    baseline_energy = tx_energy + rx_energy + baseline_idle_seconds * profile.idle_w
    savings = baseline_energy - optimized_energy
    return SimulationResult(
        packet_count=len(packets),
        inference_count=inference_count,
        warmup_skipped_count=warmup_skipped_count,
        burst_skipped_count=burst_skipped_count,
        scheduled_sleep_count=scheduled_sleep_count,
        wakeup_miss_count=wakeup_miss_count,
        wakeup_miss_rate=(
            wakeup_miss_count / (len(packets) - 1) if len(packets) > 1 else 0.0
        ),
        p95_buffering_delay_s=_percentile_95(buffering_delays),
        baseline_energy_j=baseline_energy,
        radio_energy_j=radio_energy,
        mcu_energy_j=mcu_energy,
        optimized_energy_j=optimized_energy,
        net_energy_savings_j=savings,
        net_energy_savings_fraction=(savings / baseline_energy if baseline_energy else 0.0),
    )
