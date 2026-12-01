import tempfile
import unittest
from pathlib import Path

from tinyml_sleep import (
    BurstGate,
    EnergyProfile,
    Packet,
    RollingQuantileForecaster,
    make_windows,
    model_cost,
    load_trace,
    pinball_loss,
    simulate,
)


class CoreTests(unittest.TestCase):
    def test_pinball_loss_penalizes_underprediction_more_for_lower_quantile(self):
        self.assertAlmostEqual(pinball_loss(10, 8, 0.1), 0.2)
        self.assertAlmostEqual(pinball_loss(8, 10, 0.1), 1.8)

    def test_rolling_quantile_uses_configured_history_window(self):
        forecaster = RollingQuantileForecaster(quantile=0.5, window=3)
        self.assertEqual(forecaster.predict([1, 2, 100, 4]), 4)

    def test_burst_gate_skips_inference_and_saves_mcu_energy(self):
        packets = [Packet(0), Packet(10), Packet(10.02), Packet(20.02), Packet(30.02)]
        result = simulate(
            packets,
            RollingQuantileForecaster(quantile=0.5),
            EnergyProfile(inference_j=0.1),
            BurstGate(threshold_s=0.1),
        )
        self.assertEqual(result.burst_skipped_count, 1)
        self.assertEqual(result.inference_count, 2)
        self.assertAlmostEqual(result.mcu_energy_j, 0.2)

    def test_early_arrival_counts_miss_and_buffering_delay(self):
        packets = [Packet(0), Packet(10), Packet(11)]

        class FixedForecaster:
            def predict(self, history):
                return 2.0

        result = simulate(
            packets,
            FixedForecaster(),
            EnergyProfile(idle_w=1, sleep_w=0.1, inference_j=0),
            BurstGate(0),
        )
        self.assertEqual(result.wakeup_miss_count, 1)
        self.assertEqual(result.scheduled_sleep_count, 1)
        self.assertEqual(result.wakeup_miss_rate, 0.5)
        self.assertEqual(result.p95_buffering_delay_s, 1.0)
        self.assertEqual(result.radio_energy_j, 10.2)

    def test_trace_loader_accepts_rx_bytes_alias(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.csv"
            path.write_text("timestamp,bytes\n0,12\n1.5,8\n", encoding="utf-8")
            self.assertEqual(load_trace(path), [Packet(0.0, 0, 12), Packet(1.5, 0, 8)])

    def test_trace_loader_rejects_non_monotonic_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.csv"
            path.write_text("timestamp\n1\n1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                load_trace(path)

    def test_tcn_cost_is_smaller_than_50_unit_lstm_baseline(self):
        baseline = model_cost("tcn", lookback=20, width=8)
        self.assertEqual(baseline.baseline_parameter_count, 10_451)
        self.assertEqual(baseline.baseline_macs_per_inference, 204_050)
        self.assertLess(baseline.parameter_count, baseline.baseline_parameter_count)
        self.assertGreater(baseline.mac_reduction, 0.84)

    def test_gru_cost_and_window_creation(self):
        cost = model_cost("gru", lookback=20, width=8)
        self.assertLess(cost.parameter_count, cost.baseline_parameter_count)
        windows, targets = make_windows([1.0, 2.0, 3.0, 4.0], lookback=2)
        self.assertEqual(windows, [[1.0, 2.0], [2.0, 3.0]])
        self.assertEqual(targets, [3.0, 4.0])

    def test_simulation_waits_for_model_lookback(self):
        class LookbackForecaster:
            lookback = 3

            def predict(self, history):
                return 1.0

        result = simulate(
            [Packet(0), Packet(1), Packet(2), Packet(3), Packet(4)],
            LookbackForecaster(),
            EnergyProfile(inference_j=0),
        )
        self.assertEqual(result.warmup_skipped_count, 2)
        self.assertEqual(result.inference_count, 1)

    def test_baseline_idle_energy_handles_airtime_crossing_gap(self):
        class NoSleepForecaster:
            def predict(self, history):
                return 0.0

        result = simulate(
            [Packet(0, rx_bytes=200_000), Packet(1), Packet(11)],
            NoSleepForecaster(),
            EnergyProfile(rx_w=3, idle_w=1, inference_j=0),
        )
        self.assertAlmostEqual(result.baseline_energy_j, 14.2)

    def test_baseline_serializes_queued_packet_airtime_independently(self):
        class NoSleepForecaster:
            def predict(self, history):
                return 0.0

        result = simulate(
            [
                Packet(0, rx_bytes=1_250_000),
                Packet(1, rx_bytes=1_250_000),
                Packet(15, rx_bytes=1_250_000),
            ],
            NoSleepForecaster(),
            EnergyProfile(rx_w=0.3, idle_w=1, inference_j=0),
        )
        self.assertAlmostEqual(result.baseline_energy_j, 9.0)


if __name__ == "__main__":
    unittest.main()
