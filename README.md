# tinymlsleepschedule
Net-Energy-Positive TinyML Sleep Scheduling for IEEE 802.11 IoT Devices via Asymmetric Quantile Forecasting and Burst Gating

This repository contains a trace-driven evaluation core for quantile-based Wi-Fi
station sleep scheduling. It reports radio energy (Tx, Rx, Idle, and Sleep),
MCU inference energy, net energy savings, wake-up miss rate, and the 95th
percentile buffering delay. The implementation uses only the Python standard
library.

## Run an evaluation

Use a CSV file with strictly increasing `timestamp` values in seconds. Packet
airtime can be provided with `tx_bytes` and `rx_bytes`; a `bytes` column is
accepted as an alias for `rx_bytes`.

```csv
timestamp,tx_bytes,rx_bytes
0.0,0,120
1.5,20,120
5.0,0,120
```

Run the built-in rolling empirical-quantile baseline:

```sh
python -m tinyml_sleep.cli path/to/trace.csv --quantile 0.1 --burst-threshold 0.05
```

The output is JSON and includes the energy and latency metrics listed above.
Try several quantile and burst-threshold values to measure their Pareto
trade-off. The default profile and inference energy are illustrative; pass
different `EnergyProfile` values from Python for the radio/MCU being evaluated.
Do not treat example profile values as hardware measurements.
Wake-up miss rate is the fraction of post-initial packets buffered by sleep;
the p95 buffering delay includes time waiting for the scheduled wake.

## Python API

`simulate(packets, forecaster, profile, burst_gate)` accepts any object
implementing `predict(history) -> seconds`, so a trained TCN or GRU quantile
model can be connected without changing the trace evaluator. The included
`RollingQuantileForecaster` is a dependency-free baseline, not a neural model.
`pinball_loss(actual, predicted, quantile)` provides the asymmetric quantile
objective for training or evaluating model forecasts. The burst gate skips
inference when the most recently observed IAT is below its configured
threshold; no additional guard interval is added to the predicted sleep time.

The optional TensorFlow helpers build a small causal 1D-TCN or GRU with a
pinball-loss output head, estimate their MAC/parameter counts against a
50-unit LSTM baseline, convert trained Keras weights to full-integer INT8
TFLite, and provide a C-array header for TensorFlow Lite Micro integration.
Install TensorFlow to use those helpers:

```sh
python -m pip install tensorflow==2.20.0
```

`make_windows` prepares supervised next-IAT sequences. Train a model with
`build_quantile_model(...)` and `model.fit(...)`, calibrate conversion with
representative windows from the training data, then use `export_int8_tflite`
and `write_tflm_header`. `TFLiteForecaster` adapts the resulting int8 model to
the simulator. The small-footprint architecture and export path are provided;
no pretrained model or trace-specific training run is included.

```python
import numpy as np
from tinyml_sleep import build_quantile_model, make_windows

windows, targets = make_windows(inter_arrival_times, lookback=20)
x = np.asarray(windows, dtype=np.float32)[..., np.newaxis]
y = np.asarray(targets, dtype=np.float32)[:, np.newaxis]
model = build_quantile_model("tcn", lookback=20, quantile=0.1)
model.fit(x, y, epochs=20, validation_split=0.2)
```

## Scope and reproducibility

No IoT-23 packet traces, trained model weights, hardware energy measurements,
or NS-3 scenarios are included in this repository. Consequently, this code
does not claim to reproduce results on Philips Hue, Amazon Echo, Somfy Door
Lock, or to provide INT8/TensorFlow Lite Micro model artifacts. Those inputs
must be supplied before model training, hardware calibration, or comparative
paper results can be reproduced. Trace and energy assumptions should be
recorded alongside any reported result.

Run the focused tests with:

```sh
python -m unittest discover -s tests -v
```
