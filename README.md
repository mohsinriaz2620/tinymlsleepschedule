# TinyML Sleep Scheduling for IEEE 802.11 IoT Devices

**Venture 1: pinball-loss idle-time forecasting, inference-aware energy accounting and ns-3 validation**

Battery-powered Wi-Fi IoT stations waste energy listening to an idle channel between bursty packet arrivals. This project asks whether a small, quantized neural predictor can decide when a station may sleep, **without changing the 802.11 MAC**, and whether the energy it saves is still positive after the energy spent on inference is charged.

The work is a research evaluation, run in Google Colab on three real IoT devices from IoT-23 and validated in ns-3.40. The results are mixed, and this README reports them as they are.

> **Status:** research code, notebook-based, one training seed per configuration. See [Limitations](#limitations) before reusing any number.

## Contents

- [Key results](#key-results)
- [System architecture](#system-architecture)
- [Repository layout](#repository-layout)
- [Data](#data)
- [Reproducing the results](#reproducing-the-results)
- [Models](#models)
- [Energy model](#energy-model)
- [ns-3 validation](#ns-3-validation)
- [Limitations](#limitations)
- [Citation and acknowledgements](#citation-and-acknowledgements)

## Key results

Energy saved against an always-awake station, on the held-out test slice of each device, radio profile `ax_iot`, inference energy included. Configurations were chosen on the first half of the test slice under a low-delay budget.

| Device | Selected configuration | Savings (Python replay) | Savings (ns-3) | Mean / p99 delay | Idealized PSM |
|---|---|---|---|---|---|
| Somfy door lock | TCN, pinball q05, alpha 1.0, cap 10 s | 29.2% | 29.2% | 2.9 ms / 5 ms | 93.4% saved, p99 98 ms |
| Philips Hue | TCN, pinball q10, alpha 0.5, cap 10 s | 11.9% | 11.9% | 7.5 ms / 46 ms | 95.4% saved, p99 99 ms |
| Amazon Echo | constant rule, wait 2 s, tau 0.10 (no model) | 5.6% | 5.5% | 8.7 ms / 98 ms | 95.6% saved, p99 99 ms |

What the experiments support:

- **Net-positive against always-awake.** The selected schedules save energy even after charging inference energy. ns-3 reproduces the Python numbers to within 0.1 percentage points, and all packets were delivered in every run.
- **Pinball loss beats MSE, even after recalibrating MSE.** At matched p99 delay, pinball predictors save about 4-5 points more than MSE predictions rescaled by a global factor on Hue, and 16-27 points more on Somfy. Echo shows no benefit.
- **Inference cost decides the outcome on very efficient radios.** On the ultra-low-power profile, a 5 mJ LSTM is net-negative (Hue -23.9%, Somfy -168.9%, Echo -56.5%). The same predictions at 0.2 mJ per inference give +17.2%, +15.1% and -2.3%.
- **Beacon-based PSM wins on energy in this evaluation.** In an idealized PSM model (placeholder constants), PSM saves 93-96%. It would need to stay awake 71-96 ms of every 102.4 ms beacon to fall to the learned schedulers' savings. The learned schedulers' niche is lower tail delay on Somfy (p99 about 17 ms on the held-out half against PSM's roughly 96 ms), at about a third of PSM's savings. On Hue PSM is better on both axes.
- **Dense traffic defeats the predictors.** On Echo the networks save about 0%, while a constant wait-then-sleep rule saves 5-6%.

## System architecture

![System architecture](docs/architecture.png)

- **A. Offline pipeline (Colab):** PCAP, device-IP filtered inter-arrival times (IATs), log10 and min-max scaling fitted on the training split, windows of 20 IATs, time-based split, training of four architectures under MSE and pinball loss, INT8 conversion, test-slice predictions.
- **B. Evaluation:** a trace-replay simulator with access-point buffering and three radio profiles, a sweep of 111 configurations with selection on half A and reporting on half B, schedule export, and an ns-3 replay.
- **C. Station-side scheduler (specified, evaluated in simulation only):** an IAT history, a hang gate, an INT8 TCN that predicts a lower quantile of the next IAT, a sleep controller and the radio state machine.

The sleep controller, in short:

```
on each received packet at time t:
    wait T_hang (no inference); if the next packet arrives, continue
    q <- model(scaled history of the last 20 IATs)      # lower quantile of the next IAT
    s <- min(max(alpha * (q - T_hang), floor), cap)
    if s > T_be:  sleep for s                           # T_be = e_MCU / (P_idle - P_sleep)
on wake: the AP delivers the frames it buffered
```

The full pseudocode for training, the scheduler, replay, selection and the ns-3 run is in the architecture document under `docs/`.

## Repository layout

```
.
├── README.md
├── docs/            architecture and algorithm document, architecture diagram, plan report
├── notebooks/       Colab notebook(s) with the code and the printed results
├── data/            preprocessed windows (*.npz) and packet timestamps (*_ts.npy)
├── models/          INT8 TFLite models
├── out/
│   ├── preds.pkl            test predictions of the 48 trained models
│   ├── sweep_replay.csv     all 111 configurations x devices x radio profiles x test halves
│   ├── pareto_replay.png    energy against p99 delay
│   ├── baseline_convergence.png
│   └── ns3/                 schedules, traces and ns3_validation_strict.csv
└── somfy-replay.cc  ns-3.40 scenario (used for all three devices)
```

The ablation, fairness test and PSM sensitivity results exist only as printed notebook output, so keep the notebook outputs with the code.

Some older files are superseded and can be ignored: `out/sweep.csv`, `out/pareto.png`, and the `*_selected.csv`, `*_trace.csv` and `*_v2.csv` files in `out/ns3/`.

## Data

The raw captures are public and are not included. They come from the IoT-23 v2 benign captures (Stratosphere Laboratory, CTU Prague): <https://www.stratosphereips.org/datasets-iot23>. Check the dataset's own terms before redistributing any capture.

Base URL: `https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset-v2`

| Device | Capture (path under the base URL) | Host IP | Packets (device) | Split | Windows train / val / test |
|---|---|---|---|---|---|
| Philips Hue | `CTU-Honeypot-Capture-4-1/pcap/2018-10-25-14-06-32-192.168.1.132.pcap` | 192.168.1.132 | 21,664 over 21.9 h | 70/15/15 by packet count | 15,144 / 3,229 / 3,230 |
| Amazon Echo | `CTU-Honeypot-Capture-5-1/pcap/2018-09-21-11-40-22-192.168.2.3.pcap` | 192.168.2.3 | 394,010 of 398,312 | 70/15/15 by elapsed time, first 5 min trimmed | 25,282 / 2,612 / 996 |
| Somfy door lock | `CTU-Honeypot-Capture-7-2/pcap/2019-07-03-16-41-09-192.168.1.158.pcap` | 192.168.1.158 | 110,624 of 119,638 over 24 h | 70/15/15 by elapsed time | 77,391 / 16,502 / 16,670 (trained on 60,000) |

Two deviations from the original plan:

- **Somfy uses capture 7-2, not 7-1.** None of 7-1's packets involved the lock's own IP; it consisted mostly of unrelated internet traffic aimed at a honeypot address.
- **Echo's first 5 minutes are dropped.** About 92% of its device packets fall in a startup burst in the first 3 minutes, which would otherwise put almost all training data in one dense regime.

Packets are kept when the device IP is the IPv4 source or destination.

## Reproducing the results

The code is organized as Colab notebook cells, run in this order. Mount Google Drive and keep everything in one folder (the results above used `MyDrive/venture1/` with `pcaps/`, `data/`, `models/`, `out/`).

1. **Setup.** Install `dpkt`. TensorFlow, NumPy, pandas and matplotlib come with Colab. A CPU runtime is enough.
2. **Download the three PCAPs** into `pcaps/hue`, `pcaps/echo` and `pcaps/somfy` using the table above.
3. **Preprocess each device.** Extract IATs, apply `log10(IAT + 1e-6)`, fit the min-max scaler on the training split only, build windows of 20, split chronologically. Check the printed packet counts against the table.
4. **Train** four architectures with four losses per device (48 runs), checkpointing after every run to `out/preds.pkl`. Observed on a Colab CPU: about 3 minutes per LSTM run on Hue, 33-94 s per run on Echo, 75-207 s per run on Somfy.
5. **Check calibration.** The fraction of actual IATs below a pinball model's prediction should land near its tau. Plot the baseline LSTM convergence.
6. **Convert to INT8** and record model sizes.
7. **Run the replay sweep.** This writes `out/sweep_replay.csv`, `out/pareto_replay.png` and the schedule and trace CSVs for ns-3.
8. **Run the ablations** (inference cost, MSE against pinball, rescaled-MSE fairness test, PSM sensitivity).
9. **Validate in ns-3** (next section).

Training is seeded (`numpy` and `tensorflow` seed 0), but results depend on library versions and CPU, and each configuration was trained once.

## Models

| Model | Layers | Parameters | MACs per inference | INT8 `.tflite` |
|---|---|---|---|---|
| LSTM-50 (baseline) | LSTM(50) + Dense(1) | 10,451 | 204,050 | conversion failed |
| GRU-50 | GRU(50, `reset_after=False`, unrolled) + Dense(1) | 7,851 | 153,050 | 147.5 KB |
| GRU-24 | GRU(24, `reset_after=False`, unrolled) + Dense(1) | 1,897 | 36,024 | 121.4 KB |
| TCN | 3 causal Conv1D(16, k=3), dilations 1, 2, 4; last timestep; Dense(1) | 1,649 | 31,696 | 12.2 KB |

Parameter counts were verified in code; MAC counts are analytic. Against the LSTM the GRU-24 uses 82.3% fewer MACs and the TCN 84.5% fewer. The `.tflite` sizes include graph overhead, and TFLM has no native GRU op, so whether the unrolled GRU graphs run on TFLM was not tested.

Training used Adam (learning rate 1e-3), early stopping with patience 5, and batch size 32 for the LSTM on Hue and 128 for everything else, up to 30 epochs on Hue and 20 on Echo and Somfy. The pinball loss is `max(tau*(y - yhat), (tau - 1)*(y - yhat))` for tau in {0.05, 0.10, 0.15}.

## Energy model

```
E = P_idle*t_idle + P_sleep*t_sleep + P_rx*t_pkt*N + e_MCU*N_inf        P = V * I,  t_pkt = 1 ms
T_be = e_MCU / (P_idle - P_sleep)                                       break-even sleep length
```

| Radio profile | Supply | Tx | Rx | Idle | Sleep |
|---|---|---|---|---|---|
| `ns3` (NS-3 default) | 3.0 V | 380 mA | 313 mA | 273 mA | 33 mA |
| `ax_iot` (802.11ax IoT) | 3.0 V | 232 mA | 66 mA | 50 mA | 0.12 mA |
| `ulp` (ultra-low-power 802.11ax) | 3.3 V | 17 mA | 10 mA | 1 mA | 0.1 mA |

MCU inference energy is an illustrative parameter, not a measurement: 5 mJ for the LSTM and 0.2 mJ for the TCN.

**Delay model.** The access point buffers frames for a sleeping station, so a packet that arrives during sleep is delivered at wake-up, and one overshoot delays every packet in a burst.

**PSM reference.** An idealized beacon-based model with a 102.4 ms beacon interval, 3 ms awake per beacon and sleep after 100 ms of inactivity. It has no PS-Poll exchange, DTIM or listen-interval effects. These constants are placeholders.

## ns-3 validation

The ns-3 run takes the exported schedule (`sleep_start_s, wake_s`) and trace (`arrival_s, deliver_s`) CSVs and replays them on one AP and one station (802.11a, YANS channel) with `BasicEnergySource` and `WifiRadioEnergyModel` set to the `ax_iot` currents. It calls `WifiPhy::SetSleepMode` and `WifiPhy::ResumeFromSleep` at the scheduled times and compares an always-awake run with a scheduled run.

Build (about 20 minutes on a Colab runtime):

```bash
wget https://www.nsnam.org/releases/ns-allinone-3.40.tar.bz2
tar xjf ns-allinone-3.40.tar.bz2 && cd ns-allinone-3.40/ns-3.40
cp /path/to/somfy-replay.cc scratch/
./ns3 configure -d optimized --disable-examples --disable-tests \
    --enable-modules="wifi;energy;applications;mobility;internet" -- -DNS3_WARNINGS_AS_ERRORS=OFF
./ns3 build
```

Run, once per mode:

```bash
./ns3 run "somfy-replay --mode=awake --trace=out/ns3/somfy_trace_strict.csv --sched=out/ns3/somfy_schedule_strict.csv --maxSec=12943"
./ns3 run "somfy-replay --mode=sched --trace=out/ns3/somfy_trace_strict.csv --sched=out/ns3/somfy_schedule_strict.csv --maxSec=12943"
```

The program prints one `RESULT` line with the window energy, packets sent and delivered, sleeps scheduled and skipped, and the expected energy saving. The same scenario file is used for Hue and Echo; change the CSV paths and `--maxSec`. The radio currents are constants at the top of `main()`.

Three adaptations are built in:

- **AP buffering is emulated.** Stock ns-3 does not buffer frames for a sleeping station, so each packet is sent at its modelled delivery time.
- **A short guard before each sleep.** Sleep starts are shifted by about 4 ms or more so the last frame can finish, and sleeps shorter than 5 ms are skipped. This removed 57% of Somfy's and 32% of Hue's scheduled sleeps without changing measured energy by more than 0.1 points.
- **No association loss.** `MaxMissedBeacons` is set very high so the station stays associated through long sleeps.

Validation results (strict schedules, `ax_iot`):

| Device | Window | Awake energy | Scheduled energy | ns-3 savings | Sleeps run (skipped) | Delivered |
|---|---|---|---|---|---|---|
| Somfy | 12,943 s | 1942.2 J | 1375.6 J | 29.2% | 2,653 (3,585) | 16,671 / 16,671 |
| Echo | 2,656 s | 398.5 J | 376.5 J | 5.5% | 124 (0) | 997 / 997 |
| Hue | 11,433 s | 1715.5 J | 1511.5 J | 11.9% | 1,407 (654) | 3,231 / 3,231 |

This confirms that the schedules execute, that no packets are lost and that the station stays associated. ns-3 energy is linear in time per radio state, so the match with the Python model is partly built in, and the run says nothing about delay or about PSM.

## Limitations

- One training seed per configuration. Hue's test slice has about 3,250 windows and Echo's about 1,000, so small differences are not conclusive.
- INT8 accuracy and TFLM execution on an MCU were not measured. The simulator uses FP32 predictions, and the MCU inference energies are illustrative.
- The PSM model is idealized and its constants are placeholders. The result that PSM beats the learned schedulers on energy holds across the PSM parameters tried (listen time, beacon interval, inactivity tail), but a full 802.11 PSM implementation was not compared.
- ns-3 emulates AP buffering and contains no PSM, so it validates energy accounting and association, not delay.
- The low-delay budget was not met on the held-out half for Hue and Echo (p99 163 ms and 404 ms); report half-B numbers, not the budget.
- Results cover the test slices of three captures from one dataset and the `ax_iot` profile in ns-3.
- The code is notebook-based and still contains superseded cells.

## Citation and acknowledgements

If you use this work, please cite the repository: `<author names>, "<title>", <year>, <repository URL>`.

Data: Stratosphere Laboratory, *A labeled dataset with malicious and benign IoT network traffic* (IoT-23), Agustin Parmisano, Sebastian Garcia and Maria Jose Erquiaga, <https://www.stratosphereips.org/datasets-iot23>.

Simulator: ns-3.40, <https://www.nsnam.org>.

## License

`<choose a license for the code; the IoT-23 data has its own terms>`
