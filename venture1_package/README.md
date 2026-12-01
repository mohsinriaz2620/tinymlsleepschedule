# Venture 1 package: net-energy-positive TinyML sleep scheduling for 802.11 IoT

Contents
- docs/             architecture and algorithm document, architecture diagram, plan report
- notebooks/        Colab notebook(s). The ablation, fairness test and PSM sensitivity exist only as notebook output.
- data/             preprocessed windows (*.npz) and packet timestamps (*_ts.npy) for hue, echo, somfy
- models/           INT8 TFLite files
- out/              preds.pkl (test predictions of the 48 trained models), sweep_replay.csv, figures
- out/ns3/          schedules and traces exported for ns-3, and ns3_validation_strict.csv
- somfy-replay.cc   ns-3.40 scenario, used for all three devices (copy it to ns-3.40/scratch/)
- MANIFEST.csv      every file with its size and sha256

Raw captures are not included (public IoT-23 v2 data). Base URL: https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset-v2
  hue    CTU-Honeypot-Capture-4-1/pcap/2018-10-25-14-06-32-192.168.1.132.pcap
  echo   CTU-Honeypot-Capture-5-1/pcap/2018-09-21-11-40-22-192.168.2.3.pcap
  somfy  CTU-Honeypot-Capture-7-2/pcap/2019-07-03-16-41-09-192.168.1.158.pcap   (7-2 is used instead of 7-1)

Key results (ax_iot radio profile, low-delay picks, energy saved against always-awake)
  device   python replay   ns-3
  somfy    29.2%           29.2%
  echo      5.6%            5.5%
  hue      11.9%           11.9%
All packets were delivered in ns-3 in every run. An idealized beacon-PSM model (placeholder constants) saves 93-96%,
so these schedules do not beat PSM on energy; their niche is lower tail delay on Somfy.

Notes
- Superseded files, ignore: out/sweep.csv, out/pareto.png, out/ns3/*_selected.csv, *_trace.csv and the *_v2 files.
- Limitations: one seed per configuration; INT8 accuracy and TFLM execution not measured; ns-3 emulates AP buffering and has no PSM.
- Full details are in docs/ (architecture document).
