# Positioning table -- open questions

Every "?" in `positioning.csv` is a cell the repository does not state.  The
bullets below (grouped by paper, one per "?" cell) phrase each as a question a
yes/no or one-line answer can resolve.  Column definitions:

- `input`: the telemetry the method consumes (packets, flows, sampled flows, DNS, ...)
- `sampled_telemetry_studied`: whether the work studies sampled telemetry (yes/no)
- `train_vs_test_rate`: the training vs test sampling rate (same rate, or 1:1 train / sampled)
- `window_eval_missed_wrong`: window-level evaluation, a window with no sampled flow is wrong
- `adaptive_stopping`: adaptive / sequential stopping (yes/no)
- `drift_over_months`: evaluation repeated over months of drift
- `datasets`: the dataset(s) it is evaluated on
- `open_code`: open code (yes/no, and where)

## Maali et al., NDSS 2025

- **Maali et al., NDSS 2025** — `input`: full reference (title, authors) as cited?  What is the model input: packets, flows, sampled flow records, or DNS names?  (Our DNS TF-IDF baseline uses requested server names; is that what they use?)
- **Maali et al., NDSS 2025** — `sampled_telemetry_studied`: do they evaluate on packet-sampled flow telemetry (sampled NetFlow/IPFIX), and at which sampling rates?
- **Maali et al., NDSS 2025** — `train_vs_test_rate`: under sampling, were the models retrained on sampled data, or trained on 1:1 and tested on sampled?  (Decides whether our C2 explains their reported drop.)
- **Maali et al., NDSS 2025** — `window_eval_missed_wrong`: is accuracy reported per flow, per device-time window, or per device; are devices or windows with no sampled traffic counted as errors or left out?
- **Maali et al., NDSS 2025** — `adaptive_stopping`: does the method decide after a fixed observation time / number of flows, or does it keep accumulating evidence until confident?
- **Maali et al., NDSS 2025** — `drift_over_months`: is the model tested weeks or months after training (what horizon), or only on a split of the same capture?
- **Maali et al., NDSS 2025** — `datasets`: which dataset(s) and how many devices (UNSW, own testbed, other)?
- **Maali et al., NDSS 2025** — `open_code`: are code and/or features released (link)?

## Carela-Español et al. (?, ?)

- **Carela-Español et al. (?, ?)** — `input`: confirm the reference: Carela-Español, Barlet-Ros, Cabellos-Aparicio, Solé-Pareta, 'Analysis of the impact of sampling on NetFlow traffic classification', Computer Networks 2011?  Input = NetFlow features of (sampled) flows, task = application classification (not device ID)?
- **Carela-Español et al. (?, ?)** — `train_vs_test_rate`: they propose training on sampled data: is the training rate the SAME as the test rate, and how much accuracy does that recover at their heaviest rate?
- **Carela-Español et al. (?, ?)** — `window_eval_missed_wrong`: is accuracy per flow (and/or per byte) only, or is any time-window / per-host evaluation reported?
- **Carela-Español et al. (?, ?)** — `adaptive_stopping`: is there any early or sequential classification, or is each flow classified once from its final record?
- **Carela-Español et al. (?, ?)** — `drift_over_months`: do they test on traces from other dates or sites (temporal / spatial portability), and how far apart?
- **Carela-Español et al. (?, ?)** — `datasets`: which traces (network, year, duration)?
- **Carela-Español et al. (?, ?)** — `open_code`: is code or a labelled trace released?

## Saidi et al., IMC 2020

- **Saidi et al., IMC 2020** — `input`: confirm the reference: 'A Haystack Full of Needles: Scalable Detection of IoT Devices in the Wild' (IMC 2020)?  Our Saidi-style baseline uses training-period DNS names + destination IP:port: does the paper match on DNS names at all, or only on flow destination IP/port mapped to backend infrastructure offline?
- **Saidi et al., IMC 2020** — `train_vs_test_rate`: are signatures built from unsampled testbed traffic and then applied to sampled ISP/IXP flows?  Which sampling rate(s) do the ISP and IXP data have?
- **Saidi et al., IMC 2020** — `window_eval_missed_wrong`: is detection reported per subscriber line per time window (hour / day)?  How are lines whose device sent no sampled traffic in a window counted?
- **Saidi et al., IMC 2020** — `adaptive_stopping`: is a device declared once a threshold fraction of its signature is observed within a time window?  What threshold and window do they use (our baseline sweeps f = 1-100 %)?
- **Saidi et al., IMC 2020** — `drift_over_months`: how long after building the signatures is detection evaluated, and do they report signature decay as backend endpoints change?
- **Saidi et al., IMC 2020** — `datasets`: which ISP / IXP data (country, duration) and how many testbed devices?
- **Saidi et al., IMC 2020** — `open_code`: are the signatures or the code released?

## Pashamokhtari et al. (?, ?)

- **Pashamokhtari et al. (?, ?)** — `input`: which paper do we cite (e.g. 'Inferring Connected IoT Devices from IPFIX Records in Residential ISP Networks', LCN 2021, or another)?  Is the input IPFIX records exported at the ISP?
- **Pashamokhtari et al. (?, ?)** — `train_vs_test_rate`: are the IPFIX records packet-sampled, and are the models trained on the same kind of (sampled) records they are tested on?
- **Pashamokhtari et al. (?, ?)** — `window_eval_missed_wrong`: is inference per household per time window (hour / day)?  Are windows without any record of a device counted as misses?
- **Pashamokhtari et al. (?, ?)** — `adaptive_stopping`: is the decision made after a fixed observation period, or progressively as records arrive (with a stopping rule)?
- **Pashamokhtari et al. (?, ?)** — `drift_over_months`: is the model tested months after training (what horizon)?
- **Pashamokhtari et al. (?, ?)** — `datasets`: which data: the UNSW IoT IPFIX records (the 2020 set in our MANIFEST) or another?
- **Pashamokhtari et al. (?, ?)** — `open_code`: is code released?

## Ciechonski (?, 2026)

- **Ciechonski (?, 2026)** — `input`: full reference (title, venue)?  What is the input: packets, flows, or sampled flow records?
- **Ciechonski (?, 2026)** — `sampled_telemetry_studied`: is packet-sampled telemetry studied at all (rates)?
- **Ciechonski (?, 2026)** — `train_vs_test_rate`: if sampling is studied: trained at the test sampling rate, or on full traffic?
- **Ciechonski (?, 2026)** — `window_eval_missed_wrong`: how is accuracy scored over time: per flow, per first-N packets/flows, or per device-time window with missed = wrong?
- **Ciechonski (?, 2026)** — `adaptive_stopping`: what does 'early identification' mean there: a fixed first-N packets/flows budget, or a sequential test with a stopping rule?  Do they report the time (minutes) to a decision?  (Our Round 5 first-k-flows baseline is close to the first case.)
- **Ciechonski (?, 2026)** — `drift_over_months`: is drift over months evaluated?
- **Ciechonski (?, 2026)** — `datasets`: which dataset(s) and how many devices?
- **Ciechonski (?, 2026)** — `open_code`: is code released?

## Sivanathan et al. (?, ?)

- **Sivanathan et al. (?, ?)** — `input`: what is the model input (packets, flows, sampled flows, DNS, ...)?
- **Sivanathan et al. (?, ?)** — `sampled_telemetry_studied`: is sampled telemetry studied (yes/no)?
- **Sivanathan et al. (?, ?)** — `train_vs_test_rate`: are training and test at the same sampling rate, or is train/test rate mismatch studied?
- **Sivanathan et al. (?, ?)** — `window_eval_missed_wrong`: is the evaluation window-level with a window that has no sampled flow counted as wrong?
- **Sivanathan et al. (?, ?)** — `adaptive_stopping`: does the method stop adaptively / sequentially (yes/no)?
- **Sivanathan et al. (?, ?)** — `drift_over_months`: is drift over several months evaluated (how many)?
- **Sivanathan et al. (?, ?)** — `open_code`: is the code open (yes/no, and where)?

## IoTDevID (?, ?)

- **IoTDevID (?, ?)** — `input`: what is the model input (packets, flows, sampled flows, DNS, ...)?
- **IoTDevID (?, ?)** — `sampled_telemetry_studied`: is sampled telemetry studied (yes/no)?
- **IoTDevID (?, ?)** — `train_vs_test_rate`: are training and test at the same sampling rate, or is train/test rate mismatch studied?
- **IoTDevID (?, ?)** — `window_eval_missed_wrong`: is the evaluation window-level with a window that has no sampled flow counted as wrong?
- **IoTDevID (?, ?)** — `adaptive_stopping`: does the method stop adaptively / sequentially (yes/no)?
- **IoTDevID (?, ?)** — `drift_over_months`: is drift over several months evaluated (how many)?
- **IoTDevID (?, ?)** — `datasets`: which dataset(s) is it evaluated on?
- **IoTDevID (?, ?)** — `open_code`: is the code open (yes/no, and where)?

## GeMID (?, ?)

- **GeMID (?, ?)** — `input`: what is the model input (packets, flows, sampled flows, DNS, ...)?
- **GeMID (?, ?)** — `sampled_telemetry_studied`: is sampled telemetry studied (yes/no)?
- **GeMID (?, ?)** — `train_vs_test_rate`: are training and test at the same sampling rate, or is train/test rate mismatch studied?
- **GeMID (?, ?)** — `window_eval_missed_wrong`: is the evaluation window-level with a window that has no sampled flow counted as wrong?
- **GeMID (?, ?)** — `adaptive_stopping`: does the method stop adaptively / sequentially (yes/no)?
- **GeMID (?, ?)** — `drift_over_months`: is drift over several months evaluated (how many)?
- **GeMID (?, ?)** — `datasets`: which dataset(s) is it evaluated on?
- **GeMID (?, ?)** — `open_code`: is the code open (yes/no, and where)?

## DRID (?, ?)

- **DRID (?, ?)** — `input`: what is the model input (packets, flows, sampled flows, DNS, ...)?
- **DRID (?, ?)** — `sampled_telemetry_studied`: is sampled telemetry studied (yes/no)?
- **DRID (?, ?)** — `train_vs_test_rate`: are training and test at the same sampling rate, or is train/test rate mismatch studied?
- **DRID (?, ?)** — `window_eval_missed_wrong`: is the evaluation window-level with a window that has no sampled flow counted as wrong?
- **DRID (?, ?)** — `adaptive_stopping`: does the method stop adaptively / sequentially (yes/no)?
- **DRID (?, ?)** — `drift_over_months`: is drift over several months evaluated (how many)?
- **DRID (?, ?)** — `datasets`: which dataset(s) is it evaluated on?
- **DRID (?, ?)** — `open_code`: is the code open (yes/no, and where)?

## Azizi et al. (?, ?)

- **Azizi et al. (?, ?)** — `input`: what is the model input (packets, flows, sampled flows, DNS, ...)?
- **Azizi et al. (?, ?)** — `sampled_telemetry_studied`: is sampled telemetry studied (yes/no)?
- **Azizi et al. (?, ?)** — `train_vs_test_rate`: are training and test at the same sampling rate, or is train/test rate mismatch studied?
- **Azizi et al. (?, ?)** — `window_eval_missed_wrong`: is the evaluation window-level with a window that has no sampled flow counted as wrong?
- **Azizi et al. (?, ?)** — `adaptive_stopping`: does the method stop adaptively / sequentially (yes/no)?
- **Azizi et al. (?, ?)** — `datasets`: which dataset(s) is it evaluated on?
- **Azizi et al. (?, ?)** — `open_code`: is the code open (yes/no, and where)?

## TESSERACT (?, ?)

- **TESSERACT (?, ?)** — `input`: what is the model input (packets, flows, sampled flows, DNS, ...)?
- **TESSERACT (?, ?)** — `sampled_telemetry_studied`: is sampled telemetry studied (yes/no)?
- **TESSERACT (?, ?)** — `train_vs_test_rate`: are training and test at the same sampling rate, or is train/test rate mismatch studied?
- **TESSERACT (?, ?)** — `window_eval_missed_wrong`: is the evaluation window-level with a window that has no sampled flow counted as wrong?
- **TESSERACT (?, ?)** — `adaptive_stopping`: does the method stop adaptively / sequentially (yes/no)?
- **TESSERACT (?, ?)** — `datasets`: which dataset(s) is it evaluated on?
- **TESSERACT (?, ?)** — `open_code`: is the code open (yes/no, and where)?

## Wald (SPRT) (?, ?)

- **Wald (SPRT) (?, ?)** — `input`: what is the model input (packets, flows, sampled flows, DNS, ...)?
- **Wald (SPRT) (?, ?)** — `sampled_telemetry_studied`: is sampled telemetry studied (yes/no)?
- **Wald (SPRT) (?, ?)** — `train_vs_test_rate`: are training and test at the same sampling rate, or is train/test rate mismatch studied?
- **Wald (SPRT) (?, ?)** — `window_eval_missed_wrong`: is the evaluation window-level with a window that has no sampled flow counted as wrong?
- **Wald (SPRT) (?, ?)** — `drift_over_months`: is drift over several months evaluated (how many)?
- **Wald (SPRT) (?, ?)** — `datasets`: which dataset(s) is it evaluated on?
- **Wald (SPRT) (?, ?)** — `open_code`: is the code open (yes/no, and where)?

## CUMAD (?, ?)

- **CUMAD (?, ?)** — `input`: what is the model input (packets, flows, sampled flows, DNS, ...)?
- **CUMAD (?, ?)** — `sampled_telemetry_studied`: is sampled telemetry studied (yes/no)?
- **CUMAD (?, ?)** — `train_vs_test_rate`: are training and test at the same sampling rate, or is train/test rate mismatch studied?
- **CUMAD (?, ?)** — `window_eval_missed_wrong`: is the evaluation window-level with a window that has no sampled flow counted as wrong?
- **CUMAD (?, ?)** — `drift_over_months`: is drift over several months evaluated (how many)?
- **CUMAD (?, ?)** — `datasets`: which dataset(s) is it evaluated on?
- **CUMAD (?, ?)** — `open_code`: is the code open (yes/no, and where)?
