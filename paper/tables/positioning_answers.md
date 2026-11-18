# Positioning: answers to `positioning_open_questions.md`

Every cell in `positioning_filled.csv` was checked against the paper's full text, read in October 2026. The quotes below are verbatim and short, and each gives its section. Items still needing a check are marked **CHECK**.

## What this changes for Paper 1 (read this first)

1. **Carela-Español already has the flow-loss formula.** Their §4.1 says: "The probability of missing a flow with n packets is (1 − p)^n, where p is the sampling rate."
   - Our coverage theory applies the same Bernoulli logic to a **device-time window**. The new parts are:
     - using bursty per-window packet counts;
     - showing that a Poisson rate must be taken over the windows where the device is active (a calendar-averaged rate under-predicts coverage for sparse devices; the earlier 0.996-vs-0.324 comparison used the summed rate of all devices and is retired, see paper section 5);
     - turning this into a "time to 90% coverage" prediction.
   - Do NOT say they "did not model it". Say they modelled per-flow loss for application classification. We model per-window coverage for device identification.
   - Fix the deck footer on the theory slide and the outline bullet.
2. **Carela-Español already proposed training at the sampled rate** (journal §5.1): "we propose instead to apply packet sampling to the training process … exactly the same sampling rate in both the training and classification processes". At p = 0.01, per-flow accuracy goes from 46.96% to 82.38%.
   - Our C2 (train at the test rate) therefore **confirms and extends** this result to device ID with window scoring. It is not new on its own.
   - What is new in C2 is the size of the collapse for device ID (0.72 → 0.08) and the decomposition showing that the loss is mostly empty windows, which retraining cannot fix.
   - The earlier "correction" in the outline was based on the UPC tech report, which lacks the fix. The **journal** version has it. Re-correct the outline.
3. **Carela-Español names three damage mechanisms**, not two (§4):
   - (i) feature-estimation error, which they rank as the largest;
   - (ii) flow loss through a change in the flow-size distribution;
   - (iii) splitting of sparse flows.
   - Our finding that loss is "87% empty windows" contrasts with their "feature error dominates". That is a good sentence for related work, because the difference comes from the task and the unit (per window vs per flow).
4. **Saidi is the closest prior evidence for coverage loss.**
   - Ground-truth detection was 72/93/96% within 1/24/72 h (active mode) and 40/73/76% (idle).
   - The authors say observation time matters "due to sampling" (§4.1, §6.2).
   - We quantify and model what they observed, and replace their fixed bins and 40% threshold with a stopping rule.
5. **Maali tests drift from 1 week to 12 months**, so their drift cell is "yes".
   - Their sampled result is aggregate AUCPR only. The trained-at-1:1 setup is confirmed (IV-F). The drops are:
     - LightGBM: 65.91 / 73.86 / 71.59% at 1:100 / 1:1000 / 1:5000;
     - RF: 66.67% at 1:100 and 71.26% at 1:1000 and 1:5000;
     - average over models: 70.09%.
6. **No prior work combines** 1-in-N sampled flows, window scoring where a miss counts as wrong, and sequential stopping. That claim survives every check. Only two works use a SPRT, and neither applies it to sampled telemetry:
   - CUMAD: uncapped, anomaly detection, full packets;
   - Wald: the statistical origin.
7. **For the Azizi row, use the arXiv 2026 paper (24-month drift).** Neither Azizi paper uses UNSW-IoTraffic.
8. **Cut Wald and TESSERACT from the table.** They are a method and a methodology paper, so a row of "n/a" cells looks padded. Cite them in the text. That gives an 11-row table.

---

## Answers by paper

### Maali, Alrawi, McCann, NDSS 2025
- **Input:** flow features (tshark/Softflowd). Some re-implemented models use DNS-domain features ("Perd20 … DNS-domain frequency", Table II).
- **Sampling:** "1:100, 1:1000, and 1:5000" via Softflowd (III-E, III-B).
- **Train vs test:** "We train all models baseline using a dataset with full sampling (1:1)." (IV-F). There is no retraining at the sampled rate.
- **Window scoring:** aggregate AUCPR per scenario. Empty devices or windows are never discussed.
- **Adaptive:** no. Data is divided into "continuous 21-day periods" (III-A).
- **Drift:** "1 week, 2 weeks, 3 weeks and 1 month, 3 months, 6 months and 12 months" (III-E). Training data is from Dec 2022.
- **Datasets:** their own UK and US testbeds, "90 IoT devices" (III-A).
- **Code:** none found.

### Saidi et al., IMC 2020 (Saidi, Mandalari, Kolcun, Haddadi, Dubois, Choffnes, Smaragdakis, Feldmann)
- **DNS names?** Not at detection time. Detection matches destination IP:port, and domains are mapped to IPs offline with DNSDB and Censys (§4.2). "In the ISP NetFlow data only IPs are visible" (§3).
  - → Our Saidi-style baseline, which uses DNS names, is a generous variant. That is why the port-only arm is the faithful one, so report it as the main baseline.
- **Sampling:** the ISP uses "a consistent sampling rate across all routers". The IXP rate is "an order of magnitude lower" (2.1). Neither rate is disclosed.
- **Train vs test:** rules come from unsampled testbed traffic and are "applied to the sampled flow data from the ISP" (§5). The mismatch is not studied.
- **Window:** detection runs per subscriber line per time bin: "we apply our methodology on each time bin independently" (6.2). Summaries are hourly and daily.
- **Threshold:** detection threshold D = 40% of a service's domains, over fixed 1/24/72-h windows. There is no adaptive stopping.
- **Decay:** "we may have to update our detection rules too" (7.3). Decay is not measured, and the evaluation covers about 2 weeks (Nov 2019).
- **Data:** 96 testbed devices from 40 vendors; an ISP with more than 15M lines; an IXP with more than 800 members.
- **Release:** the signatures are at moniotrlab.ccis.neu.edu/imc20/. No code.

### Carela-Español, Barlet-Ros, Cabellos-Aparicio, Solé-Pareta, Computer Networks 55(5), 2011
- **Cite this version, not the UPC tech report.** The tech report is an earlier, shorter study with no fix and no mechanism analysis.
- **DOI:** 10.1016/j.comnet.2010.11.002. **CHECK** pages 1083–1099 on the publisher site.
- **Task:** application classification (L7-filter classes), not device ID. Input is NetFlow v5 features, with no IPs (§2.1).
- **Sampling:** random packet sampling from 1/2 to 1/1000. Accuracy is "51.02%, when only one packet out of 1.000 is selected" (§3.2).
- **Fix:** the same rate in training and test (§5.1). At p = 0.01, accuracy goes "from 46.96% to 82.38%". **Do not quote** the "85%" figure from the conclusions, because it is inconsistent with §5.1. The value at 1/1000 appears only in Fig. 10.
- **Metrics:** per flow, per packet and per byte. No per-host or per-window scoring.
- **Adaptive:** no.
- **Drift:** the UPC traces run from Dec 2008 to Mar 2009 (about 3 months). The CAIDA and Auckland traces are self-labelled by the classifier, so they measure only how much sampling degrades accuracy.
- **Release:** anonymised labelled UPC traces. No code.

### Pashamokhtari, Okui, Miyake, Nakahara, Habibi Gharakheili, IEEE IoT-J 2023
- The journal paper is "an extended and improved version" of their LCN 2021 paper. **CHECK** the volume and pages, and whether early access was 2022.
- **Input:** IPFIX generated offline with YAF from lab pcaps. It is **not ISP-exported and not packet-sampled**.
- **Window:** per flow, plus a per-home epoch ("say, daily"). The paper does not say how an active device with no record is scored.
- **Speed:** "hit-flow", the number of flows before a correct detection, "mostly equals 2 (with a maximum of 4)" (§IV-D3). This sits close to our first-k baseline; say so in related work.
- **Drift:** train Jan to mid-Mar 2020, test late Mar to Apr 2020.
- **Data:** 26 devices from the KDDI testbed, released as the UNSW "IoT IPFIX Records" dataset. No code.

### Ciechonski, Palmese, Redondi, Mandalari, arXiv:2605.02449 (2026)
- **Input:** 40 flow features from a full gateway capture. No packet sampling ("sampling" in the paper means oversampling only).
- **"Early":** fixed windows of 10–105 s after power-on, with accuracy of about 98–99% (Table IV). There is no sequential test.
  - → Their setting is device onboarding. Ours is steady-state traffic, where samples are sparse.
- **Data:** their own testbed with 37 device models and no dates given. No code. No drift.
- **Inconsistent accuracy figures:** about 97%, 0.987, and "up to 99%". Quote the table value.

### Sivanathan et al., IEEE TMC 18(8), 2019
- **Input:** hourly flows (Joy) built from full pcaps, plus DNS, NTP, port and cipher-suite features. No sampling.
- **Instance:** one device-hour. Hours without traffic are not instances; the Blipcare device has only 13 instances. So **misses are dropped, not scored**, which is exactly the contrast with our scoring where a missed window counts as wrong.
- **Split:** random 70/30, so there is no drift test.
- **Data:** 28 IoT devices, 1 Oct 2016 to 13 Apr 2017. Only a 2-week subset is public.
- The 2026 follow-up (arXiv:2601.19315) changes no cell.

### IoTDevID (Kostas, Just, Lones, IEEE IoT-J 2022, arXiv:2102.08866)
- **Input:** per-packet header features. Predictions are aggregated with a mode vote over fixed groups of g = 13 packets per MAC address.
- No sampling and no drift. Datasets are Aalto and UNSW. Code: github.com/kahramankostas/IoTDevIDv2.

### GeMID (Kostas, Kostas, Just, Lones, Internet of Things 34, 101806, 2025)
- **Input:** per-packet header features. Train on one dataset or site and test on another (UNSW 2016 ↔ 2018, MonIoTr).
- No sampling. Drift appears only implicitly through the cross-year datasets. Code: github.com/kahramankostas/GeMID.

### DRID (Liang, Xu, Zhang, Scientific Reports 16, 29785, 2026)
- **Authors confirmed:** Zheheng Liang, Mingjie Xu and Ziyang Zhang (China Southern Power Grid and Nari).
- **"Sampling" here** means randomly keeping a subset of time windows, plus packet-loss stress tests, at the same rate in training and test. It is **not** 1-in-N flow sampling, so do not call it sampled telemetry.
- **Split:** chronological 70/10/20.
- **Datasets:** UNSW-IoT (28 devices) and IoT-23.
- **Code:** promised "upon acceptance".

### Azizi et al.
- **Use (b):** "Maintaining IoT Device Identification under Concept Drift via Budget-Aware Traffic Labeling", arXiv:2608.15465 (2026).
  - Unsampled IPFIX, TCP/443 only.
  - Trained Oct–Dec 2021, then deployed for **24 months** (2022–23) with 7-day windows.
  - Private ISP lab with 21 device types. No code.
  - **CHECK** the author spelling "Gharakaheili" on arXiv.
- **(a) CPSIoTSec 2025** covers label shift over about 6 weeks (12 homes, 2020). Cite it in the text only.
- This paper is the natural related work for **Paper 2**.

### TESSERACT (Pendlebury et al., USENIX Security 2019), cite in text
- AUT is the trapezoidal area under F1 over N monthly slots. "The perfect classifier with robustness to time decay in the time window S has AUT = 1."
- Constraint C1: "All the objects in the training must be strictly temporally precedent to the testing ones." This is our temporal-split rule.
- Code: github.com/s2labres/tesseract-ml-release.

### Wald 1945 and Wald & Wolfowitz 1948, cite in text
- A. Wald, Ann. Math. Stat. 16(2):117–186, 1945, doi:10.1214/aoms/1177731118.
- A. Wald & J. Wolfowitz, Ann. Math. Stat. 19(3):326–339, 1948, doi:10.1214/aoms/1177730197. This is the optimality result: minimum expected sample size.
- **Note for the paper:** our SPRT is **capped** (truncated), so the 1948 optimality does not strictly apply. Say so in one line.
- I could not get the full text (Project Euclid blocked access). The references are verified through Crossref.

### CUMAD (Mainuddin, Duan, Dong, IEEE BigData 2023, arXiv:2404.13690)
- **How SPRT is used:** a SPRT on Bernoulli autoencoder anomaly flags, with θ0 = 0.2, θ1 = 0.8 and α = β = 0.01. There is no cap, and the statistic resets after accepting H0.
- **Data:** N-BaIoT, 7 devices, full packets. No sampling and no drift.
- **Speed:** "less than 5 observations" on average to detect.
- **CHECK** the DOI 10.1109/BigData59044.2023.10386399.

---

## Gap sentence for the paper (draft)

Prior work identifies devices from complete traffic, and studies drift in that setting:

- complete traffic: Sivanathan, IoTDevID, GeMID, DRID, Pashamokhtari, Ciechonski;
- drift: Azizi, Maali.

Other work uses sampled flows but scores per flow or with fixed bins and thresholds:

- per flow: Carela-Español;
- fixed bins and thresholds: Saidi.

Maali shows that 1:1-trained models lose about 70% AUCPR on sampled data, but reports only an aggregate. No work separates the loss caused by device-windows that contain no sampled flow, predicts it, or decides when enough sampled evidence has arrived.
