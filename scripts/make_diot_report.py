#!/usr/bin/env python3
r"""Write results/final/diot_report.md from the D-IoT CSVs (after the duplicate-copy removal).

Every number in the tables is read from results/final/diot; the verdict wording is the author's reading of the same numbers
(see results/final/diot/old_vs_new.md for before/after).  Run in WSL:  python scripts/make_diot_report.py
"""
from pathlib import Path

import pandas as pd

R = Path("results/final/diot")
OUT = Path("results/final/diot_report.md")
HZ = ["plus0", "test_p1", "test_p8", "test_p9", "test_latest"]
HZ_LABEL = {"plus0": "+0", "test_p1": "+1 mo", "test_p8": "+8 mo", "test_p9": "+9 mo", "test_latest": "latest"}


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


# --- C1 / C2 / C3 inputs ------------------------------------------------------------------------------------
sw = pd.read_csv(R / "sweep7/summary.csv")
sw = sw[(sw.model == "random_forest") & (sw.horizon == "7day") & (sw.bin_minutes == 10) & (sw.device_set == "per_horizon")].set_index("rate")
tr = pd.read_csv(R / "train_rate_summary.csv")
tr = tr[(tr.dataset == "window") & (tr.model == "random_forest") & (tr.bin_minutes == 10.0)].set_index("rate")
mae = pd.read_csv(R / "theory/mae.csv").set_index("kind").mae
cf = pd.read_csv(R / "theory/coverage_fit.csv")
cfa = cf[(cf.device == "ALL") & (cf.N == 100) & (cf["T"] == 10)].iloc[0]
cfb = cf[(cf.device == "ALL") & (cf.N == 100) & (cf["T"] == 1)].iloc[0]
ts = pd.read_csv(R / "theory/tstar.csv")
ts = ts[(ts.device == "ALL") & (ts.N == 100)].set_index("method").tstar_minutes
oos = pd.read_csv(R / "theory/coverage_oos_summary.csv")
oos_mae = {e: float(oos[(oos.metric == "mae_packet") & (oos.estimator == e) & (oos.N == 0)].value.iloc[0]) for e in ("pred_A_oos", "pred_A_sampled")}
link = pd.read_csv(R / "theory/decision_time_link_summary.csv")
t09 = pd.read_csv(R / "sprt_low/t09.csv").set_index(["rate", "method"]).t09_minutes
fam = pd.read_csv("results/final/primary_family.csv").set_index("dataset")
hl = pd.read_csv("results/final/primary_hl.csv").set_index("dataset")
wsp = pd.read_csv(R / "sprt_low/wilcoxon.csv")
wsp = wsp[wsp.method_b == "fixed@matched"].set_index("rate")
mt7 = pd.read_csv(R / "round5_episodes/matched_time_7day.csv")
w7 = pd.read_csv(R / "round5_episodes/wilcoxon_7day.csv")
ft = pd.read_csv(R / "sprt_low/first_flow.csv")
ft_pt = ft[ft.scope == "point"].groupby("rate")[["mean_time_minutes", "median_time_minutes"]].mean()
dv = pd.read_csv(R / "dedup_validation.csv")
t1 = pd.read_csv(R / "table1_diot.csv")
single = {int(r.rate): float(r.value) for r in t1[t1.metric == "single_packet_share_train"].itertuples()}
n_labels = int(t1[t1.metric == "label_set_7day"].value.iloc[0])


def p(x):
    return f"{x:.3f}"


def f1(x):
    return f"{x:.3f}"


# SPRT minus first flow + 5 min, 7-day, per rate (delta_f1 in matched_time_7day is method minus SPRT)
tau5 = mt7[(mt7.method == "first_tau") & (mt7.param == 5.0)].set_index("rate")
wtau5 = w7[(w7.method == "first_tau") & (w7.param == 5.0)].set_index("rate")

out = []
out.append(f"""# D-IoT report: second-dataset check of C1-C5 (after duplicate-copy removal)

Dataset: Deakin IoT Traffic (figshare 28013234, CC BY 4.0), IoT-only days, 49 complete UTC days converted from Linux-SLL pcaps (`PLAN_DIOT.md`).
Same pipeline, final settings (RF n_jobs=1, n_meters=1, export rule, session guard on, 5 seeds). All outputs under `results/final/diot/`.
UNSW numbers come from the registry (`paper/generated/numbers.tex`). **This report replaces the pre-dedup version** (2026-10-09); before/after values are in
`results/final/diot/old_vs_new.md`, the pre-dedup results are kept in `results/final/diot_pre_dedup/`.

## Duplicate packets (found 2026-10-12, fixed before this rerun)
The D-IoT captures record each packet on up to four interfaces (93 % of IP packets had 2 or 4 byte-identical copies within a few ms), so every earlier D-IoT number
counted each packet 2-4 times. The converter now keeps the first copy of packets with identical IP content within 5 ms
(`src/iotdrift/data/diot.py`, validation `results/final/diot/item13_check.md`, `dedup_validation.txt`). On 2023-07-27 / 07-31 it keeps
298 613 / 301 097 of 752 778 / 757 536 IP packets; single-packet flows go from 0.0 % to 63 % and zero inter-arrival times from 30 % to under 0.1 %.
The earlier explanation of the 0 % single-packet share ("D-IoT records both directions") was wrong.

## Setup differences from UNSW
- {n_labels} labelled devices (19 models, those above the 20-flow training minimum) in the 7-day window; 11 in the long horizon (core = 8 devices present everywhere).
- 7-day window: train 2023-07-26..29, val 07-30, test 07-31 + 08-01 (6 complete UTC days per week, no 7th file exists).
- Long horizon: train 2023-07-19..08-14; +0 2023-08-15..20; +1 2023-09-01..05, +8 2024-03-27..04-01, +9 2024-04-16..21, latest 2024-05-22..27 (6.5-month capture gap).
- Sender-MAC-only captures: destination MAC reconstructed (IP to MAC map, else gateway/broadcast). Flow labelling is unaffected (initiator = sender).

## Claim-by-claim (RF, 1:100, T = 10 min, 7-day window unless stated)

| claim | D-IoT (after dedup) | holds? |
|---|---|---|
| C1 gap at 1:100 | window F1 {f1(sw.loc[100].F1)}; gap **{f1(sw.loc[100].gap)}** [{f1(sw.loc[100].gap_lo)}, {f1(sw.loc[100].gap_hi)}], empty-window loss **{f1(sw.loc[100].loss_empty)}** ({sw.loc[100].loss_empty / sw.loc[100].gap:.0%} of the gap), coverage {f1(sw.loc[100].coverage)}, covered F1 {f1(sw.loc[100].covered_F1)} | **Yes**: the loss at 1:100 is mostly empty windows |
| C1 at 1:1000 | gap {f1(sw.loc[1000].gap)}, empty {f1(sw.loc[1000].loss_empty)}, misclassification {f1(sw.loc[1000].loss_misclass)} | yes; the misclassification share grows |
| C2 train-rate mismatch | 1:10: {f1(tr.loc[10].window_f1_same)} same-rate vs {f1(tr.loc[10].window_f1_train1)} trained on 1:1; 1:100: {f1(tr.loc[100].window_f1_same)} vs {f1(tr.loc[100].window_f1_train1)}; 1:1000: {f1(tr.loc[1000].window_f1_same)} vs {f1(tr.loc[1000].window_f1_train1)}. Single-packet flows (train days): 1:1 {single[1]:.1f} %, 1:10 {single[10]:.1f} %, 1:100 {single[100]:.1f} % | **Yes** (`train_rate_report.md`) |
| C3 coverage model | packet-level MAE (model A) **{mae['packet']:.3f}**, flow-level **{mae['flow']:.3f}**; out-of-sample A {oos_mae['pred_A_oos']:.3f}, A from sampled counts {oos_mae['pred_A_sampled']:.3f}. T* (90 % coverage) at 1:100: measured {ts['measured_packet']:.1f} min, A predicts {ts['pred_A']:.1f} min. Pooled 1:100, T = 10: measured {cfa.measured_packet:.3f}, predicted {cfa.pred_A:.3f}. Poisson-only (B) at 1:100, T = 1: predicts {cfb.pred_B:.3f}, measured {cfb.measured_packet:.3f} | **Yes for A at packet level**, with a larger T* error than before dedup; **B does not hold** |
| C4 SPRT speed | T_0.9: 1:1 SPRT **{t09[(1,'sprt')]:.1f}** vs fixed {t09[(1,'fixed')]:.1f}; 1:10 **{t09[(10,'sprt')]:.1f}** vs {t09[(10,'fixed')]:.1f}; 1:100 **{t09[(100,'sprt')]:.1f}** vs fixed {t09[(100,'fixed')]:.1f} / Bayes {t09[(100,'bayes')]:.1f}; 1:1000 not reached by any rule | **Yes**: SPRT reaches 0.9 4-6x sooner |
| C4 primary test | SPRT vs fixed window at matched time {fam.loc['diot'].t:.1f} min, 1:100: HL (all pairs incl. ties) **{hl.loc['diot'].hl:.3f}** [{hl.loc['diot'].hl_lo:.3f}, {hl.loc['diot'].hl_hi:.3f}], {int(hl.loc['diot'].k_improved)} improved / {int(hl.loc['diot'].k_tied)} tied / {int(hl.loc['diot'].k_worse)} worse of {int(hl.loc['diot'].n_devices)}, Holm p = {fam.loc['diot'].p_holm:.3f} (raw {fam.loc['diot'].p_value:.3f}); threshold at the matched time {fam.loc['diot'].method_a} | **Yes** (UNSW: HL {hl.loc['unsw'].hl:.3f}, {int(hl.loc['unsw'].k_improved)}/{int(hl.loc['unsw'].k_tied)}/{int(hl.loc['unsw'].k_worse)}, Holm p = {fam.loc['unsw'].p_holm:.3f}) |
| C4 vs fixed at the other rates | raw p = {wsp.loc[1].p_value:.3f} (1:1), {wsp.loc[10].p_value:.3f} (1:10), {wsp.loc[1000].p_value:.3f} (1:1000); exploratory, not corrected | clear only at 1:100 |
| C5 long horizon | see the table below | **Weaker**: at 1:100 SPRT minus fixed is positive at four of five horizons but significant only at +0 and +9 mo, and negative at the latest horizon |
""")

# --- decision-time link ----------------------------------------------------------------------------------
lk = link[link.N == 100].set_index("rule")
out.append(f"""Coverage model and decision time (1:100, `theory/decision_time_link_summary.csv`): the predicted time to the first exported flow tracks the measured first-flow time
with median ratio {lk.loc['first_flow'].median_ratio:.2f} (MAE {lk.loc['first_flow'].mae_min:.1f} min, Spearman {lk.loc['first_flow'].spearman:.2f}, {lk.loc['first_flow'].within_factor2:.0%} of devices within a factor 2);
for SPRT the ratio is {lk.loc['sprt'].median_ratio:.2f} (MAE {lk.loc['sprt'].mae_min:.1f} min, Spearman {lk.loc['sprt'].spearman:.2f}, {lk.loc['sprt'].within_factor2:.0%} within a factor 2).
""")

# --- C5 detail ---------------------------------------------------------------------------------------------
sp = pd.read_csv(R / "accumulators_long/sprt.csv")
sp = sp[(sp.device_set == "per_horizon") & (sp.threshold == 5.0)].set_index(["rate", "horizon"])
fl = pd.read_csv(R / "accumulators_long/first_flow.csv")
fl = fl[(fl.device_set == "per_horizon") & (fl.scope == "point")].set_index(["rate", "horizon"])
wl = pd.read_csv(R / "accumulators_long/wilcoxon.csv")
wl = wl[wl.device_set == "per_horizon"]
rows = []
for rate in (1, 10, 100):
    for h in HZ:
        a = wl[(wl.rate == rate) & (wl.horizon == h) & (wl.method_a == "sprt@5") & (wl.method_b == "fixed@SPRT5t")].iloc[0]
        b = wl[(wl.rate == rate) & (wl.horizon == h) & (wl.method_a == "sprt@5") & (wl.method_b == "first_flow_point")].iloc[0]
        rows.append({"rate": f"1:{rate}", "horizon": HZ_LABEL[h], "SPRT F1": f1(sp.loc[(rate, h)].macro_f1), "SPRT mean t (min)": f"{sp.loc[(rate, h)].mean_time_minutes:.1f}",
                     "first-flow F1": f1(fl.loc[(rate, h)].macro_f1),
                     "SPRT vs fixed (matched t): k improved / n, p": f"{int(a.k_improved)}/{int(a.n_devices)}, p={a.p_value:.3f}",
                     "SPRT vs first flow: k / n, p": f"{int(b.k_improved)}/{int(b.n_devices)}, p={b.p_value:.3f}"})
c5 = pd.DataFrame(rows)
lm = pd.read_csv("results/final/long_matched_f1.csv")
lm = lm[(lm.dataset == "diot") & (lm.rate == 100)].set_index("horizon")
ece = pd.read_csv(R / "track_a/calibration.csv")
ece = ece[(ece.rate == 100) & (ece.variant == "raw")].set_index("horizon").ece
out.append(f"""## C5 detail: SPRT on the long horizon (RF, threshold 5, 240-min cap, per-horizon devices, 3 seeds)

Source: `accumulators_long/` (`sprt.csv`, `first_flow.csv`, `wilcoxon.csv`). "vs fixed" compares SPRT with the fixed window at SPRT's own mean decision time; k improved / n counts devices
(ties excluded from k), one-sided Wilcoxon p, not corrected for multiple tests. +1 mo is about 20 days after training (before the capture gap); +8, +9 and latest are 228-284 days after it.

{md(c5)}

At 1:100, SPRT minus fixed at matched time (`results/final/long_matched_f1.csv`) is {', '.join(f'{HZ_LABEL[h]} {lm.loc[h].delta_sprt_fixed:+.3f}' for h in HZ)}, and ECE of the raw RF probabilities is
{', '.join(f'{HZ_LABEL[h]} {ece.loc[h]:.3f}' for h in HZ)}.
""")

# --- T_0.9 slower at 1:1 -------------------------------------------------------------------------------------
dur = []
for rate in (1, 10, 100, 1000):
    d = pd.concat([pd.read_parquet(f"data/interim/diot/flows/rate{rate}/{day}.parquet", columns=["device", "duration_ms"]) for day in ("2023-07-31", "2023-08-01")])
    dur.append({"rate": f"1:{rate}", "export delay (idle timeout, fixed)": "120 s", "median flow duration": f"{d.duration_ms.median() / 1000:.0f} s",
                "mean flow duration": f"{d.duration_ms.mean() / 1000:.0f} s", "median first-flow wait": f"{ft_pt.loc[rate].median_time_minutes:.1f} min",
                "mean first-flow wait": f"{ft_pt.loc[rate].mean_time_minutes:.1f} min"})
pdv = pd.read_csv(R / "sprt_low/per_device.csv")
pdv = pdv[(pdv.method == "first_flow")].pivot_table(index="device", columns="rate", values="median_time_minutes", aggfunc="mean")
long_flows = {}
for rate in (1, 10):
    d = pd.concat([pd.read_parquet(f"data/interim/diot/flows/rate{rate}/{day}.parquet", columns=["device", "duration_ms"]) for day in ("2023-07-31", "2023-08-01")])
    for dev in ("NetatmoWeatherStation", "SamsungPanTiltCamera"):
        x = d[d.device == dev]
        long_flows[(dev, rate)] = (x.duration_ms.median() / 60000, len(x))
out.append(f"""## T_0.9 of the SPRT at 1:1 versus 1:10
D-IoT SPRT T_0.9 is {t09[(1,'sprt')]:.1f} min at 1:1 and {t09[(10,'sprt')]:.1f} min at 1:10 (1:100: {t09[(100,'sprt')]:.1f}). At the lowest SPRT threshold the rule decides on the first usable flow, so T_0.9 follows the
**first-flow mean time** ({ft_pt.loc[1].mean_time_minutes:.1f} and {ft_pt.loc[10].mean_time_minutes:.1f} min).

{md(pd.DataFrame(dur))}

Waits are from `sprt_low/first_flow.csv`; durations from the 7-day test-day flows (07-31, 08-01) in `data/interim/diot/flows`. Median first-flow wait per device at 1:1 / 1:10 / 1:100 (`sprt_low/per_device.csv`, minutes):

{md(pdv.round(1).reset_index().rename(columns={1: '1:1', 10: '1:10', 100: '1:100', 1000: '1:1000'}))}

Cause (as before the dedup): a few devices keep one long connection that the 30-min active timeout cuts. NetatmoWeatherStation: median flow duration {long_flows[('NetatmoWeatherStation', 1)][0]:.1f} min over {long_flows[('NetatmoWeatherStation', 1)][1]} flows at 1:1 against {long_flows[('NetatmoWeatherStation', 10)][0]:.1f} min over {long_flows[('NetatmoWeatherStation', 10)][1]} at 1:10;
SamsungPanTiltCamera {long_flows[('SamsungPanTiltCamera', 1)][0]:.1f} min over {long_flows[('SamsungPanTiltCamera', 1)][1]} flows at 1:1 against {long_flows[('SamsungPanTiltCamera', 10)][0]:.1f} min over {long_flows[('SamsungPanTiltCamera', 10)][1]} at 1:10.
At 1:1 the flow is exported only at its end (+2 min); sampling drops packets, the idle timeout splits the connection, and the first short flow is exported early.
So the 1:1 figure is an export-timeout effect of long-lived connections, not classifier evidence, and sampling accidentally shortens it. It is a limit of the export-rule timing, not a speed-up of the method.
""")

# --- Saidi -------------------------------------------------------------------------------------------------
sv = pd.read_csv(R / "saidi_services/matched_time.csv")
sv = sv[sv.f == 0.01]
rows = []
for rate in (1, 10, 100, 1000):
    cells = {"rate": f"1:{rate}"}
    for arm in ("main", "ports", "services"):
        r = sv[(sv.arm == arm) & (sv.rate == rate)].iloc[0]
        cells[f"{arm} F1 / time / delta"] = f"{r.macro_f1:.3f} / {r.mean_time_min:.1f} / {r.delta_f1:+.3f}"
    rows.append(cells)
out.append(f"""## Saidi-style baseline: arms (f = 0.01, `delta_f1` = macro-F1 minus SPRT macro-F1 at the same mean decision time)

{md(pd.DataFrame(rows))}

The port-only arm is not stronger than the main arm on D-IoT (equal at 1:10 to 1:1000, worse at 1:1), and the services arm is weaker at 1:1 and 1:10. SPRT is better than every arm at matched time at every rate
(all deltas are negative). On UNSW the port-only arm beat the main arm at 4/4 rates (Fig 5b baseline); both arms are reported for both datasets.
""")

# --- Round 5 -----------------------------------------------------------------------------------------------
fm = mt7[mt7.method == "first_k"]
out.append(f"""## SPRT versus first-k / first flow + wait / Saidi at matched time (episodes; `round5_episodes/`)
- First flow + 5 min minus SPRT at matched mean time, 7-day: {', '.join(f'1:{r} {tau5.loc[r].delta_f1:+.3f} (p = {wtau5.loc[r].p_value:.3f}, {int(wtau5.loc[r].k_improved)} of {int(wtau5.loc[r].n_devices)} devices above SPRT)' for r in (1, 10, 100, 1000))}.
  Only 1:1 (+{tau5.loc[1].delta_f1:.3f}) and 1:100 (the other sign: SPRT is ahead by {-tau5.loc[100].delta_f1:.3f}) are nominally significant, and the 1:1 difference is small; this is **not** used as a claim in the paper
  (owner decision 2026-10-13: no "first flow + wait beats SPRT" claim for D-IoT).
- First-k (k = 2, 3, 5): minus SPRT at matched time is within {fm.delta_f1.abs().max():.3f} F1 in absolute value at every rate, mostly not significant (12 devices, many ties).
- Long horizon at 1:100, first flow + 5 min minus SPRT (`diot.c5.first_tau5.*`): see `matched_time_long.csv`; after dedup the earlier pre-dedup advantage of first flow at +8 and +9 months (delta +0.036 / +0.054, p = 0.027 / 0.031) is gone (delta -0.009 / -0.001, p = 0.92 / 0.94).
- No 1:1000 long-horizon run exists (Task L-b has no 1:1000). GRU accumulator: run at 1:100 only (`gru_accumulator/`).

## Caveats
- Small number of devices (12 / 11, core 8); several devices have under 100 windows at T = 10, so per-device values are noisy. Bootstrap CIs are device-stratified.
- Duplicated device models share one label (19 classes before the 20-flow filter).
- 6 complete UTC days per week instead of 7; the 7-day window is test 07-31 + 08-01 only (two days).
- Not run on D-IoT (UNSW-only appendix material): scaled-timeout and d2d ablations, softflowd cross-check, start/span window rules.
- The SPRT threshold in the primary test is the one whose mean time is nearest 30 min (`primary_hl.py`); on D-IoT it is {fam.loc['diot'].method_a} (it was sprt@8 before the dedup, UNSW {fam.loc['unsw'].method_a}).
""")
OUT.write_text("\n".join(out), encoding="utf-8")
print("wrote", OUT)
