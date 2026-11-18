#!/usr/bin/env python3
r"""D-IoT before vs after duplicate removal (claims C1-C5), UNSW for reference -> prints a markdown table.

Old values: results/final/diot_pre_dedup (CSV) and the registry paper/generated/numbers.tex at git revision OLD_REV.
New values: results/final/diot and the working-tree registry.  UNSW: results/final and the working-tree registry.
Usage: python scripts/old_vs_new.py > results/final/diot/old_vs_new_table.md
"""
import io
import re
import subprocess
from pathlib import Path

import pandas as pd

OLD_REV = "1bb43a0"
NEW = Path("results/final/diot")
OLD = Path("results/final/diot_pre_dedup")
UN = Path("results/final")
PAT = re.compile(r"\\detokenize\{([^}]*)\}\\endcsname\{([^}]*)\}")


def reg(text):
    return dict(PAT.findall(text))


reg_new = reg(Path("paper/generated/numbers.tex").read_text(encoding="utf-8"))
reg_old = reg(subprocess.run(["git", "show", f"{OLD_REV}:paper/generated/numbers.tex"], capture_output=True, text=True, check=True).stdout)
lm_old = pd.read_csv(io.StringIO(subprocess.run(["git", "show", f"{OLD_REV}:results/final/long_matched_f1.csv"],
                                                capture_output=True, text=True, check=True).stdout))
lm_new = pd.read_csv("results/final/long_matched_f1.csv")


def f(x, nd=3):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "n/a"
    if isinstance(x, str):
        return x
    return f"{x:.{nd}f}"


def sw(root, rate=100):
    s = pd.read_csv(root / "sweep7/summary.csv")
    r = s[(s.model == "random_forest") & (s.horizon == "7day") & (s.bin_minutes == 10) & (s.device_set == "per_horizon") & (s.rate == rate)].iloc[0]
    return r


def tr(root, rate=100):
    s = pd.read_csv(root / "train_rate_summary.csv")
    return s[(s.dataset == "window") & (s.model == "random_forest") & (s.rate == rate) & (s.bin_minutes == 10.0)].iloc[0]


def t1(root, rate):
    s = pd.read_csv(root / "table1_diot.csv")
    v = s[(s.metric == "single_packet_share_train") & (s.rate == rate)].value
    return float(v.iloc[0]) if len(v) else None


def th(root):
    mae = pd.read_csv(root / "theory/mae.csv").set_index("kind").mae
    ts = pd.read_csv(root / "theory/tstar.csv")
    ts = ts[(ts.device == "ALL") & (ts.N == 100)].set_index("method").tstar_minutes
    cf = pd.read_csv(root / "theory/coverage_fit.csv")
    cf = cf[(cf.device == "ALL") & (cf.N == 100) & (cf["T"] == 1)].iloc[0]
    return mae["packet"], ts["measured_packet"], ts["pred_A"], cf["pred_B"], cf["measured_packet"]


def g(r, k):
    v = r.get(k)
    return float(v) if v not in (None, "") else None


rows = []


def add(claim, what, old, new, unsw, nd=3):
    rows.append((claim, what, f(old, nd), f(new, nd), f(unsw, nd)))


# C1 ---------------------------------------------------------------------------------------------------
o, n, u = sw(OLD), sw(NEW), sw(UN / "round5")
add("C1", "gap to 1:1, 1:100 T=10", o.gap, n.gap, u.gap)
add("C1", "empty-window loss", o.loss_empty, n.loss_empty, u.loss_empty)
add("C1", "share of the gap that is empty windows", o.loss_empty / o.gap, n.loss_empty / n.gap, u.loss_empty / u.gap, 2)
add("C1", "coverage", o.coverage, n.coverage, u.coverage)
add("C1", "covered-window F1", o.covered_F1, n.covered_F1, u.covered_F1)
add("C1", "window F1 (same rate)", o.F1, n.F1, u.F1)
# C2 ---------------------------------------------------------------------------------------------------
o, n, u = tr(OLD), tr(NEW), tr(UN)
add("C2", "window F1, trained on same rate", o.window_f1_same, n.window_f1_same, u.window_f1_same)
add("C2", "window F1, trained on 1:1", o.window_f1_train1, n.window_f1_train1, u.window_f1_train1)
for rate in (1, 10, 100):
    add("C2", f"single-packet flow share (train days), 1:{rate} (%)", t1(OLD, rate), t1(NEW, rate), g(reg_new, f"c2.single_packet.r{rate}"), 1)
# C3 ---------------------------------------------------------------------------------------------------
o, n = th(OLD), th(NEW)
u = tuple(g(reg_new, k) for k in ("c3.mae.packet", "c3.tstar.r100.measured_packet", "c3.tstar.r100.pred_packet", "c3.poisson.r100.t1.pred", "c3.poisson.r100.t1.measured"))
add("C3", "packet-level MAE of predictor A", o[0], n[0], u[0])
add("C3", "T* at 1:100, measured (min)", o[1], n[1], u[1], 1)
add("C3", "T* at 1:100, predicted by A (min)", o[2], n[2], u[2], 1)
add("C3", "coverage at 1:100, T=1, measured", o[4], n[4], u[4])
add("C3", "coverage at 1:100, T=1, predictor B", o[3], n[3], u[3])
oos = pd.read_csv(NEW / "theory/coverage_oos_summary.csv")
oos_un = pd.read_csv(UN / "theory/coverage_oos_summary.csv")
for est in ("pred_A_oos", "pred_A_sampled"):
    pick = lambda d: float(d[(d.metric == "mae_packet") & (d.estimator == est) & (d.N == 0)].value.iloc[0])  # noqa: E731
    rows.append(("C3", f"MAE, {est} (new analysis, no old value)", "n/a", f(pick(oos)), f(pick(oos_un))))
# C4 ---------------------------------------------------------------------------------------------------
for rate in (1, 10, 100):
    for m in ("fixed", "sprt"):
        k = f"diot.t09.r{rate}.{m}"
        ku = f"round5.t09.sprt_low.r{rate}.sprt" if m == "sprt" else f"c4.t09.r{rate}.fixed"  # the keys Section 6 uses for UNSW
        add("C4", f"T_0.9 {m}, 1:{rate} (min)", g(reg_old, k), g(reg_new, k), g(reg_new, ku), 1)
ph_old = pd.read_csv(OLD / "primary_hl.csv").set_index("dataset").loc["diot"]
ph_new = pd.read_csv(UN / "primary_hl.csv").set_index("dataset")
pf_old = pd.read_csv(OLD / "primary_family.csv").set_index("dataset").loc["diot"]
pf_new = pd.read_csv(UN / "primary_family.csv").set_index("dataset")
for key, what, nd in (("hl", "Hodges-Lehmann, all pairs incl. ties", 3), ("hl_lo", "HL bootstrap CI low", 3), ("hl_hi", "HL bootstrap CI high", 3),
                      ("k_improved", "improved", 0), ("k_tied", "tied", 0), ("k_worse", "worse", 0), ("n_devices", "devices", 0),
                      ("t", "matched time t (min)", 1)):
    add("C4", f"primary test, {what}", ph_old[key], ph_new.loc["diot", key], ph_new.loc["unsw", key], nd)
add("C4", "primary test, Holm p", pf_old.p_holm, pf_new.loc["diot", "p_holm"], pf_new.loc["unsw", "p_holm"])
add("C4", "primary test, SPRT threshold at matched time", float(pf_old.method_a.split("@")[1]), float(pf_new.loc["diot", "method_a"].split("@")[1]),
    float(pf_new.loc["unsw", "method_a"].split("@")[1]), 0)
# C5 ---------------------------------------------------------------------------------------------------
ds = lambda d, name: d[(d.dataset == name) & (d.rate == 100)].set_index("horizon")  # noqa: E731
od, nd_, ud = ds(lm_old, "diot"), ds(lm_new, "diot"), ds(lm_new, "unsw")
for h in ("plus0", "test_p1", "test_p8", "test_p9", "test_latest"):
    add("C5", f"SPRT - fixed at 1:100, D-IoT {h}", od.delta_sprt_fixed.get(h), nd_.delta_sprt_fixed.get(h), None)
for h in ("plus0", "test_p1", "test_p2", "test_p4", "test_latest"):
    add("C5", f"SPRT - fixed at 1:100, UNSW {h} (reference)", None, None, ud.delta_sprt_fixed.get(h))
for h in ("plus0", "test_p1", "test_p8", "test_p9", "test_latest"):
    add("C5", f"ECE at 1:100, D-IoT {h}", g(reg_old, f"trackA.diot.cal.r100.{h}.ece"), g(reg_new, f"trackA.diot.cal.r100.{h}.ece"),
        g(reg_new, f"trackA.unsw.cal.r100.{'plus0' if h == 'plus0' else 'test_latest' if h == 'test_latest' else 'test_p1' if h == 'test_p1' else 'test_p2' if h == 'test_p8' else 'test_p4'}.ece"))

print("| claim | quantity | D-IoT before | D-IoT after | UNSW (ref.) |\n|---|---|---:|---:|---:|")
for r in rows:
    print("| " + " | ".join(r) + " |")
