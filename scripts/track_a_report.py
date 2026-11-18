#!/usr/bin/env python3
"""Track A report: calibration + temperature-SPRT comparison, both datasets -> results/final/track_a_report.md"""
import pandas as pd


def md(df, index=True):
    if index:
        df = df.reset_index()
    df.columns = [" ".join(map(str, c)).strip() if isinstance(c, tuple) else str(c) for c in df.columns]
    rows = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)

D = {"D-IoT": "results/final/diot/track_a", "UNSW": "results/final/track_a_unsw"}
out = ["# Track A diagnostics (calibration, temperature-scaled SPRT)", "",
       "Flow-level RF probabilities, long horizon, seeds 0-2. ECE: 15 equal-width bins on max-prob. "
       "Temperature fitted on the training-period validation split only; SPRT thresholds unchanged (pre-declared, no tuning).", ""]
for ds, p in D.items():
    cal = pd.read_csv(f"{p}/calibration.csv")
    out += [f"## {ds}: calibration", "", "| rate | horizon | variant | ECE | mean max-prob | accuracy | n flows |", "|---|---|---|---|---|---|---|"]
    for r in cal.itertuples():
        out.append(f"| 1:{r.rate} | {r.horizon} | {r.variant} | {r.ece:.3f} | {r.mean_max_prob:.3f} | {r.accuracy:.3f} | {int(r.n_flows)} |")
    fit = pd.read_csv(f"{p}/temperature_fit.csv").groupby("rate")[["T", "val_ece_raw", "val_ece_T"]].mean()
    out += ["", f"Fitted temperature (mean of 3 seeds) and validation ECE:", "", md(fit.round(3)), ""]
    t = pd.read_csv(f"{p}/temperature.csv")
    piv = t.pivot_table(index=["rate", "horizon", "threshold"], columns="variant",
                        values=["macro_f1", "mean_time_minutes"])
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv.reset_index()
    piv["dF1"] = piv["macro_f1_temp"] - piv["macro_f1_raw"]
    piv["dTime"] = piv["mean_time_minutes_temp"] - piv["mean_time_minutes_raw"]
    piv.to_csv(f"{p}/temperature_vs_raw.csv", index=False)
    s = piv.groupby("rate")[["dF1", "dTime"]].agg(["mean", "min", "max"]).round(3)
    out += [f"## {ds}: temperature-SPRT minus raw SPRT (all thresholds and horizons)", "", md(s), "",
            "Per rate/horizon at threshold 5:", "",
            piv[piv.threshold == 5][["rate", "horizon", "macro_f1_raw", "macro_f1_temp", "dF1",
                                     "mean_time_minutes_raw", "mean_time_minutes_temp"]].round(3).pipe(md, index=False), ""]
open("results/final/track_a_report.md", "w", encoding="utf-8").write("\n".join(out))
print("\n".join(out)[:200]); 
