#!/usr/bin/env python3
"""UNSW 7-day window numbers for Section 3 (results/final/table1_unsw.csv; same long format as table1_diot.csv).

Same definitions as paper_tables.table1_datasets (packets_in and flows_labelled summed over the export log)."""
import pandas as pd

DAYS = [f"2016-11-{d}" for d in range(18, 25)]
log = pd.read_csv("data/interim/final/flows/export_log.csv")
log = log[log["day"].isin(DAYS)]
rows = [("packets_1to1", 1, int(log.loc[log.rate == 1, "packets_in"].sum()))]
for rate in (1, 10, 100, 1000):
    rows.append(("flows", rate, int(log.loc[log.rate == rate, "flows_labelled"].sum())))
pd.DataFrame(rows, columns=["metric", "rate", "value"]).to_csv("results/final/table1_unsw.csv", index=False)
print(rows)
