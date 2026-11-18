#!/usr/bin/env python3
"""D-IoT dataset numbers for Section 3 (results/final/diot/table1_diot.csv; long format: metric, rate, value).

7-day window = 2023-07-26..2023-08-01 (train 26-29, val 30, test 31 + 08-01); same definitions as
paper_tables.table1_datasets (packets_in and flows_labelled summed over the export log; label-set size from
the design).  single_packet_share = share of TRAIN-day flows with packets == 1 per rate (the C2 definition).
"""
import pandas as pd

DAYS = [f"2023-07-{d}" for d in (26, 27, 28, 29, 30, 31)] + ["2023-08-01"]
TRAIN = DAYS[:4]
log = pd.read_csv("data/interim/diot/flows/export_log.csv")
log = log[log["day"].isin(DAYS)]
rows = [("window_days", 0, len(DAYS)), ("packets_1to1", 1, int(log.loc[log.rate == 1, "packets_in"].sum()))]
for rate in (1, 10, 100, 1000):
    rows.append(("flows", rate, int(log.loc[log.rate == rate, "flows_labelled"].sum())))
    fr = pd.concat([pd.read_parquet(f"data/interim/diot/flows/rate{rate}/{d}.parquet", columns=["packets"]) for d in TRAIN])
    rows.append(("single_packet_share_train", rate, 100.0 * float((fr["packets"] == 1).mean())))
f1 = pd.concat([pd.read_parquet(f"data/interim/diot/flows/rate1/{d}.parquet", columns=["device"]) for d in TRAIN])
rows.append(("label_set_7day", 0, int((f1["device"].value_counts() >= 20).sum())))  # reference-rate train minimum, 20 flows
pd.DataFrame(rows, columns=["metric", "rate", "value"]).to_csv("results/final/diot/table1_diot.csv", index=False)
print(pd.DataFrame(rows, columns=["metric", "rate", "value"]).to_string(index=False))
