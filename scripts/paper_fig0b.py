#!/usr/bin/env python3
r"""Fig 0b: one UNSW device, one 30-min stretch at 1:100, from real data.

Rows: every packet of the device (rate 1), the packets kept by the 1-in-100 sampler, the exported flows (bar from first to
last packet, then the idle timeout until export) and the decisions of first-flow and of the SPRT.  A 10-min window without
an exported flow is shaded.  The episode is picked automatically: an episode of a device with an empty first window, a first
flow within 30 min and an SPRT decision within 30 min.  The SPRT decision time is read from the Round-5 episode dump after
the episode starts are rebuilt exactly as run_round5_episodes.py does (checked: the rebuilt per-device episode counts must
equal the dump's).  Usage: python scripts/paper_fig0b.py [device]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_style as style  # noqa: E402

D = Path("data/interim/final")
TEST_DAYS = ["2016-11-23", "2016-11-24"]
IDLE_MS = 120_000
CAP_MS = 240 * 60_000
STEP_MS = 10 * 60_000
BLUE, BLACK, GREY = "#0072B2", "#000000", "#7F7F7F"  # SPRT / first flow colours of the shared map
SPRT_THRESHOLD = 5.0  # the primary SPRT threshold


def load_flows(rate: int) -> pd.DataFrame:
    frames = [pd.read_parquet(D / f"flows/rate{rate}/{d}.parquet", columns=["device", "flow_start_ms", "flow_end_ms", "packets"]) for d in TEST_DAYS]
    f = pd.concat(frames, ignore_index=True)
    f["avail_ms"] = f.flow_end_ms + IDLE_MS
    return f


def episode_starts(avail1: pd.DataFrame) -> dict[str, np.ndarray]:
    import datetime as dt

    first = dt.datetime.fromisoformat(TEST_DAYS[0]).replace(tzinfo=dt.UTC)
    end = dt.datetime.fromisoformat(TEST_DAYS[-1]).replace(tzinfo=dt.UTC) + dt.timedelta(days=1)
    g0, g1 = int(first.timestamp() * 1000), int(end.timestamp() * 1000)
    cand = np.arange(g0, g1, STEP_MS)
    usable = cand[cand + CAP_MS <= g1]
    out = {}
    for dev, g in avail1.groupby("device"):
        a = np.sort(g.avail_ms.to_numpy())
        keep = [s for s in usable if np.searchsorted(a, s + CAP_MS, side="left") > np.searchsorted(a, s, side="left")]
        out[str(dev)] = np.asarray(keep, dtype="int64")
    return out


def main() -> int:
    want = sys.argv[1] if len(sys.argv) > 1 else None
    f1 = load_flows(1)
    f100 = load_flows(100)
    starts = episode_starts(f1)
    ep = pd.read_parquet(D / "round5/episodes_7day_r100.parquet")
    sp = ep[(ep.method == "sprt") & (ep.param.astype(str) == str(int(SPRT_THRESHOLD))) & (ep.seed == 0)]
    ff = ep[(ep.method == "first_flow") & (ep.seed == 0)]
    n_dump = sp.groupby("device").size()
    for dev in starts:
        if dev in n_dump.index and len(starts[dev]) != n_dump[dev]:
            print(f"episode count mismatch for {dev}: rebuilt {len(starts[dev])} vs dump {n_dump[dev]}")
    pk = pd.read_parquet(D / "packets/packets.parquet")
    pk = pk[pk.day.isin(TEST_DAYS)]
    best = None
    for dev in ([want] if want else sorted(starts)):
        if dev not in n_dump.index or len(starts[dev]) != n_dump[dev]:
            continue
        s_dev = sp[sp.device == dev].sort_values("episode_id")
        f_dev = ff[ff.device == dev].sort_values("episode_id")
        fl = f100[f100.device == dev].sort_values("avail_ms")
        for i, s in enumerate(starts[dev]):
            t_sprt = float(s_dev.decision_time_min.iloc[i])
            t_ff = float(f_dev.decision_time_min.iloc[i])
            win_empty = not ((fl.avail_ms >= s) & (fl.avail_ms < s + STEP_MS)).any()
            if win_empty and t_ff <= 25 and t_sprt <= 30 and t_sprt > t_ff:
                score = abs(t_sprt - 20) + abs(t_ff - 14)
                if best is None or score < best[0]:
                    best = (score, dev, int(s), t_ff, t_sprt)
    if best is None:
        raise SystemExit("no suitable episode found")
    _, dev, s, t_ff, t_sprt = best
    print("episode:", dev, pd.to_datetime(s, unit="ms", utc=True), "first flow", t_ff, "SPRT", t_sprt)
    p = pk[(pk.src_device == dev) | (pk.dst_device == dev)]
    ts = (p.ts.to_numpy() * 1000).astype("int64")
    sel = (ts >= s) & (ts < s + 30 * 60_000)
    kept = (p.idx.to_numpy() % 100 == 0) & sel
    x_all = (ts[sel] - s) / 60_000
    x_kept = (ts[kept] - s) / 60_000
    fl = f100[(f100.device == dev) & (f100.avail_ms >= s) & (f100.flow_start_ms < s + 30 * 60_000)]

    fig, ax = plt.subplots(figsize=(style.FULL, 2.7))
    for k in range(3):
        if not ((f100.device == dev) & (f100.avail_ms >= s + k * STEP_MS) & (f100.avail_ms < s + (k + 1) * STEP_MS)).any():
            ax.axvspan(k * 10, (k + 1) * 10, color="#DCE6F2", zorder=0)
            ax.text(k * 10 + 5, 3.6, "empty window", ha="center", va="center", fontsize=8, color=BLACK)
        ax.axvline(k * 10, color=GREY, lw=0.6, ls=":")
    ax.axvline(30, color=GREY, lw=0.6, ls=":")
    ax.vlines(x_all, 2.8, 3.2, color=GREY, lw=0.5)
    ax.vlines(x_kept, 2.5, 3.5, color=BLACK, lw=1.4)
    for r in fl.itertuples():
        a, b, e = (r.flow_start_ms - s) / 60_000, (r.flow_end_ms - s) / 60_000, (r.avail_ms - s) / 60_000
        ax.plot([a, b], [1.9, 1.9], color=BLUE, lw=3, solid_capstyle="butt")
        ax.plot([b, e], [1.9, 1.9], color=BLUE, lw=1, ls="--")
        ax.plot([e], [1.9], marker="v", color=BLUE, ms=5)
    ax.axvline(t_ff, color=BLACK, lw=1.2, ymax=0.8)
    ax.annotate("first flow decides", (t_ff, 0.85), xytext=(-14, 0), textcoords="offset points", ha="right", va="center", fontsize=9)
    ax.axvline(t_sprt, color=BLUE, lw=1.6, ymax=0.8)
    ax.annotate("SPRT decides", (t_sprt, 0.85), xytext=(5, 0), textcoords="offset points", ha="left", va="center", fontsize=9)
    ax.set_yticks([3.0, 1.9])
    ax.set_yticklabels(["packets\n(kept: black)", "exported\nflows"])
    ax.set_ylim(0, 4.0)
    ax.set_xlim(-0.5, 30.5)
    ax.set_xlabel("minutes after the start of the episode")
    ax.grid(False)
    style.save(fig, "fig0b_timeline", Path("paper/figures"))
    Path("paper/figures/fig0b_timeline.txt").write_text(
        f"device {dev}\nepisode start {pd.to_datetime(s, unit='ms', utc=True)}\nfirst flow {t_ff:.2f} min\nSPRT (threshold {SPRT_THRESHOLD}) {t_sprt:.2f} min\n"
        f"packets in 30 min {int(sel.sum())}, kept {int(kept.sum())}, exported flows {len(fl)}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
