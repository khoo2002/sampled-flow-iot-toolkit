"""Device x day availability matrix and long-horizon design search (Task G part 1).

Everything here is pure: the only function that touches the disk is
:func:`load_coverage`, which reads the packet-per-device-per-day CSV.  The
matrix and the design search operate on plain pandas frames so they can be
tested on tiny synthetic data.
"""

from __future__ import annotations

import datetime as dt
import itertools
from pathlib import Path
from typing import Any

import pandas as pd

# The "latest" horizon name, used for the most recent test week.
LATEST = "latest"


def _as_date(value: str | dt.date) -> dt.date:
    """Return a :class:`datetime.date` from an ISO string or a date."""
    return dt.date.fromisoformat(value) if isinstance(value, str) else value


def load_coverage(path: str | Path, first_valid_day: str | dt.date) -> pd.DataFrame:
    """Load ``device,day,packets`` coverage, dropping bogus early days.

    Returns a frame with columns ``device``, ``day`` (a ``datetime.date``) and
    ``packets`` (int).  Rows whose day is before ``first_valid_day`` are
    removed: they are bad timestamps such as ``1970-07-14``.
    """
    first = _as_date(first_valid_day)
    frame = pd.read_csv(path, usecols=["device", "day", "packets"])
    # Normalise the day column to plain dates so it can be compared and used
    # as a matrix column label.
    frame["day"] = pd.to_datetime(frame["day"]).dt.date
    frame = frame[frame["day"] >= first]
    frame["packets"] = frame["packets"].astype(int)
    return frame.reset_index(drop=True)


def availability_matrix(coverage: pd.DataFrame, min_packets: int) -> pd.DataFrame:
    """Build the wide device x day packet-count matrix.

    Index is the sorted device list; columns are EVERY calendar day from the
    first to the last valid day.  A device/day with no row gets 0 packets.
    ``min_packets`` is accepted so callers pass one threshold everywhere, but
    the matrix always keeps raw counts; :func:`presence` applies the cutoff.
    """
    del min_packets  # raw counts are kept; the threshold is applied by presence()
    days = pd.date_range(coverage["day"].min(), coverage["day"].max(), freq="D").date
    devices = sorted(coverage["device"].unique())
    # Sum duplicate device/day rows (there should be none, but be safe).
    pivot = coverage.pivot_table(
        index="device", columns="day", values="packets", aggfunc="sum", fill_value=0
    )
    matrix = pivot.reindex(index=devices, columns=days, fill_value=0).fillna(0)
    return matrix.astype(int)


def presence(matrix: pd.DataFrame, min_packets: int) -> pd.DataFrame:
    """Return a boolean ``device is present`` frame from the packet matrix."""
    return matrix >= min_packets


def _add_months(day: dt.date, months: int) -> dt.date:
    """Shift a date by whole months, clamping the day-of-month if needed."""
    index = day.month - 1 + months
    year = day.year + index // 12
    month = index % 12 + 1
    # Clamp: e.g. Jan 31 + 1 month -> Feb 28/29.
    last = (dt.date(year + month // 12, month % 12 + 1, 1) - dt.timedelta(days=1)).day
    return dt.date(year, month, min(day.day, last))


def _days_of_month(month: str) -> list[dt.date]:
    """Return every calendar day of a ``YYYY-MM`` month, in order."""
    year, mon = (int(part) for part in month.split("-"))
    first = dt.date(year, mon, 1)
    span = (_add_months(first, 1) - first).days
    return [first + dt.timedelta(days=i) for i in range(span)]


def train_devices(presence: pd.DataFrame, month: str, min_days: int) -> list[str]:
    """Devices present on at least ``min_days`` days of a ``YYYY-MM`` month."""
    days = [day for day in _days_of_month(month) if day in presence.columns]
    if not days:
        return []
    counts = presence[days].sum(axis=1)
    return sorted(counts[counts >= min_days].index.tolist())


def week_devices(
    presence: pd.DataFrame, start_day: dt.date, week_days: int, min_week_days: int
) -> set[str]:
    """Devices present on at least ``min_week_days`` days of a week."""
    days = [start_day + dt.timedelta(days=i) for i in range(week_days)]
    known = [day for day in days if day in presence.columns]
    if not known:
        return set()
    counts = presence[known].sum(axis=1)
    return set(counts[counts >= min_week_days].index.tolist())


def candidate_weeks(
    presence: pd.DataFrame,
    nominal_start: dt.date,
    radius_days: int,
    week_days: int,
    earliest_allowed: dt.date,
) -> list[dt.date]:
    """Week starts within +/- ``radius_days`` of ``nominal_start``.

    A candidate is kept only when its full week lies inside the capture (all
    days are matrix columns) and it starts on or after ``earliest_allowed``,
    which is the first day after the training month.
    """
    first_col = presence.columns.min()
    last_col = presence.columns.max()
    starts: list[dt.date] = []
    for offset in range(-radius_days, radius_days + 1):
        start = nominal_start + dt.timedelta(days=offset)
        end = start + dt.timedelta(days=week_days - 1)
        if start < earliest_allowed:
            continue
        if start < first_col or end > last_col:
            continue
        starts.append(start)
    return starts


def _weeks_overlap(starts: list[dt.date], week_days: int) -> bool:
    """True when two weeks of length ``week_days`` share at least one day."""
    for first, second in itertools.combinations(sorted(starts), 2):
        if (second - first).days < week_days:
            return True
    return False


def _score_weeks(
    presence: pd.DataFrame,
    starts: list[dt.date],
    train: set[str],
    week_days: int,
    min_week_days: int,
) -> list[tuple[dt.date, set[str]]]:
    """Pair each week start with its devices that are also training devices."""
    return [
        (start, week_devices(presence, start, week_days, min_week_days) & train) for start in starts
    ]


def _top_k(
    scored: list[tuple[dt.date, set[str]]], nominal_start: dt.date, top_k: int
) -> list[tuple[dt.date, set[str]]]:
    """Keep the ``top_k`` weeks by device count, ties closer to nominal."""
    ranked = sorted(scored, key=lambda item: (-len(item[1]), abs((item[0] - nominal_start).days)))
    return ranked[:top_k]


def _joint_best(
    candidate_sets: dict[str, list[tuple[dt.date, set[str]]]],
    nominal_starts: dict[str, dt.date],
    week_days: int,
) -> tuple[set[str], dict[str, dt.date]] | None:
    """Best non-overlapping combo: maximise survivors, then minimise distance.

    Returns the surviving device set and the chosen start per horizon, or
    ``None`` when no combination of non-overlapping weeks exists.
    """
    labels = list(candidate_sets)
    if any(not candidate_sets[label] for label in labels):
        return None
    best_key: tuple[int, int] | None = None
    best: tuple[set[str], dict[str, dt.date]] | None = None
    for combo in itertools.product(*(candidate_sets[label] for label in labels)):
        starts = [item[0] for item in combo]
        if _weeks_overlap(starts, week_days):
            continue
        survivors: set[str] | None = None
        for _, devs in combo:
            survivors = devs if survivors is None else survivors & devs
        survivors = survivors if survivors is not None else set()
        distance = sum(
            abs((item[0] - nominal_starts[label]).days)
            for item, label in zip(combo, labels, strict=True)
        )
        key = (-len(survivors), distance)
        if best_key is None or key < best_key:
            best_key = key
            best = (
                survivors,
                {label: item[0] for item, label in zip(combo, labels, strict=True)},
            )
    return best


def _latest_candidates(
    presence: pd.DataFrame,
    nominal: dt.date,
    last_day: dt.date,
    lookback: int,
    week_days: int,
    earliest_allowed: dt.date,
) -> list[dt.date]:
    """Week starts in the last ``lookback`` days, ending at or before ``last_day``."""
    earliest = max(last_day - dt.timedelta(days=lookback), earliest_allowed)
    starts: list[dt.date] = []
    day = earliest
    while day <= nominal:
        if day + dt.timedelta(days=week_days - 1) <= last_day and day in presence.columns:
            starts.append(day)
        day += dt.timedelta(days=1)
    return starts


def _horizon_labels(cfg: dict[str, Any]) -> list[str]:
    """Horizon labels in order: ``+k`` per candidate month, then ``latest``."""
    return [f"+{k}" for k in cfg["horizons_months"]] + [LATEST]


def propose_design(presence: pd.DataFrame, train_month: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Search for a train month + test-week design that keeps the most devices.

    For each horizon we keep the ``top_k_per_horizon`` candidate weeks (scored
    by devices that are also present in the training month, ties closer to the
    nominal date).  We then try EVERY combination of one candidate per horizon,
    reject combinations where two weeks overlap, and pick the one maximising
    the number of devices present in the training month AND in every test week
    (ties: smaller total distance from the nominal dates).  We also report the
    best week per horizon ignoring the others, and a "drop one horizon" table.
    """
    week_days = int(cfg["week_days"])
    min_week_days = int(cfg["min_week_days"])
    top_k = int(cfg["top_k_per_horizon"])
    train = set(train_devices(presence, train_month, int(cfg["min_train_days"])))

    month_start = _days_of_month(train_month)[0]
    earliest_allowed = _add_months(month_start, 1)  # first day after training month
    last_capture_day = presence.columns.max()

    labels = _horizon_labels(cfg)
    nominal_starts: dict[str, dt.date] = {}
    candidate_sets: dict[str, list[tuple[dt.date, set[str]]]] = {}
    best_alone: dict[str, Any] = {}

    for label in labels:
        if label == LATEST:
            # The latest week should end as close as possible to the last day.
            nominal = last_capture_day - dt.timedelta(days=week_days - 1)
            starts = _latest_candidates(
                presence,
                nominal,
                last_capture_day,
                int(cfg["latest_lookback_days"]),
                week_days,
                earliest_allowed,
            )
        else:
            k = int(label[1:])
            nominal = _add_months(month_start, k) + dt.timedelta(days=14)
            starts = candidate_weeks(
                presence, nominal, int(cfg["search_radius_days"]), week_days, earliest_allowed
            )
        nominal_starts[label] = nominal
        scored = _score_weeks(presence, starts, train, week_days, min_week_days)
        candidate_sets[label] = _top_k(scored, nominal, top_k)
        if candidate_sets[label]:
            start, devs = candidate_sets[label][0]
            best_alone[label] = {
                "start": start,
                "end": start + dt.timedelta(days=week_days - 1),
                "n_devices": len(devs),
                "devices": sorted(devs),
            }
        else:
            best_alone[label] = {"start": None, "end": None, "n_devices": 0, "devices": []}

    joint = _joint_best(candidate_sets, nominal_starts, week_days)
    survivors: set[str] = set()
    chosen: dict[str, dt.date] = {}
    if joint is not None:
        survivors, chosen = joint

    weeks: dict[str, Any] = {}
    for label in labels:
        start = chosen.get(label)
        if start is None:
            weeks[label] = None
            continue
        devs = week_devices(presence, start, week_days, min_week_days) & train
        weeks[label] = {
            "start": start,
            "end": start + dt.timedelta(days=week_days - 1),
            "nominal_start": nominal_starts[label],
            "offset_days": (start - nominal_starts[label]).days,
            "n_devices": len(devs),
            "devices": sorted(devs),
        }

    # "Drop one horizon": recompute the joint search without each horizon so the
    # owner can see which horizon costs the most devices.
    drop_one: dict[str, Any] = {}
    for label in labels:
        reduced = {key: value for key, value in candidate_sets.items() if key != label}
        result = _joint_best(reduced, nominal_starts, week_days)
        count = 0 if result is None else len(result[0])
        drop_one[label] = {
            "n_survivors": count,
            "survivors": [] if result is None else sorted(result[0]),
        }

    return {
        "train_month": train_month,
        "train_devices": sorted(train),
        "weeks": weeks,
        "survivors": sorted(survivors),
        "n_survivors": len(survivors),
        "best_alone": best_alone,
        "drop_one": drop_one,
    }
