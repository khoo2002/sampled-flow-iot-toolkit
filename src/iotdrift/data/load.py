"""Load the exported flow parquet files for a rate and a list of days."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_flows(out_dir: str | Path, rate: int, days: list[str]) -> pd.DataFrame:
    """Concatenate the per-day flow files for ``rate`` and return them.

    Raises ``FileNotFoundError`` when any requested day file is missing, so a
    typo in a config day list fails loudly instead of silently dropping data.
    """
    paths = [Path(out_dir) / f"rate{rate}" / f"{day}.parquet" for day in days]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("missing flow parquet files:\n" + "\n".join(missing))
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)
