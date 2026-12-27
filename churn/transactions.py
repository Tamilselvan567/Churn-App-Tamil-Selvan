"""Turn purchase / activity logs (many rows per customer) into a churn training table."""
from __future__ import annotations

import pandas as pd

from .engine import _parse_dates


def _features(log: pd.DataFrame, end: pd.Timestamp, window: pd.Timedelta) -> pd.DataFrame:
    part = log[(log["date"] <= end) & (log["date"] > end - window)]
    g = part.groupby("id")
    out = pd.DataFrame({
        "Days since last activity": (end - g["date"].max()).dt.days,
        "Days since first activity": (end - g["date"].min()).dt.days,
        "Number of activities": g.size(),
        "Active days": part.assign(day=part["date"].dt.normalize()).groupby("id")["day"].nunique(),
    })
    out["Average gap (days)"] = ((out["Days since first activity"] - out["Days since last activity"])
                                 / (out["Active days"] - 1).where(out["Active days"] > 1))
    recent = part[part["date"] > end - window / 4]
    out["Share of activity that is recent"] = (recent.groupby("id").size()
                                               .reindex(out.index, fill_value=0) / out["Number of activities"])
    if "amount" in part:
        out["Total amount"] = g["amount"].sum()
        out["Average amount"] = g["amount"].mean()
    return out


def build(df: pd.DataFrame, id_col: str, date_col: str, amount_col: str | None = None,
          inactive_days: int = 90) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (history with a Churn column, current customers to score).

    Churn = no activity during the last `inactive_days`. Features for history come only
    from before that period, so the model never sees the answer.
    """
    chosen = [c for c in (id_col, date_col, amount_col) if c]
    if len(set(chosen)) != len(chosen):
        raise ValueError("Choose different columns for customer, date and amount.")
    if pd.api.types.is_numeric_dtype(df[date_col]):
        raise ValueError(f"'{date_col}' is a number, not a date.")
    dates = _parse_dates(df[date_col])
    if dates.notna().mean() < 0.9:
        raise ValueError(f"Fewer than 90% of the values in '{date_col}' are readable dates.")
    if getattr(dates.dt, "tz", None) is not None:
        dates = dates.dt.tz_localize(None)
    log = pd.DataFrame({"id": df[id_col], "date": dates})
    if amount_col:
        log["amount"] = pd.to_numeric(df[amount_col], errors="coerce")
    log = log.dropna(subset=["id", "date"])
    end = log["date"].max()
    cutoff = end - pd.Timedelta(days=inactive_days)
    window = cutoff - log["date"].min() + pd.Timedelta(days=1)
    if window < pd.Timedelta(days=inactive_days):
        span = (end - log["date"].min()).days
        raise ValueError(f"The history covers {span} days. It needs at least {2 * inactive_days} "
                         "for this inactivity period.")
    history = _features(log, cutoff, window)
    later = set(log.loc[log["date"] > cutoff, "id"])
    history["Churn"] = ["No" if i in later else "Yes" for i in history.index]
    current = _features(log, end, window)
    return (history.rename_axis("Customer").reset_index(),
            current.rename_axis("Customer").reset_index())
