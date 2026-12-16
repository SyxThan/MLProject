import pandas as pd

from src.data.prepare import assign_split, calendar_frame, select_network
from src.utils.config import load_config


def test_splits_contiguous_and_cover_data():
    cfg = load_config()
    s = list(cfg["splits"].values())
    assert s[0]["start"] == cfg["data"]["start_date"]
    assert s[-1]["end"] == cfg["data"]["end_date"]
    for a, b in zip(s, s[1:]):
        assert pd.Timestamp(a["end"]) + pd.Timedelta(days=1) == pd.Timestamp(b["start"])
    dates = pd.Series(pd.date_range(cfg["data"]["start_date"], cfg["data"]["end_date"]))
    assert assign_split(dates, cfg["splits"]).notna().all()


def test_gb_holidays_present():
    cal = calendar_frame("1996-12-20", "1997-01-05").set_index("date")
    assert cal.loc["1996-12-25", "is_holiday_gb"] == 1
    assert cal.loc["1996-12-24", "days_to_holiday"] == 1


def test_network_selection_ignores_post_train_data():
    dates = pd.date_range("2000-01-01", periods=60)
    rows = []
    for i in range(12):
        for j, d in enumerate(dates):
            rows.append((f"T{i}", d, 10 + (i + 1) * (j % 7)))
    df = pd.DataFrame(rows, columns=["atm_id", "date", "y"])
    a = select_network(df, 8, "2000-01-31", seed=42)
    df2 = df.copy()
    df2.loc[df2["date"] > "2000-01-31", "y"] = 999.0
    b = select_network(df2, 8, "2000-01-31", seed=42)
    assert a["atm_id"].tolist() == b["atm_id"].tolist()
    assert len(a) == 8 and a["cv_quartile"].value_counts().eq(2).all()
