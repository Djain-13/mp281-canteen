import pandas as pd

from src.canteen.clean import clean


def make_df():
    return pd.DataFrame({
        "record_id": ["a", "a", "b", "c"],
        "students_on_campus": [3000, 3000, -999, 3200],
        "day_type": ["Saturday", "Saturday", " weekday", "hol."],
        "block": ["A-Block", "A-Block", "Hostel", "B-Block"],
    })


def test_duplicates_removed():
    assert len(clean(make_df())) == 3


def test_spellings_and_sentinel_fixed():
    out = clean(make_df())
    assert set(out["day_type"]) == {"saturday", "weekday", "holiday"}
    assert (out["students_on_campus"] > 0).all()