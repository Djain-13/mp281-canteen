import pandas as pd

SENTINEL_COL = "students_on_campus"
SENTINEL = -999
DAY_MAP = {"sat": "saturday", "wee": "weekday", "hol": "holiday"}

def clean(df):
    df = df.copy()
    df = df.drop_duplicates()                       # 59 extra copies
    day = df["day_type"].str.strip().str.lower()    # spelling variants
    df["day_type"] = day.str[:3].map(DAY_MAP)
    df["block"] = df["block"].str.strip()
    df[SENTINEL_COL] = df[SENTINEL_COL].mask(df[SENTINEL_COL] == SENTINEL)
    df[SENTINEL_COL] = df[SENTINEL_COL].fillna(df[SENTINEL_COL].median())
    assert df["day_type"].notna().all(), "unmapped day_type spelling"
    return df