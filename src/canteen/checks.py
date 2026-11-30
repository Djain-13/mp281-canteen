import pandas as pd

TARGET = "plates_sold"

def load():
    return (pd.read_csv("data/raw/train.csv"),
            pd.read_csv("data/raw/holdout_features.csv"),
            pd.read_csv("data/raw/later.csv"))

def main():
    df, hold, later = load()
    print("shape:", df.shape, "\n", df.dtypes, "\n")

    num = df.select_dtypes("number")
    text_cols = [c for c in df.columns
                 if c not in num.columns and c not in ("record_id", "date")]

    print("== 1 LEAK: in train, not in holdout ==")
    extra = [c for c in df.columns if c not in hold.columns and c != TARGET]
    print(extra)
    print(num.corrwith(df[TARGET]).sort_values(), "\n")

    print("== 2 UNIT MIXUP: per-block mean ==")
    print(df.groupby("block")[list(num.columns)].mean().T, "\n")

    print("== 3 SENTINELS: most common values per numeric column ==")
    for c in num.columns:
        print(c, df[c].value_counts().head(3).to_dict(),
              "min", df[c].min(), "max", df[c].max())

    print("\n== 4 DUPLICATES ==")
    print("full-row dupes:", df.duplicated().sum())
    print("record_id dupes:", df["record_id"].duplicated().sum(), "\n")

    print("== 5 STUCK SENSOR: longest run of an identical value, per numeric column ==")
    d = df.sort_values("date").reset_index(drop=True)
    for c in num.columns:
        if c == TARGET:
            continue
        run_id = (d[c] != d[c].shift()).cumsum()
        runs = d.groupby(run_id).agg(val=(c, "first"), n=(c, "size"),
                                     start=("date", "first"), end=("date", "last"))
        print(c, runs.sort_values("n", ascending=False).head(1).to_dict("records"))

    print("\n== 6 TARGET TYPOS: top of sorted target ==")
    print(df[TARGET].sort_values().tail(25).tolist())
    print(df[TARGET].describe(), "\n")

    print("== 7 SPELLING: text columns, train vs later ==")
    for c in text_cols:
        print(c, "TRAIN", df[c].value_counts().to_dict())
        if c in later.columns:
            print(c, "LATER", later[c].value_counts().to_dict())

if __name__ == "__main__":
    main()