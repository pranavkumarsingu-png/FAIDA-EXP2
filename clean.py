from timeit import repeat

import numpy as np
import pandas as pd

NUMERIC_COLUMNS = [
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
    "year",
]


def main():
    raw_df = pd.read_csv("penguins.csv", dtype=str)
    print("Input shape:", raw_df.shape)
    print(raw_df.head(3).to_string(index=False))

    dup_count = raw_df.duplicated().sum()
    print("Exact duplicates:", dup_count)
    df = raw_df.drop_duplicates().copy()

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print("Column             Imported   Converted   Missing")
    for col in df.columns:
        print(
            f"{col:<19}{str(raw_df[col].dtype):<11}"
            f"{str(df[col].dtype):<12}{df[col].isna().sum()}"
        )

    # Keep only rows with measured values; preserve rows missing sex.
    df = df.dropna(subset=NUMERIC_COLUMNS + ["species", "island"]).copy()
    df["sex"] = df["sex"].fillna("Unknown")
    df["year"] = df["year"].astype(int)
    assert not df.isna().any().any()

    print("Clean shape:", df.shape)
    print("Unknown sex:", (df["sex"] == "Unknown").sum())

    body_mass_g = df["body_mass_g"].to_numpy(dtype=float)

    def convert_with_loop():
        values = []
        for grams in body_mass_g:
            values.append(grams / 1000.0)
        return np.array(values)

    def convert_vectorized():
        return body_mass_g / 1000.0

    df["mass_kg"] = convert_vectorized()
    np.testing.assert_allclose(convert_with_loop(), df["mass_kg"])
    print("Matching conversions:", len(body_mass_g))

    for func in (convert_with_loop, convert_vectorized):
        timings = repeat(func, number=1000, repeat=5)
        us_per_call = min(timings) * 1000
        print(f"{func.__name__}: {us_per_call:.3f} us per call")

    heavy_df = df.loc[df["mass_kg"] >= 4.0].sort_values(
        by=["mass_kg", "bill_length_mm"], ascending=[False, True]
    )
    print("Birds weighing at least 4 kg:", len(heavy_df))
    print(
        heavy_df[["species", "island", "year", "mass_kg"]]
        .head(5)
        .to_string(index=False)
    )

    species_summary = (
        df.groupby("species")
        .agg(
            birds=("mass_kg", "size"),
            mean_kg=("mass_kg", "mean"),
            min_kg=("mass_kg", "min"),
            max_kg=("mass_kg", "max"),
        )
        .sort_values("mean_kg", ascending=False)
        .round(3)
    )
    print(species_summary.to_string())

    df.to_csv("clean_penguins.csv", index=False)
    heavy_df.to_csv("heavy_penguins.csv", index=False)
    species_summary.to_csv("species_summary.csv")


if __name__ == "__main__":
    main()
