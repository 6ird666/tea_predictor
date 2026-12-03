"""Generate a brewing-condition tea dataset from the local caffeine.csv file."""

from pathlib import Path

import numpy as np
import pandas as pd


TEA_TYPES = ["Green", "Black", "Oolong", "White", "Matcha"]


def classify_tea(drink_name: str) -> str:
    """Map a drink name to one of the five modelling tea types."""
    name = str(drink_name).lower()

    if "matcha" in name:
        return "Matcha"
    if "oolong" in name:
        return "Oolong"
    if "white tea" in name or "white" in name:
        return "White"
    if any(keyword in name for keyword in ("green", "sencha", "jasmine", "yellow")):
        return "Green"
    if any(keyword in name for keyword in ("black", "chai", "iced tea", "sweet tea", "cold brew tea")):
        return "Black"

    # Ambiguous iced tea, kombucha, herbal tea, and generic tea rows use a
    # conventional black-tea-style baseline.
    return "Black"


def extract_anchor_bases(tea_df: pd.DataFrame) -> dict[str, float]:
    """Derive maximum standardized caffeine per gram for each tea type."""
    standardized = (
        tea_df["Caffeine (mg)"].to_numpy(dtype=float)
        / tea_df["Volume (ml)"].to_numpy(dtype=float)
        * 200.0
        / 2.5
    )
    tea_df = tea_df.copy()
    tea_df["standard_caff_mg_per_g"] = standardized

    bases: dict[str, float] = {}
    fallback = float(np.nanmedian(standardized))

    for tea_type in TEA_TYPES:
        values = tea_df.loc[
            tea_df["tea_type"] == tea_type,
            "standard_caff_mg_per_g",
        ].dropna()
        bases[tea_type] = float(values.max()) if not values.empty else fallback

    # Guard against implausible or zero anchors.
    if not np.isfinite(fallback) or fallback <= 0:
        fallback = 10.0
    for tea_type, value in bases.items():
        if not np.isfinite(value) or value <= 0:
            bases[tea_type] = fallback

    return bases


def main() -> None:
    np.random.seed(42)

    base_dir = Path(__file__).resolve().parent
    source_path = base_dir / "caffeine.csv"
    output_path = base_dir / "tea_caffeine_tannin_train.csv"

    if not source_path.exists():
        raise FileNotFoundError(f"Source data not found: {source_path}")

    raw = pd.read_csv(source_path)
    required = {"drink", "Volume (ml)", "Caffeine (mg)", "type"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    tea = raw.loc[raw["type"].astype(str).str.strip().str.casefold() == "tea"].copy()
    tea["Volume (ml)"] = pd.to_numeric(tea["Volume (ml)"], errors="coerce")
    tea["Caffeine (mg)"] = pd.to_numeric(tea["Caffeine (mg)"], errors="coerce")
    tea = tea.dropna(subset=["drink", "Volume (ml)", "Caffeine (mg)"])
    tea = tea.loc[(tea["Volume (ml)"] > 0) & (tea["Caffeine (mg)"] >= 0)].copy()
    tea["tea_type"] = tea["drink"].map(classify_tea)

    tea_count = len(tea)
    base_caff_per_g = extract_anchor_bases(tea)

    n_rows = 3000
    tea_types = np.random.choice(TEA_TYPES, size=n_rows)
    temp_c = np.random.randint(60, 101, size=n_rows)
    steep_sec = np.random.choice(np.arange(30, 301, 5), size=n_rows)
    water_ml = np.random.choice(np.arange(150, 501, 10), size=n_rows)
    leaf_g = np.random.randint(15, 61, size=n_rows).astype(float) / 10.0
    infusion_num = np.random.choice([1, 2, 3], size=n_rows)

    anchors = np.array([base_caff_per_g[t] for t in tea_types], dtype=float)

    # Higher temperature gives a larger first-order extraction rate.
    k_c = 0.0040 + 0.00012 * (temp_c - 60.0)
    decay_c = np.where(infusion_num == 1, 1.0,
                       np.where(infusion_num == 2, 0.45, 0.20))

    # More water modestly improves extracted mass while preserving the
    # intended dependence on leaf amount, temperature, time, and re-infusion.
    water_efficiency = np.clip(0.90 + 0.0005 * (water_ml - 150.0), 0.90, 1.075)
    c_max = anchors * leaf_g * water_efficiency
    caffeine_mg = c_max * decay_c * (1.0 - np.exp(-k_c * steep_sec))
    caffeine_mg *= np.random.normal(loc=1.0, scale=0.03, size=n_rows)

    # Relative tannin/caffeine potential by tea category. Matcha remains
    # somewhat more tannin-rich because of the suspended whole-leaf powder.
    tannin_ratio = np.array([
        {"Green": 1.05, "Black": 1.25, "Oolong": 0.95,
         "White": 0.65, "Matcha": 1.10}[t]
        for t in tea_types
    ], dtype=float)

    # Low temperatures extract tannin slowly; 85 C and above trigger a strong
    # temperature boost. Rate is also faster as the temperature rises further.
    k_t = 0.0025 + 0.00010 * (temp_c - 60.0)
    k_t[temp_c >= 75] += 0.0015
    k_t[temp_c >= 85] += 0.0035

    low_temp_factor = np.where(temp_c <= 75, 0.80 + 0.004 * (temp_c - 60.0), 1.0)
    high_temp_boost = np.where(temp_c >= 85, 1.0 + 0.055 * (temp_c - 85.0), 1.0)
    tannin_extract_fraction = 1.0 - np.exp(-k_t * steep_sec)
    tannin_decay = np.where(infusion_num == 1, 1.0,
                            np.where(infusion_num == 2, 0.55, 0.25))

    tannin_mg = (
        c_max
        * tannin_ratio
        * tannin_extract_fraction
        * low_temp_factor
        * high_temp_boost
        * tannin_decay
    )
    tannin_mg *= np.random.normal(loc=1.0, scale=0.025, size=n_rows)

    train = pd.DataFrame({
        "tea_type": tea_types,
        "temp_c": temp_c,
        "steep_sec": steep_sec,
        "water_ml": water_ml,
        "leaf_g": leaf_g,
        "infusion_num": infusion_num,
        "caffeine_mg": np.clip(caffeine_mg, 0, None),
        "tannin_mg": np.clip(tannin_mg, 0, None),
    })

    train["caffeine_mg"] = train["caffeine_mg"].round(2)
    train["tannin_mg"] = train["tannin_mg"].round(2)

    train = train[[
        "tea_type", "temp_c", "steep_sec", "water_ml", "leaf_g",
        "infusion_num", "caffeine_mg", "tannin_mg",
    ]]
    train.to_csv(output_path, index=False)

    print(f"정제된 원본 Tea 데이터 건수: {tea_count}")
    print("차종별 최대 용출 카페인 기준 (mg/g):")
    for tea_type in TEA_TYPES:
        print(f"  {tea_type}: {base_caff_per_g[tea_type]:.2f}")

    print("\n생성된 학습 데이터 차종별 타깃 통계:")
    summary = train.groupby("tea_type").agg(
        caffeine_mean=("caffeine_mg", "mean"),
        caffeine_min=("caffeine_mg", "min"),
        caffeine_max=("caffeine_mg", "max"),
        tannin_mean=("tannin_mg", "mean"),
        tannin_min=("tannin_mg", "min"),
        tannin_max=("tannin_mg", "max"),
    )

    for tea_type in TEA_TYPES:
        if tea_type not in summary.index:
            continue
        row = summary.loc[tea_type]
        print(
            f"  {tea_type}: "
            f"caffeine(mean={row['caffeine_mean']:.2f}, "
            f"min={row['caffeine_min']:.2f}, max={row['caffeine_max']:.2f}) | "
            f"tannin(mean={row['tannin_mean']:.2f}, "
            f"min={row['tannin_min']:.2f}, max={row['tannin_max']:.2f})"
        )

    print(f"\n저장 완료: {output_path}")
    print(f"생성 행 수: {len(train)}")


if __name__ == "__main__":
    main()
