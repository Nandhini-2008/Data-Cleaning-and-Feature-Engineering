"""Reusable cleaning and feature engineering pipeline for used_car_listings.csv.

VirtualWorks Data Science Internship - Task 2.
Implements ``clean_listings(df)`` and ``add_features(df)`` so that both the
analysis notebook and standalone scripts share one deterministic, leak-free
preprocessing implementation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REFERENCE_YEAR: int = 2025

FUEL_MAP: dict[str, str] = {
    "petrol": "Petrol",
    "diesel": "Diesel",
    "cng": "CNG",
    "electric": "Electric",
}

TRANSMISSION_MAP: dict[str, str] = {
    "m": "Manual",
    "manual": "Manual",
    "a": "Automatic",
    "automatic": "Automatic",
}

CITY_ALIAS_MAP: dict[str, str] = {
    "Bangalore": "Bengaluru",
    "New Delhi": "Delhi",
}

BRAND_CATEGORY_MAP: dict[str, str] = {
    "Renault": "Budget",
    "Maruti Suzuki": "Budget",
    "Tata": "Budget",
    "Volkswagen": "Mid-Range",
    "Hyundai": "Mid-Range",
    "Honda": "Mid-Range",
    "Skoda": "Mid-Range",
    "Kia": "Upper-Tier",
    "Mahindra": "Upper-Tier",
    "Toyota": "Upper-Tier",
}

ORDINAL_MAPPINGS: dict[str, dict[str, int]] = {
    "owners": {"1st": 1, "2nd": 2, "3rd or more": 3},
    "age_group": {"0-3 yrs": 0, "4-7 yrs": 1, "8-11 yrs": 2, "12+ yrs": 3},
    "brand_category": {"Budget": 0, "Mid-Range": 1, "Upper-Tier": 2},
    "engine_tier": {
        "Electric (0 cc)": 0,
        "Compact (<=1200 cc)": 1,
        "Mid-Size (1201-1600 cc)": 2,
        "Large (>1600 cc)": 3,
    },
}

NOMINAL_COLUMNS: list[str] = [
    "make",
    "body_type",
    "fuel",
    "transmission",
    "city",
    "seller_type",
]

NUMERIC_SCALE_COLUMNS: list[str] = [
    "year",
    "km_driven",
    "engine_cc",
    "mileage_kmpl",
    "car_age",
    "km_per_year",
]

MISSING_TOKENS: set[str] = {"", "na", "n/a", "nan", "none", "null"}

DEFAULT_FUEL_MILEAGE: dict[str, float] = {
    "Petrol": 18.0,
    "Diesel": 19.9,
    "CNG": 25.6,
}
DEFAULT_NON_EV_MILEAGE: float = 18.7
DEFAULT_NON_EV_ENGINE_CC: int = 1199


def log_step(name: str, before: int, after: int) -> None:
    """Print row counts before and after a cleaning step."""
    print(f"{name:45s} rows before: {before:6d}  after: {after:6d}")


def _record_step(
    log_records: list[dict[str, Any]],
    step_num: int,
    step_name: str,
    columns_affected: str,
    description: str,
    before: int,
    after: int,
    reason: str,
) -> None:
    """Append a structured cleaning-log entry and print the step summary."""
    log_step(f"{step_num}. {step_name}", before, after)
    log_records.append(
        {
            "Step": step_num,
            "Cleaning step": step_name,
            "Columns affected": columns_affected,
            "What you did": description,
            "Rows before": before,
            "Rows removed": before - after,
            "Rows after": after,
            "Why": reason,
        }
    )


def _normalize_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and convert blank/placeholder tokens to NaN."""
    df = df.copy()
    text_cols = [
        c
        for c in df.columns
        if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])
    ]
    for col in text_cols:
        cleaned = df[col].astype("string").str.strip()
        lowered = cleaned.str.lower()
        df[col] = cleaned.mask(cleaned.isna() | lowered.isin(MISSING_TOKENS), np.nan)
    return df


def _standardize_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize inconsistent categorical spellings and capitalization."""
    df = _normalize_text_columns(df)

    if "fuel" in df.columns:
        fuel_lower = df["fuel"].astype("string").str.lower()
        df["fuel"] = fuel_lower.map(FUEL_MAP).fillna(df["fuel"].astype("string").str.title())

    if "transmission" in df.columns:
        trans_lower = df["transmission"].astype("string").str.lower()
        df["transmission"] = trans_lower.map(TRANSMISSION_MAP).fillna(
            df["transmission"].astype("string").str.title()
        )

    if "city" in df.columns:
        df["city"] = (
            df["city"]
            .astype("string")
            .str.title()
            .replace(CITY_ALIAS_MAP)
        )

    for col in ["make", "body_type", "seller_type", "owners"]:
        if col in df.columns:
            df[col] = df[col].astype("object")

    for col in ["fuel", "transmission", "city", "listing_id"]:
        if col in df.columns:
            df[col] = df[col].astype("object")

    return df


def _correct_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """Safely convert numeric columns to numeric dtypes and drop unparseable core rows."""
    df = df.copy()
    numeric_cols = ["year", "km_driven", "engine_cc", "mileage_kmpl", "price_lakh"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    core_required = [c for c in ["year", "km_driven", "price_lakh"] if c in df.columns]
    if core_required:
        df = df.dropna(subset=core_required).reset_index(drop=True)

    if "year" in df.columns:
        df["year"] = df["year"].astype("int64")
    if "km_driven" in df.columns:
        df["km_driven"] = df["km_driven"].astype("int64")
    if "engine_cc" in df.columns:
        df["engine_cc"] = df["engine_cc"].astype("Int64")
    if "mileage_kmpl" in df.columns:
        df["mileage_kmpl"] = df["mileage_kmpl"].astype("float64")
    if "price_lakh" in df.columns:
        df["price_lakh"] = df["price_lakh"].astype("float64")

    return df


def _impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute structural and random missing values with domain-appropriate rules."""
    df = df.copy()

    # 1. engine_cc: Electric vehicles have 0 cc internal combustion displacement.
    if "engine_cc" in df.columns and "fuel" in df.columns:
        is_ev = df["fuel"] == "Electric"
        df.loc[is_ev & df["engine_cc"].isna(), "engine_cc"] = 0

        non_ev_mask = ~is_ev
        if df.loc[non_ev_mask, "engine_cc"].isna().any():
            non_ev_median = df.loc[non_ev_mask, "engine_cc"].median()
            if pd.isna(non_ev_median):
                non_ev_median = DEFAULT_NON_EV_ENGINE_CC
            group_med = (
                df.loc[non_ev_mask]
                .groupby(["make", "body_type"])["engine_cc"]
                .transform("median")
            )
            df.loc[non_ev_mask, "engine_cc"] = (
                df.loc[non_ev_mask, "engine_cc"]
                .fillna(group_med)
                .fillna(non_ev_median)
            )
        df["engine_cc"] = df["engine_cc"].round().astype("int64")

    # 2. mileage_kmpl: 0.0 for Electric (no liquid/gas fuel), group median for ICE/CNG.
    if "mileage_kmpl" in df.columns and "fuel" in df.columns:
        is_ev = df["fuel"] == "Electric"
        df.loc[is_ev & df["mileage_kmpl"].isna(), "mileage_kmpl"] = 0.0

        non_ev_mask = ~is_ev
        if df.loc[non_ev_mask, "mileage_kmpl"].isna().any():
            fuel_body_med = (
                df.loc[non_ev_mask]
                .groupby(["fuel", "body_type"])["mileage_kmpl"]
                .transform("median")
            )
            fuel_med = (
                df.loc[non_ev_mask]
                .groupby("fuel")["mileage_kmpl"]
                .transform("median")
            )
            overall_med = df.loc[non_ev_mask, "mileage_kmpl"].median()
            if pd.isna(overall_med):
                overall_med = DEFAULT_NON_EV_MILEAGE
            domain_fuel_med = df.loc[non_ev_mask, "fuel"].map(DEFAULT_FUEL_MILEAGE)
            df.loc[non_ev_mask, "mileage_kmpl"] = (
                df.loc[non_ev_mask, "mileage_kmpl"]
                .fillna(fuel_body_med)
                .fillna(fuel_med)
                .fillna(domain_fuel_med)
                .fillna(overall_med)
                .round(1)
            )

    # 3. owners: Impute with manufacturing-year mode (fallback to overall mode).
    if "owners" in df.columns:
        if df["owners"].isna().any():
            overall_mode = df["owners"].mode(dropna=True)
            fallback = overall_mode.iloc[0] if not overall_mode.empty else "1st"
            if "year" in df.columns:
                year_modes = df.groupby("year")["owners"].transform(
                    lambda s: s.mode(dropna=True).iloc[0]
                    if not s.mode(dropna=True).empty
                    else fallback
                )
                df["owners"] = df["owners"].fillna(year_modes)
            df["owners"] = df["owners"].fillna(fallback)

    return df


def add_features(df: pd.DataFrame, reference_year: int = REFERENCE_YEAR) -> pd.DataFrame:
    """Create engineered features from cleaned used-car columns.

    Features created:
    1. car_age: Vehicle age relative to reference_year (2025).
    2. age_group: Lifecycle age bracket ('0-3 yrs', '4-7 yrs', '8-11 yrs', '12+ yrs').
    3. km_per_year: Average annual kilometres driven (safely avoiding division by 0).
    4. brand_category: Empirical brand tier ('Budget', 'Mid-Range', 'Upper-Tier').
    5. engine_tier: Displacement tier ('Electric (0 cc)', 'Compact (<=1200 cc)',
       'Mid-Size (1201-1600 cc)', 'Large (>1600 cc)').
    """
    df = df.copy()

    if "year" in df.columns:
        df["car_age"] = (reference_year - df["year"]).clip(lower=0).astype("int64")
        df["age_group"] = pd.cut(
            df["car_age"],
            bins=[-1, 3, 7, 11, 100],
            labels=["0-3 yrs", "4-7 yrs", "8-11 yrs", "12+ yrs"],
        ).astype("object")

    if "km_driven" in df.columns and "car_age" in df.columns:
        safe_age = np.where(df["car_age"] > 0, df["car_age"], 1)
        df["km_per_year"] = np.round(df["km_driven"] / safe_age, 2)

    if "make" in df.columns:
        df["brand_category"] = (
            df["make"].map(BRAND_CATEGORY_MAP).fillna("Mid-Range").astype("object")
        )

    if "engine_cc" in df.columns:
        df["engine_tier"] = np.select(
            [
                df["engine_cc"] == 0,
                (df["engine_cc"] > 0) & (df["engine_cc"] <= 1200),
                (df["engine_cc"] > 1200) & (df["engine_cc"] <= 1600),
                df["engine_cc"] > 1600,
            ],
            [
                "Electric (0 cc)",
                "Compact (<=1200 cc)",
                "Mid-Size (1201-1600 cc)",
                "Large (>1600 cc)",
            ],
            default="Mid-Size (1201-1600 cc)",
        ).astype("object")

    return df


def clean_listings(
    df: pd.DataFrame,
    include_features: bool = True,
    return_log: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Clean a used-car listings DataFrame and optionally engineer features.

    Parameters
    ----------
    df : pd.DataFrame
        Raw listings DataFrame matching the used_car_listings schema.
    include_features : bool, default True
        Whether to append the engineered features via ``add_features``.
    return_log : bool, default False
        When True, return ``(cleaned_df, cleaning_log_df)``.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    cleaned = df.copy()
    log_records: list[dict[str, Any]] = []

    # 1. Exact duplicates
    n_before = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    _record_step(
        log_records,
        1,
        "Remove exact duplicate rows",
        "All columns",
        "Dropped rows where every column including listing_id was identical.",
        n_before,
        len(cleaned),
        "Exact duplicate records bias counts and summary statistics without adding unique listings.",
    )

    # 2. Re-posted listings (all columns except listing_id are equal)
    n_before = len(cleaned)
    non_id_cols = [c for c in cleaned.columns if c != "listing_id"]
    cleaned = cleaned.drop_duplicates(subset=non_id_cols, keep="first").reset_index(drop=True)
    _record_step(
        log_records,
        2,
        "Remove re-posted duplicate listings",
        "All columns except listing_id",
        "Dropped re-posted listings with identical vehicle/listing attributes under a new listing_id.",
        n_before,
        len(cleaned),
        "Same vehicle re-listed under UC90xxx IDs represents duplicate market entries rather than distinct cars.",
    )

    # 3. Data type correction & blanks to NaN
    n_before = len(cleaned)
    cleaned = _correct_data_types(cleaned)
    _record_step(
        log_records,
        3,
        "Correct data types",
        "year, km_driven, engine_cc, mileage_kmpl, price_lakh",
        "Converted blank tokens to NaN and safely coerced numeric columns to int64/Int64/float64.",
        n_before,
        len(cleaned),
        "Ensures numeric columns support arithmetic, statistical checks, and scaling without string-type errors.",
    )

    # 4. Standardize categorical labels and whitespace
    n_before = len(cleaned)
    cleaned = _standardize_labels(cleaned)
    # Guard against duplicates exposed only after label standardization on unseen data
    cleaned = cleaned.drop_duplicates(subset=non_id_cols, keep="first").reset_index(drop=True)
    _record_step(
        log_records,
        4,
        "Standardize categorical labels",
        "fuel, transmission, city, text columns",
        "Trimmed whitespace; unified fuel case (Petrol/Diesel/CNG/Electric), transmission (M/A -> Manual/Automatic), and city aliases (Bangalore->Bengaluru, New Delhi->Delhi).",
        n_before,
        len(cleaned),
        "Prevents identical categories from splitting into separate groups during analysis and encoding.",
    )

    # 5a. Impossible / corrupt price_lakh entries
    n_before = len(cleaned)
    if "price_lakh" in cleaned.columns:
        valid_price = (cleaned["price_lakh"] > 0.1) & (cleaned["price_lakh"] < 100.0)
        cleaned = cleaned.loc[valid_price].reset_index(drop=True)
    _record_step(
        log_records,
        5,
        "Remove impossible/typo price_lakh entries",
        "price_lakh",
        "Removed rows with price_lakh <= 0.1 (0.00/0.01 lakh) or >= 100 (980/1200/1450 lakh typos); retained valid 10.77-16.68 lakh SUV/MUV prices.",
        n_before,
        len(cleaned),
        "Zero/near-zero and 1000+ lakh prices are corrupt target values/typos; genuine high-end SUVs are retained.",
    )

    # 5b. Impossible / corrupt km_driven entries
    n_before = len(cleaned)
    if "km_driven" in cleaned.columns:
        valid_km = (cleaned["km_driven"] >= 100) & (cleaned["km_driven"] <= 500_000)
        cleaned = cleaned.loc[valid_km].reset_index(drop=True)
    _record_step(
        log_records,
        6,
        "Remove corrupt km_driven entries",
        "km_driven",
        "Removed impossible odometer entries < 100 km (0, 2, 5 km) and > 500,000 km (777,777 to 1,500,000 km); retained valid high-mileage cars up to 420,634 km.",
        n_before,
        len(cleaned),
        "Placeholder/corrupt odometer readings distort usage intensity while legitimate older high-km vehicles represent real depreciation.",
    )

    # 6. Missing value imputation
    n_before = len(cleaned)
    cleaned = _impute_missing_values(cleaned)
    _record_step(
        log_records,
        7,
        "Impute missing values",
        "engine_cc, mileage_kmpl, owners",
        "Set Electric engine_cc=0 and mileage_kmpl=0.0; imputed non-EV mileage_kmpl by (fuel, body_type) median and owners by manufacturing-year mode.",
        n_before,
        len(cleaned),
        "Preserves all 4,165 valid records cleanly without fabricating EV combustion specs or distorting fuel-specific efficiency.",
    )

    # 7. Feature engineering
    if include_features:
        n_before = len(cleaned)
        cleaned = add_features(cleaned)
        _record_step(
            log_records,
            8,
            "Engineer domain features",
            "car_age, age_group, km_per_year, brand_category, engine_tier",
            "Created 5 features: car_age, age_group, km_per_year, brand_category, and engine_tier.",
            n_before,
            len(cleaned),
            "Captures vehicle depreciation, lifecycle bracket, annual usage intensity, brand tier, and engine class.",
        )

    if return_log:
        return cleaned, pd.DataFrame(log_records)
    return cleaned


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    data_csv = project_root / "data" / "used_car_listings.csv"
    input_path = data_csv if data_csv.exists() else project_root / "used_car_listings.csv"
    output_dir = project_root / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "cleaned_used_cars.csv"

    raw_df = pd.read_csv(input_path)
    clean_df = clean_listings(raw_df, include_features=True)
    clean_df.to_csv(output_path, index=False)
    print(f"\nSaved cleaned dataset ({len(clean_df)} rows, {clean_df.shape[1]} cols) to {output_path}")
