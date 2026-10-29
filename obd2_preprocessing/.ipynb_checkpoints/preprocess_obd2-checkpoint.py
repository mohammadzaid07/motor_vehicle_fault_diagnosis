"""
Reproducible preprocessing scaffold for the uploaded OBD-II dataset.

IMPORTANT:
- This script preserves raw diagnostic labels and does NOT silently impute them.
- It does not automatically delete statistical outliers.
- It creates candidate targets, not ground truth. Review LABEL_REVIEW.csv and the audit workbook.
- For rigorous evaluation, split by vehicle/trip/time before fitting imputers/scalers/resampling.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd

INPUT_FILE = Path("exp1_14drivers_14cars_dailyRoutes(4).xlsx")
OUTPUT_DIR = Path("obd2_processed")
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_excel(INPUT_FILE, sheet_name="all_v1")
original_columns = df.columns.tolist()

# 1) Preserve raw values; parse timestamp without overwriting source.
df["TIMESTAMP_RAW"] = df["TIMESTAMP"]
df["TIMESTAMP_UTC"] = pd.to_datetime(df["TIMESTAMP"], unit="ms", errors="coerce", utc=True)
df = df.sort_values(["VEHICLE_ID", "TIMESTAMP_UTC"], kind="stable").reset_index(drop=True)

# 2) Standardize strings only (no label inference from missing values).
for col in ["DTC_NUMBER", "TROUBLE_CODES", "MARK", "MODEL", "FUEL_TYPE", "AUTOMATIC"]:
    if col in df.columns:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

# 3) Preserve diagnostic status explicitly. Missing code != no fault.
df["TROUBLE_CODE_STATUS"] = np.select(
    [df["TROUBLE_CODES"].notna(), df["DTC_NUMBER"].notna()],
    ["code_string_present", "DTC_summary_only"],
    default="diagnostic_fields_missing"
)
# Extract candidate MIL state and reported count from DTC_NUMBER; retain raw field.
dtc = df["DTC_NUMBER"].astype("string")
df["MIL_STATE_CANDIDATE"] = dtc.str.extract(r"MIL is (ON|OFF)", expand=False)
df["DTC_COUNT_CANDIDATE"] = pd.to_numeric(
    dtc.str.extract(r"(\d+)\s+codes", expand=False), errors="coerce"
)

# 4) A candidate binary target only. It is NOT authoritative until validated.
# Positive: explicit non-empty TROUBLE_CODES.
# Negative: DTC summary says 0 codes AND no trouble-code string.
# Everything else remains unknown/ambiguous; do not force to normal.
df["FAULT_LABEL_CANDIDATE"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
negative = (
    df["TROUBLE_CODES"].isna()
    & df["DTC_COUNT_CANDIDATE"].eq(0)
    & df["DTC_NUMBER"].notna()
)
positive = df["TROUBLE_CODES"].notna()
df.loc[negative, "FAULT_LABEL_CANDIDATE"] = 0
df.loc[positive, "FAULT_LABEL_CANDIDATE"] = 1
df["LABEL_REVIEW_REASON"] = np.select(
    [positive, negative, df["DTC_COUNT_CANDIDATE"].gt(0) & df["TROUBLE_CODES"].isna()],
    ["review_code_string_and_time_alignment",
     "candidate_no_code_recorded_not_proven_healthy",
     "summary_reports_codes_but_code_string_missing"],
    default="missing_or_ambiguous_diagnostic_label"
)

# 5) Create code tokens for review only; concatenated strings may represent multiple codes.
# Do not assume fixed-width parsing is correct for every code family.
def split_code_string(value):
    if pd.isna(value):
        return []
    s = str(value).strip().upper()
    # Candidate tokenization: OBD-style DTCs commonly start with P/C/B/U and 4 hex-like chars.
    tokens = re.findall(r"[PCBU][0-9A-F]{4}", s)
    return tokens if tokens else [s]

df["TROUBLE_CODE_TOKENS_CANDIDATE"] = df["TROUBLE_CODES"].apply(split_code_string).apply(lambda x: "|".join(x) if x else pd.NA)

# 6) Basic row-level audit flags; flags only, no automatic row deletion.
df["DUPLICATE_ROW_FLAG"] = df.duplicated(subset=original_columns, keep=False)
df["DUPLICATE_VEHICLE_TIMESTAMP_FLAG"] = df.duplicated(
    subset=["VEHICLE_ID", "TIMESTAMP"], keep=False
)

# Physically suspicious values are flagged for domain review, not removed.
# Bounds are deliberately conservative screening ranges; verify against vehicle specs.
screen_bounds = {
    "ENGINE_RPM": (0, 10000),
    "ENGINE_COOLANT_TEMP": (-50, 200),
    "SPEED": (0, 350),
    "THROTTLE_POS": (0, 1.5),  # dataset appears fraction-scaled; inspect units
    "ENGINE_LOAD": (0, 1.5),   # dataset appears fraction-scaled; inspect units
    "FUEL_LEVEL": (0, 1.5),    # dataset appears fraction-scaled; inspect units
    "BAROMETRIC_PRESSURE(KPA)": (0, 150),
    "INTAKE_MANIFOLD_PRESSURE": (0, 300),
    "MAF": (0, 500),
}
for col, (low, high) in screen_bounds.items():
    if col in df.columns:
        df[f"RANGE_FLAG__{col}"] = df[col].notna() & ~df[col].between(low, high)

# 7) Convert time-of-day ENGINE_RUNTIME safely. Excel may load this as datetime.time.
# Preserve original and create seconds where possible.
def runtime_to_seconds(v):
    if pd.isna(v):
        return np.nan
    if hasattr(v, "hour") and hasattr(v, "minute") and hasattr(v, "second"):
        return v.hour * 3600 + v.minute * 60 + v.second
    if isinstance(v, (int, float, np.number)):
        # Excel duration fractions may be numeric; convert fraction-of-day to seconds.
        return float(v) * 86400 if 0 <= float(v) < 1 else float(v)
    try:
        t = pd.to_datetime(str(v), errors="coerce")
        if pd.isna(t):
            return np.nan
        return t.hour * 3600 + t.minute * 60 + t.second
    except Exception:
        return np.nan

if "ENGINE_RUNTIME" in df.columns:
    df["ENGINE_RUNTIME_SECONDS_CANDIDATE"] = df["ENGINE_RUNTIME"].apply(runtime_to_seconds)

# 8) Feature groups for later model-specific pipelines.
# Do not include identifiers, timestamps, or labels as model features by default.
identifier_cols = ["VEHICLE_ID", "TIMESTAMP", "TIMESTAMP_RAW", "TIMESTAMP_UTC"]
label_cols = [
    "DTC_NUMBER", "TROUBLE_CODES", "TROUBLE_CODE_STATUS",
    "MIL_STATE_CANDIDATE", "DTC_COUNT_CANDIDATE",
    "FAULT_LABEL_CANDIDATE", "LABEL_REVIEW_REASON",
    "TROUBLE_CODE_TOKENS_CANDIDATE"
]
leakage_risk_cols = ["DTC_NUMBER", "TROUBLE_CODES", "MIL_STATE_CANDIDATE", "DTC_COUNT_CANDIDATE"]
metadata_cols = ["MARK", "MODEL", "CAR_YEAR", "ENGINE_POWER", "AUTOMATIC", "FUEL_TYPE"]
sensor_cols = [
    c for c in original_columns
    if c not in identifier_cols + label_cols + leakage_risk_cols + metadata_cols
]
# Write complete prepared audit table and label review; no imputation or resampling yet.
df.to_csv(OUTPUT_DIR / "OBD2_audited_with_flags.csv", index=False)
df[[
    "VEHICLE_ID", "TIMESTAMP", "TIMESTAMP_UTC", "DTC_NUMBER", "TROUBLE_CODES",
    "TROUBLE_CODE_STATUS", "MIL_STATE_CANDIDATE", "DTC_COUNT_CANDIDATE",
    "FAULT_LABEL_CANDIDATE", "LABEL_REVIEW_REASON", "TROUBLE_CODE_TOKENS_CANDIDATE"
]].to_csv(OUTPUT_DIR / "LABEL_REVIEW.csv", index=False)

# 9) Summary report.
summary = pd.DataFrame({
    "column": original_columns,
    "dtype": [str(pd.read_excel(INPUT_FILE, sheet_name="all_v1", nrows=5)[c].dtype) for c in original_columns],
    "missing_count": [int(pd.read_excel(INPUT_FILE, sheet_name="all_v1")[c].isna().sum()) for c in original_columns],
})
summary["missing_pct"] = summary["missing_count"] / len(df) * 100
summary.to_csv(OUTPUT_DIR / "missingness_summary.csv", index=False)

print("Audit/preprocessing flags written to:", OUTPUT_DIR.resolve())
print("Candidate labels are NOT validated ground truth.")
print("Next: inspect LABEL_REVIEW.csv, verify label semantics, then build train-only imputing/scaling pipelines.")
