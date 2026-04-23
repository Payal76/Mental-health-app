import pandas as pd

# =========================
# PATHS
# =========================
RAW_DATA_PATH = "data/combined data.csv"
TEST_DATA_PATH = "data/test_data.csv"
REMAIN_DATA_PATH = "data/remaining_raw_data.csv"

LABEL_COL = "status"   # class column
TEXT_COL = "text"      # text column (change if different)

SAMPLES_PER_CLASS = 100
RANDOM_STATE = 42

# =========================
# LOAD RAW DATA
# =========================
df = pd.read_csv(RAW_DATA_PATH)

print("Total raw samples:", len(df))
print("\nOriginal class distribution:")
print(df[LABEL_COL].value_counts())

# =========================
# SPLIT TEST DATA
# =========================
test_rows = []
remaining_rows = []

for label in df[LABEL_COL].unique():
    class_df = df[df[LABEL_COL] == label]

    if len(class_df) < SAMPLES_PER_CLASS:
        raise ValueError(
            f"Class '{label}' has only {len(class_df)} samples, "
            f"cannot take {SAMPLES_PER_CLASS}"
        )

    test_samples = class_df.sample(
        n=SAMPLES_PER_CLASS,
        random_state=RANDOM_STATE
    )

    remaining_samples = class_df.drop(test_samples.index)

    test_rows.append(test_samples)
    remaining_rows.append(remaining_samples)

# =========================
# COMBINE & SHUFFLE
# =========================
test_df = pd.concat(test_rows).sample(frac=1, random_state=RANDOM_STATE)
remaining_df = pd.concat(remaining_rows).sample(frac=1, random_state=RANDOM_STATE)

# =========================
# SAVE FILES
# =========================
test_df.to_csv(TEST_DATA_PATH, index=False)
remaining_df.to_csv(REMAIN_DATA_PATH, index=False)

# =========================
# FINAL REPORT
# =========================
print("\nTEST DATA distribution (LOCK THIS FILE):")
print(test_df[LABEL_COL].value_counts())

print("\nREMAINING RAW DATA distribution:")
print(remaining_df[LABEL_COL].value_counts())

print("\nTest samples:", len(test_df))
print("Remaining samples:", len(remaining_df))
