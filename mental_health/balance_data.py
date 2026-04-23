import pandas as pd

# =========================
# PATHS
# =========================
DATA_PATH = "data/remaining_raw_data.csv"
OUTPUT_PATH = "data/balanced_combined_data.csv"

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(DATA_PATH)

print("Total samples:", len(df))
print("\nColumns in file:", df.columns.tolist())

# =========================
# COLUMN NAMES (IMPORTANT)
# =========================
TEXT_COL = "statement"   # change if your text column name is different
LABEL_COL = "status"     # change if label column is different

# =========================
# CLASS COUNTS (BEFORE)
# =========================
print("\nClass distribution BEFORE balancing:")
class_counts = df[LABEL_COL].value_counts()
print(class_counts)

# =========================
# BALANCING CONFIG
# =========================
TARGET_PER_CLASS = 4500

balanced_dfs = []

# =========================
# BALANCING LOGIC
# =========================
for label, count in class_counts.items():
    class_df = df[df[LABEL_COL] == label]

    if count > TARGET_PER_CLASS:
        # Undersampling
        class_df_balanced = class_df.sample(
            n=TARGET_PER_CLASS,
            random_state=42
        )
    else:
        # Oversampling
        class_df_balanced = class_df.sample(
            n=TARGET_PER_CLASS,
            replace=True,
            random_state=42
        )

    balanced_dfs.append(class_df_balanced)

# =========================
# FINAL DATASET
# =========================
balanced_df = pd.concat(balanced_dfs)
balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

# =========================
# CLASS COUNTS (AFTER)
# =========================
print("\nClass distribution AFTER balancing:")
print(balanced_df[LABEL_COL].value_counts())

print("\nTotal samples after balancing:", len(balanced_df))

# =========================
# SAVE FILE
# =========================
balanced_df.to_csv(OUTPUT_PATH, index=False)
print(f"\nBalanced data saved to: {OUTPUT_PATH}")
