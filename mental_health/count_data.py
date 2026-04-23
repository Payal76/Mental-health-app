import pandas as pd

# =========================
# DATA PATH
# =========================
DATA_PATH = "data/balanced_combined_data.csv"

# =========================
# LOAD DATA
# =========================
df = pd.read_csv(DATA_PATH)

print("Total samples in dataset:", len(df))
print("\nColumns in file:", df.columns.tolist())

# =========================
# COLUMN NAMES
# =========================
TEXT_COL = "statement"   # change if needed
LABEL_COL = "status"     # change if needed

# =========================
# COUNT PER CLASS
# =========================
print("\nClass-wise data count:")
class_counts = df[LABEL_COL].value_counts()
print(class_counts)

print("\nNumber of unique classes:", df[LABEL_COL].nunique())
