import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/mental_health.csv")
print("start")
TEXT_COL = "statement"
LABEL_COL = "status"

print("\n📌 ALL UNIQUE CLASSES IN DATASET")
print(df[LABEL_COL].value_counts())

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df[LABEL_COL]
)

print("\n📊 TRAIN DATA (CLASS-WISE)")
print(train_df[LABEL_COL].value_counts())

print("\n📊 TEST DATA (CLASS-WISE)")
print(test_df[LABEL_COL].value_counts())

print("\n✅ TOTAL SAMPLES:", len(df))
print("✅ TRAIN SAMPLES:", len(train_df))
print("✅ TEST SAMPLES:", len(test_df))

