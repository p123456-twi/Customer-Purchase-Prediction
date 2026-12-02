import pandas as pd

# Load the dataset
df = pd.read_csv("data/bank.csv", sep=";")

print("\n--- FIRST 5 ROWS ---")
print(df.head())

print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

print("\n--- DATASET INFORMATION ---")
df.info()

print("\n--- TARGET DISTRIBUTION ---")
print(df["y"].value_counts())