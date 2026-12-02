
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/bank.csv", sep=";")

# Convert target into readable labels
print("\n--- SUBSCRIPTION PERCENTAGE ---")
print(df["y"].value_counts(normalize=True) * 100)

# Age distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="age", bins=30)
plt.title("Customer Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()

# Subscription by job
plt.figure(figsize=(10, 5))
sns.countplot(data=df, x="job", hue="y")
plt.title("Subscription by Job")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Balance distribution
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="y", y="balance")
plt.title("Account Balance vs Subscription")
plt.tight_layout()
plt.show()
