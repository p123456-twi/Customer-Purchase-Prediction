
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "random_forest.pkl"

# Load the trained model
model = joblib.load(MODEL_PATH)

# Get the Random Forest estimator from the pipeline
if hasattr(model, "named_steps"):
    estimator = list(model.named_steps.values())[-1]

    # Get feature names after preprocessing
    try:
        feature_names = model[:-1].get_feature_names_out()
    except Exception:
        feature_names = estimator.feature_names_in_
else:
    estimator = model
    feature_names = estimator.feature_names_in_

# Extract feature importance scores
importance = estimator.feature_importances_

# Create a table
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

# Sort from most important to least important
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Save results
importance_df.to_csv(
    BASE_DIR / "models" / "feature_importance.csv",
    index=False
)

# Display top 15 features
top_features = importance_df.head(15).sort_values(
    by="Importance"
)

# Plot graph
plt.figure(figsize=(10, 7))
plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Customer Features")
plt.title("Random Forest - Feature Importance")
plt.tight_layout()

# Save graph
plt.savefig(
    BASE_DIR / "models" / "feature_importance.png"
)

plt.show()

print("\nTOP 15 IMPORTANT FEATURES")
print(importance_df.head(15))
print("\nFeature importance graph saved successfully!")
