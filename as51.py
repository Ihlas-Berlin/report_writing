import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# Load dataset
df = pd.read_csv("student_gaming_data.csv")

print("--- Initial Data Snapshot ---")
print(df.head())


# ==========================================
# 2. PREPROCESSING & CLEANING
# ==========================================

# Handle missing values: use mode for categories, median for numerical features
for col in df.columns:
    if df[col].dtype == "object" or pd.api.types.is_string_dtype(df[col]):
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].median())

# Drop unnecessary identifier columns
if "School Code" in df.columns:
    df.drop(columns=["School Code"], inplace=True)

# Build our binary target: Convert grades to numeric, handle bad data,
# then split students into high/low achievers based on the median grade.
df["Grade"] = pd.to_numeric(df["Grade"], errors="coerce")
df["Grade"] = df["Grade"].fillna(df["Grade"].median())

median_grade = df["Grade"].median()
df["Success_Label"] = np.where(df["Grade"] >= median_grade, 1, 0)

# Drop the original grade to prevent data leakage
df.drop(columns=["Grade"], inplace=True)

# One-hot encode categorical variables and split features/target
df_encoded = pd.get_dummies(df, drop_first=True)
X = df_encoded.drop(columns=["Success_Label"])
y = df_encoded["Success_Label"]

# Scale numerical features to a [0, 1] range
scaler = MinMaxScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)


# ==========================================
# 3. MODEL TRAINING
# ==========================================

# Train-test split (80/20 ratio)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Fit a Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate performance on the test split
y_pred = model.predict(X_test)


# ==========================================
# 4. RESULTS & INSIGHTS
# ==========================================

print("\n--- Model Evaluation ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Check which features had the biggest impact on student success
feature_importance_df = pd.DataFrame(
    {"Feature": X_train.columns, "Importance": model.feature_importances_}
).sort_values("Importance", ascending=False)

print("\n--- Feature Importance ---")
print(feature_importance_df.to_string(index=False))