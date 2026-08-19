import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("data/Student_Performance.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ==========================================
# 2. CLEAN COLUMN NAMES
# ==========================================

df.columns = df.columns.str.strip()

print("\nColumns:")
print(df.columns.tolist())


# ==========================================
# 3. REMOVE MISSING VALUES
# ==========================================

print("\nMissing values:")
print(df.isnull().sum())

df = df.dropna()

print("\nShape after removing missing values:")
print(df.shape)


# ==========================================
# 4. REMOVE STUDENT ID
# ==========================================

# Student ID is only an identifier.
# It should not be used for prediction.

if "student_id" in df.columns:
    df = df.drop("student_id", axis=1)


# ==========================================
# 5. SEPARATE FEATURES AND TARGET
# ==========================================

X = df.drop("final_grade", axis=1)

y = df["final_grade"]

print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget:")
print("final_grade")


# ==========================================
# 6. ENCODE CATEGORICAL FEATURES
# ==========================================

categorical_columns = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("\nCategorical columns:")
print(categorical_columns)

feature_encoders = {}

for column in categorical_columns:

    encoder = LabelEncoder()

    X[column] = encoder.fit_transform(X[column])

    feature_encoders[column] = encoder


# ==========================================
# 7. ENCODE TARGET
# ==========================================

target_encoder = LabelEncoder()

y = target_encoder.fit_transform(y)

print("\nGrade classes:")
print(target_encoder.classes_)


# ==========================================
# 8. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 9. CREATE XGBOOST CLASSIFIER
# ==========================================

model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="mlogloss"
)


# ==========================================
# 10. TRAIN MODEL
# ==========================================

print("\nTraining XGBoost model...")

model.fit(X_train, y_train)

print("Training completed successfully!")


# ==========================================
# 11. MAKE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# 12. EVALUATE MODEL
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

print("\n==========================================")
print("          MODEL EVALUATION")
print("==========================================")

print("\nAccuracy:")
print(accuracy)

print("\nAccuracy Percentage:")
print(f"{accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=target_encoder.classes_
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# ==========================================
# 13. SAVE MODEL
# ==========================================

os.makedirs("models", exist_ok=True)

model_path = "models/student_grade_xgboost.pkl"

joblib.dump(model, model_path)

print("\nModel saved successfully!")
print("Model:", model_path)


# ==========================================
# 14. SAVE ENCODERS
# ==========================================

encoder_path = "models/feature_encoders.pkl"

joblib.dump(feature_encoders, encoder_path)

print("Feature encoders saved!")
print("Encoder:", encoder_path)


# Save target encoder
target_encoder_path = "models/target_encoder.pkl"

joblib.dump(target_encoder, target_encoder_path)

print("Target encoder saved!")
print("Target encoder:", target_encoder_path)