# Student Stress Level Predictor
# Course: Fundamentals of AI and ML
# Description: Predicts student stress level (Low/Medium/High) using ML classification

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────
print("=" * 50)
print("  STUDENT STRESS LEVEL PREDICTOR")
print("=" * 50)

df = pd.read_csv("student_stress_data.csv")
print(f"\n✅ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print("\nFirst 5 rows:")
print(df.head())
print("\nData Info:")
print(df.info())
print("\nClass Distribution:")
print(df['Stress_Level'].value_counts())

# ─────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────
# Encode target labels: Low=0, Medium=1, High=2
le = LabelEncoder()
df['Stress_Encoded'] = le.fit_transform(df['Stress_Level'])

# Features and target
X = df.drop(columns=['Stress_Level', 'Stress_Encoded'])
y = df['Stress_Encoded']

print(f"\n✅ Features used: {list(X.columns)}")
print(f"✅ Target classes: {list(le.classes_)}")

# Train-test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n✅ Training samples: {len(X_train)}")
print(f"✅ Testing samples:  {len(X_test)}")

# ─────────────────────────────────────────
# 3. MODEL TRAINING
# ─────────────────────────────────────────
print("\n" + "─" * 50)
print("  TRAINING MODELS")
print("─" * 50)

# Model 1: Decision Tree
dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_model.fit(X_train, y_train)
dt_preds = dt_model.predict(X_test)
dt_acc = accuracy_score(y_test, dt_preds)
print(f"\n🌳 Decision Tree Accuracy:   {dt_acc * 100:.2f}%")

# Model 2: Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)
rf_acc = accuracy_score(y_test, rf_preds)
print(f"🌲 Random Forest Accuracy:   {rf_acc * 100:.2f}%")

# Best model
best_model = rf_model if rf_acc >= dt_acc else dt_model
best_preds = rf_preds if rf_acc >= dt_acc else dt_preds
print(f"\n✅ Best Model: {'Random Forest' if rf_acc >= dt_acc else 'Decision Tree'}")

# ─────────────────────────────────────────
# 4. EVALUATION
# ─────────────────────────────────────────
print("\n" + "─" * 50)
print("  EVALUATION REPORT")
print("─" * 50)
print("\nClassification Report:")
print(classification_report(y_test, best_preds, target_names=le.classes_))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, best_preds)
print(cm)

# Feature Importance
print("\nFeature Importances (Random Forest):")
feat_imp = pd.Series(rf_model.feature_importances_, index=X.columns)
feat_imp_sorted = feat_imp.sort_values(ascending=False)
for feat, imp in feat_imp_sorted.items():
    bar = "█" * int(imp * 40)
    print(f"  {feat:<22} {bar} {imp:.4f}")

# ─────────────────────────────────────────
# 5. PREDICT NEW STUDENT
# ─────────────────────────────────────────
print("\n" + "─" * 50)
print("  PREDICT A NEW STUDENT")
print("─" * 50)

# Example: a student with concerning habits
new_student = pd.DataFrame([{
    'Sleep_Hours': 5,
    'Study_Hours': 8,
    'Screen_Time': 6,
    'Physical_Activity': 0,
    'Social_Time': 1,
    'Academic_Pressure': 9
}])

prediction = best_model.predict(new_student)
predicted_label = le.inverse_transform(prediction)[0]
proba = best_model.predict_proba(new_student)[0]

print(f"\nStudent Profile: {new_student.to_dict(orient='records')[0]}")
print(f"\n🎯 Predicted Stress Level: {predicted_label}")
print(f"\nProbability Breakdown:")
for label, prob in zip(le.classes_, proba):
    bar = "█" * int(prob * 30)
    print(f"  {label:<8} {bar} {prob*100:.1f}%")

print("\n✅ Done! Model training and prediction complete.")
