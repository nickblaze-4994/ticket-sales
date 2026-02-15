# ==============================
# TICKET SALES PREDICTION WITH LOGISTIC REGRESSION
# ==============================

# 1. IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, 
    classification_report, roc_auc_score, roc_curve
)

# Load the training dataset
train_file_path = "/Users/vijaysridhar/Downloads/Ticket Sales Project(in).csv"  # Update with the correct path if needed
test_file_path = "/Users/vijaysridhar/Downloads/Ticket Sales Project - Testing Data.csv"  # Update if needed

train_df = pd.read_csv(train_file_path)
test_df = pd.read_csv(test_file_path)

# Display dataset columns
print("Training Columns:", train_df.columns)
print("Testing Columns:", test_df.columns)

# 3. DEFINE FEATURES AND TARGET VARIABLE
feature_columns = [col for col in train_df.columns if col != 'Response'] 
target_column = "Response"

# 4. HANDLE MISSING VALUES
imputer = SimpleImputer(strategy='mean')
train_df[feature_columns] = imputer.fit_transform(train_df[feature_columns])
test_df[feature_columns] = imputer.transform(test_df[feature_columns])

# 5. SEPARATE FEATURES AND TARGET
X = train_df[feature_columns]
y = train_df[target_column]

# 6. SPLIT DATA INTO TRAIN AND VALIDATION (80/20)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 7. SCALING
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(test_df[feature_columns])

# 8. MODEL TRAINING - LOGISTIC REGRESSION
log_reg = LogisticRegression(max_iter=1000, solver='lbfgs', random_state=42)
log_reg.fit(X_train, y_train)

# 9. EVALUATION ON VALIDATION
y_val_pred = log_reg.predict(X_val)
accuracy = accuracy_score(y_val, y_val_pred)
f1 = f1_score(y_val, y_val_pred)
print("Validation Accuracy:", accuracy)
print("Validation F1 Score:", f1)

# Confusion Matrix & Classification Report
conf_matrix = confusion_matrix(y_val, y_val_pred)
print("Confusion Matrix:\n", conf_matrix)
print("Classification Report:\n", classification_report(y_val, y_val_pred))

# ROC Curve
y_val_proba = log_reg.predict_proba(X_val)[:, 1]
auc_score = roc_auc_score(y_val, y_val_proba)
fpr, tpr, _ = roc_curve(y_val, y_val_proba)

plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label=f"Logistic Regression (AUC={auc_score:.2f})")
plt.plot([0, 1], [0, 1], 'r--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression (Validation)")
plt.legend()
plt.show()

# 10. PREDICTIONS ON TEST SET
test_preds = log_reg.predict(X_test)

# 11. SAVE PREDICTIONS TO CSV
submission = pd.DataFrame({
    'ID': test_df.index,  # or use an 'ID' column if available in test_df
    'PredictedClass': test_preds
})
submission_file_path = "/Users/vijaysridhar/Downloads/ticket_sales_logistic_pip_predictions.csv"
submission.to_csv(submission_file_path, index=False)

print(f"Predictions saved to '{submission_file_path}'")