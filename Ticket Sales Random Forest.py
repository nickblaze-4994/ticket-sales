# TICKET SALES PREDICTION WITH RANDOM FOREST

# IMPORT LIBRARIES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
from sklearn.model_selection import learning_curve

# Set visualization style
sns.set_style("whitegrid")
sns.set_palette("Blues_r")
np.random.seed(42)

# 2. LOAD DATASETS
train_df = pd.read_csv("/Users/vijaysridhar/Downloads/Ticket Sales Project(in).csv")
test_df = pd.read_csv("/Users/vijaysridhar/Downloads/Ticket Sales Project - Testing Data.csv")

# 3. DATA PREPROCESSING
feature_cols = [col for col in train_df.columns if col != "Response"]
target_col = "Response"

# Imputation
imputer = SimpleImputer(strategy="median")
X_train_raw = imputer.fit_transform(train_df[feature_cols])
X_test_raw = imputer.transform(test_df[feature_cols])

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train_raw)
X_test_scaled = scaler.transform(X_test_raw)

# 4. TRAIN-VALIDATION SPLIT
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, train_df[target_col], test_size=0.2,
    stratify=train_df[target_col], random_state=42
)

# 5. MODEL TRAINING WITH OPTIMIZED RANDOM FOREST
rf_clf = RandomForestClassifier(
    class_weight='balanced_subsample', random_state=42
)

# Define hyperparameter grid for tuning
param_grid = {
    "n_estimators": [150, 200, 300],             # More trees → better ensemble averaging
    "max_depth": [8, 12, 16],                    # Capture deeper feature interactions
    "min_samples_leaf": [1, 2, 4],               # Allow more granular splits (better recall)
    "min_samples_split": [2, 5, 10],             # Prevent too early branching
    "max_features": ['sqrt', 'log2', None],      # Add None to allow full features per split
    "class_weight": ['balanced']                 # Handle class imbalance automatically
}

# Resampling
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# GridSearchCV for hyperparameter tuning
grid_search = GridSearchCV(
    estimator=rf_clf,
    param_grid=param_grid,
    scoring='f1',
    cv=cv,
    n_jobs=-1,
    verbose=1,
    refit=True
)

grid_search.fit(X_train, y_train)
best_rf = grid_search.best_estimator_
print("Best Hyperparameters:", grid_search.best_params_)

# 6. VALIDATION SET EVALUATION
y_val_pred = best_rf.predict(X_val)
y_val_probs = best_rf.predict_proba(X_val)[:, 1]

print("Validation Accuracy:", accuracy_score(y_val, y_val_pred))
print("Validation F1 Score:", f1_score(y_val, y_val_pred))
print(classification_report(y_val, y_val_pred))

# 7. PLOTS
# Confusion Matrix
cm = confusion_matrix(y_val, y_val_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig('/Users/vijaysridhar/Documents/rf_confusion_matrix.png', dpi=300)
plt.close()

# ROC Curve
fpr, tpr, _ = roc_curve(y_val, y_val_probs)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {auc(fpr, tpr):.3f}')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Random Forest ROC Curve')
plt.legend()
plt.grid(True)
plt.savefig('/Users/vijaysridhar/Documents/rf_roc_curve.png', dpi=300)
plt.close()

# Feature Importance
importance_df = pd.DataFrame({
    'Feature': feature_cols,
    'Importance': best_rf.feature_importances_
}).sort_values(by='Importance', ascending=False).head(20)
plt.figure(figsize=(12, 8))
sns.barplot(data=importance_df, x='Importance', y='Feature')
plt.title('Random Forest Feature Importance')
plt.savefig('/Users/vijaysridhar/Documents/rf_feature_importance.png', dpi=300)
plt.close()

# Precision-Recall Curve
precision, recall, _ = precision_recall_curve(y_val, y_val_probs)
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, label=f'Avg Precision = {average_precision_score(y_val, y_val_probs):.3f}')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Random Forest Precision-Recall Curve')
plt.legend()
plt.grid(True)
plt.savefig('/Users/vijaysridhar/Documents/rf_precision_recall_curve.png', dpi=300)
plt.close()

# Learning Curve
train_sizes, train_scores, val_scores = learning_curve(
    best_rf, X_scaled, train_df[target_col], cv=3,
    scoring='roc_auc', n_jobs=-1
)
train_mean = np.mean(train_scores, axis=1)
val_mean = np.mean(val_scores, axis=1)
plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_mean, '--', label='Training AUC')
plt.plot(train_sizes, val_mean, label='Cross-validation AUC')
plt.title('Random Forest Learning Curve')
plt.xlabel('Training Set Size')
plt.ylabel('AUC Score')
plt.grid(True)
plt.legend()
plt.savefig('/Users/vijaysridhar/Documents/rf_learning_curve.png', dpi=300)
plt.close()

# 8. TEST PREDICTIONS
final_rf = RandomForestClassifier(**grid_search.best_params_, class_weight='balanced_subsample', random_state=42)
final_rf.fit(X_scaled, train_df[target_col])

test_preds = final_rf.predict(X_test_scaled)
submission = pd.DataFrame({'ID': np.arange(1, len(test_preds)+1), 'y_hat': test_preds})
submission.to_csv("/Users/vijaysridhar/Documents/Ticket_Sales_Predictions_RF.csv", index=False)

print("Test predictions saved successfully.")
