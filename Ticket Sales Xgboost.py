# TICKET SALES PREDICTION - XGBOOST MODEL

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, roc_auc_score, roc_curve,
                             precision_recall_curve, average_precision_score, auc)
from xgboost import XGBClassifier
from sklearn.model_selection import learning_curve

# Load datasets
train_df = pd.read_csv("/Users/vijaysridhar/Downloads/Ticket Sales Project(in).csv")
test_df = pd.read_csv("/Users/vijaysridhar/Downloads/Ticket Sales Project - Testing Data.csv")

# Define features and target
X = train_df.drop('Response', axis=1)
y = train_df['Response']

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_test_scaled = scaler.transform(test_df)

# Stratified train-validation split
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42)

# Initialize XGBoost with improvements to handle overfitting and class imbalance
xgb = XGBClassifier(
    eval_metric='auc',
    random_state=42,
    scale_pos_weight=(len(y)-sum(y))/sum(y)  # addressing class imbalance explicitly
)

# Optimized hyperparameter grid to reduce overfitting
param_grid = {
    'n_estimators': [150, 200],     # Number of trees
    'max_depth': [4, 5],            # Tree depth (controls overfitting)
    'learning_rate': [0.03, 0.05],  # Step size (smaller = better generalization)
    'subsample': [0.8, 0.9],        # Row sampling (adds randomness)
    'colsample_bytree': [0.8, 1.0], # Feature sampling per tree
    'min_child_weight': [3, 5],     # Minimum sum Hessian in child (regularization)
    'reg_alpha': [0, 0.1],          # L1 regularization (sparsity)
    'reg_lambda': [1, 5],           # L2 regularization (weight shrinkage)
}

# Stratified K-Fold Cross Validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Grid Search for hyperparameter tuning
grid_search = GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    scoring='roc_auc',
    cv=cv,
    n_jobs=-1,
    verbose=1
)

# Fit the model without early stopping
grid_search.fit(X_train, y_train)

# Print best parameters
print("Best Hyperparameters:", grid_search.best_params_)

# Create and train final model with early stopping
best_model = XGBClassifier(
    **grid_search.best_params_,
    eval_metric='auc',
    random_state=42,
    scale_pos_weight=(len(y)-sum(y))/sum(y)
)

# Fit the best model with early stopping
eval_set = [(X_val, y_val)]
best_model.fit(
    X_train, 
    y_train,
    eval_set=eval_set,
    verbose=False
)

# Validation evaluation
val_preds = best_model.predict(X_val)
val_probs = best_model.predict_proba(X_val)[:, 1]

# Performance Metrics
print("Accuracy:", accuracy_score(y_val, val_preds))
print("F1 Score:", f1_score(y_val, val_preds))
print("ROC-AUC Score:", roc_auc_score(y_val, val_probs))

# Generate classification report
print("Classification Report on Validation Set:")
class_report = classification_report(y_val, val_preds, digits=4)
print(class_report)

# Confusion Matrix
cm = confusion_matrix(y_val, val_preds)
print("Confusion Matrix:\n", cm)

# PLOTS
# Confusion Matrix Plot
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['0', '1'], yticklabels=['0', '1'])
plt.title("XGBoost Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.savefig('/Users/vijaysridhar/Documents/xgb_confusion_matrix.png', dpi=300)
plt.close()

# ROC Curve Plot
fpr, tpr, _ = roc_curve(y_val, val_probs)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.3f}')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('XGBoost ROC Curve')
plt.legend(loc="lower right")
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('/Users/vijaysridhar/Documents/xgb_roc_curve.png', dpi=300)
plt.close()

# Feature Importance Plot
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': best_model.feature_importances_
}).sort_values(by='Importance', ascending=False)
plt.figure(figsize=(12, 8))
sns.barplot(x='Importance', y='Feature', data=feature_importance.head(20))
plt.title('XGBoost Feature Importance (Top 20)')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.savefig('/Users/vijaysridhar/Documents/feature_importance_xgb.png', dpi=300)
plt.close()

# Precision-Recall Curve Plot
precision, recall, _ = precision_recall_curve(y_val, val_probs)
avg_precision = average_precision_score(y_val, val_probs)
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='blue', lw=2, label=f'Average Precision = {avg_precision:.3f}')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('XGBoost Precision-Recall Curve')
plt.legend(loc="upper right")
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('/Users/vijaysridhar/Documents/xgb_precision_recall_curve.png', dpi=300)
plt.close()

# Learning Curve
target_col = 'Response'  # Add this line at the beginning with other definitions
train_sizes, train_scores, val_scores = learning_curve(
    best_model, X_scaled, train_df[target_col], cv=3,
    scoring='roc_auc', n_jobs=-1
)
train_mean = np.mean(train_scores, axis=1)
val_mean = np.mean(val_scores, axis=1)
plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_mean, '--', label='Training AUC')
plt.plot(train_sizes, val_mean, label='Cross-validation AUC')
plt.title('XGBoost Forest Learning Curve')
plt.xlabel('Training Set Size')
plt.ylabel('AUC Score')
plt.grid(True)
plt.legend()
plt.savefig('/Users/vijaysridhar/Documents/xgb_learning_curve.png', dpi=300)
plt.close()

# Final Predictions on Test Data
test_predictions = best_model.predict(X_test_scaled)

# Save predictions
submission = pd.DataFrame({
    "ID": np.arange(1, len(test_predictions) + 1),
    "y_hat": test_predictions
})
submission.to_csv("/Users/vijaysridhar/Documents/optimized_xgboost_predictions.csv", index=False)

print("Predictions saved successfully.")
