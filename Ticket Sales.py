# TICKET SALES PREDICTION - XGBOOST WITH VISUALIZATIONS

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_curve, auc
from xgboost import XGBClassifier

# Set the style for visualizations
sns.set_theme(style="whitegrid") # Apply seaborn's whitegrid style
sns.set_palette("Blues_r")

# Load the training and test datasets
train_file = "Ticket Sales Project(in).csv"
test_file = "Ticket Sales Project - Testing Data.csv"
train_df = pd.read_csv(train_file)
test_df = pd.read_csv(test_file)

# Separate features and target from training data
X = train_df.drop('Response', axis=1)
y = train_df['Response']

# Feature Scaling using StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Scale the test features using the same scaler
X_test_scaled = scaler.transform(test_df)

# Train-Validation Split for model evaluation
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y, test_size=0.2, stratify=y, random_state=42
)

# Initialize XGBoost classifier
xgb_clf = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)

# Set up hyperparameter grid for tuning
param_grid = {
    'n_estimators': [100, 200],        # number of trees
    'max_depth': [3, 6],              # tree depth
    'learning_rate': [0.1, 0.01],     # shrinkage rate
    'subsample': [1.0, 0.8]           # fraction of data to use per tree
}

# Stratified k-fold setup for cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Configure GridSearchCV to find the best hyperparameters
grid_search = GridSearchCV(
    estimator=xgb_clf,
    param_grid=param_grid,
    cv=cv,
    scoring='f1',
    n_jobs=-1,
    verbose=1,
    refit=True
)
# Perform grid search on the training portion
grid_search.fit(X_train, y_train)

# Get the best estimator and its parameters
best_model = grid_search.best_estimator_
print("Best Hyperparameters:", grid_search.best_params_)

# Model Evaluation on the validation set
val_preds = best_model.predict(X_val)
val_proba = best_model.predict_proba(X_val)[:, 1]

# Calculate evaluation metrics
val_accuracy = accuracy_score(y_val, val_preds)
val_f1 = f1_score(y_val, val_preds)
print(f"Validation Accuracy: {val_accuracy:.4f}")
print(f"Validation F1-score: {val_f1:.4f}")

# Generate classification report
print("Classification Report on Validation Set:")
class_report = classification_report(y_val, val_preds, digits=4)
print(class_report)

# Compute confusion matrix
cm = confusion_matrix(y_val, val_preds)
print("Confusion Matrix (Actual vs Predicted):")
print(cm)

# VISUALIZATION 1: Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['0', '1'], yticklabels=['0', '1'])
plt.title("XGBoost Confusion Matrix", fontsize=14, fontweight='bold')
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.savefig('xgb_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.close()

# VISUALIZATION 2: ROC Curve
fpr, tpr, thresholds = roc_curve(y_val, val_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.3f}')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('XGBoost ROC Curve', fontsize=14, fontweight='bold')
plt.legend(loc="lower right")
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('xgb_roc_curve.png', dpi=300, bbox_inches='tight')
plt.close()

# VISUALIZATION 3: Feature Importance
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': best_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

# Plot top 20 features
plt.figure(figsize=(12, 8))
top_features = feature_importance.head(20)
ax = sns.barplot(x='Importance', y='Feature', data=top_features)
for i in ax.containers:
    ax.bar_label(i, fmt='%.3f')
plt.title('XGBoost Feature Importance', fontsize=14, fontweight='bold')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('feature_importance_xgb.png', dpi=300, bbox_inches='tight')
plt.close()

# VISUALIZATION 4: Precision-Recall Curve
from sklearn.metrics import precision_recall_curve, average_precision_score

precision, recall, _ = precision_recall_curve(y_val, val_proba)
average_precision = average_precision_score(y_val, val_proba)

plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='blue', lw=2, 
         label=f'Average Precision = {average_precision:.3f}')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('XGBoost Precision-Recall Curve', fontsize=14, fontweight='bold')
plt.legend(loc="upper right")
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('xgb_precision_recall_curve.png', dpi=300, bbox_inches='tight')
plt.close()

# Train final model on full training data
final_model = XGBClassifier(**grid_search.best_params_, 
                           use_label_encoder=False, 
                           eval_metric='logloss', 
                           random_state=42)
final_model.fit(X_scaled, y)

# Generate predictions on the test dataset
test_predictions = final_model.predict(X_test_scaled)

# Save predictions to CSV
output_df = pd.DataFrame({
    "ID": np.arange(1, len(test_predictions) + 1),
    "y_hat": test_predictions
})
output_df.to_csv("xgboost_predictions.csv", index=False)
print("Test set predictions saved to xgboost_predictions.csv")

# VISUALIZATION 5: Learning Curve
from sklearn.model_selection import learning_curve

train_sizes, train_scores, val_scores = learning_curve(
    XGBClassifier(**grid_search.best_params_, use_label_encoder=False, 
                 eval_metric='logloss', random_state=42),
    X_scaled, y, train_sizes=np.linspace(0.1, 1.0, 10),
    cv=5, scoring='roc_auc', n_jobs=-1)

# Calculate mean and standard deviation for training scores
train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
# Calculate mean and standard deviation for validation scores
val_mean = np.mean(val_scores, axis=1)
val_std = np.std(val_scores, axis=1)

plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_mean, '--', color="blue", label="Training AUC")
plt.plot(train_sizes, val_mean, color="red", label="Cross-validation AUC")
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, color="blue", alpha=0.1)
plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, color="red", alpha=0.1)
plt.title('XGBoost Learning Curve', fontsize=14, fontweight='bold')
plt.xlabel('Training Set Size')
plt.ylabel('AUC Score')
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig('xgb_learning_curve.png', dpi=300, bbox_inches='tight')
plt.close()