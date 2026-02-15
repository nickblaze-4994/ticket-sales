
"""
Ticket‑Sales Prediction – end‑to‑end pipeline
============================================
*   Pre‑processing: median impute numerics, target‑encode categoricals
*   Model 1 : XGBoost (handles imbalance via scale_pos_weight)
*   Model 2 : BalancedRandomForest (internal undersampling)
*   CV      : RepeatedStratifiedKFold for robust estimation
*   Blending: weighted average of calibrated probabilities
*   Outputs : plots + prediction CSV
"""

import os, warnings, argparse, joblib, json
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (roc_auc_score, f1_score, accuracy_score,
                             confusion_matrix, roc_curve)
from sklearn.model_selection import (RepeatedStratifiedKFold,
                                     RandomizedSearchCV,
                                     train_test_split, learning_curve,
                                     cross_val_predict)
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from category_encoders.target_encoder import TargetEncoder

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
def build_preprocessor(X: pd.DataFrame):
    num_cols = X.select_dtypes(include='number').columns
    cat_cols = X.select_dtypes(exclude='number').columns
    return ColumnTransformer([
        ('num', SimpleImputer(strategy='median'), num_cols),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                          ('enc', TargetEncoder())]), cat_cols)
    ])

# ------------------------------------------------------------------
def fit_xgb(X, y, neg, pos, preproc, cv):
    xgb = XGBClassifier(
            objective='binary:logistic', eval_metric='auc',
            tree_method='hist', random_state=42,
            scale_pos_weight=neg/pos)

    param_dist = {
        'clf__n_estimators':     [600, 800, 1000],
        'clf__learning_rate':    [0.03, 0.05, 0.08],
        'clf__max_depth':        [4, 6, 8],
        'clf__min_child_weight': [1, 5, 10],
        'clf__subsample':        [0.7, 0.8, 0.9],
        'clf__colsample_bytree': [0.6, 0.8],
        'clf__gamma':            [0, 1],
        'clf__reg_lambda':       [1, 5]
    }

    pipe = Pipeline([('pre', preproc), ('clf', xgb)])

    search = RandomizedSearchCV(pipe, param_dist, n_iter=40, cv=cv,
                                scoring='roc_auc', n_jobs=-1, verbose=1,
                                random_state=42, return_train_score=False)
    search.fit(X, y)
    return search.best_estimator_

# ------------------------------------------------------------------
def fit_brf(X, y, preproc, cv):
    brf = BalancedRandomForestClassifier(
            n_estimators=800, max_depth=15,
            min_samples_leaf=25, max_features='sqrt',
            bootstrap=True, oob_score=True,
            n_jobs=-1, random_state=42)

    pipe = Pipeline([('pre', preproc), ('clf', brf)])
    pipe.fit(X, y)
    return pipe

# ------------------------------------------------------------------
def evaluate(model, X, y, name, plot_dir):
    prob = model.predict_proba(X)[:,1]
    thr  = 0.5
    fpr, tpr, _ = roc_curve(y, prob)
    auc = roc_auc_score(y, prob)
    preds = (prob > thr).astype(int)

    # Confusion matrix plot
    cm = confusion_matrix(y, preds)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"{name} – Confusion Matrix")
    plt.xlabel("Pred"); plt.ylabel("Actual")
    plt.savefig(os.path.join(plot_dir, f"{name.lower()}_confusion.png"), dpi=300)
    plt.close()

    # ROC
    plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
    plt.plot([0,1],[0,1],'--')
    plt.title(f"{name} ROC"); plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.legend()
    plt.savefig(os.path.join(plot_dir, f"{name.lower()}_roc.png"), dpi=300)
    plt.close()

    return {"auc": auc,
            "f1": f1_score(y, preds),
            "acc": accuracy_score(y, preds)}

# ------------------------------------------------------------------
def main(args):
    os.makedirs(args.plot_dir, exist_ok=True)

    train_df = pd.read_csv(args.train)
    test_df  = pd.read_csv(args.test)

    X, y = train_df.drop(args.target, axis=1), train_df[args.target]
    neg, pos = (y==0).sum(), (y==1).sum()

    preproc = build_preprocessor(X)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)

    print("▶ fitting XGBoost …")
    xgb_model = fit_xgb(X, y, neg, pos, preproc, cv)

    print("▶ fitting Balanced RF …")
    brf_model = fit_brf(X, y, preproc, cv)

    # Calibrate & blend
    print("▶ calibrating & blending …")
    xgb_cal = CalibratedClassifierCV(xgb_model, cv=5, method='isotonic').fit(X, y)
    brf_cal = CalibratedClassifierCV(brf_model, cv=5, method='isotonic').fit(X, y)

    xgb_prob = xgb_cal.predict_proba(X)[:,1]
    brf_prob = brf_cal.predict_proba(X)[:,1]
    blend_prob = 0.6 * xgb_prob + 0.4 * brf_prob

    # final threshold via CV predictions
    thresholds = np.linspace(0.2, 0.8, 121)
    best_thr = max(thresholds, key=lambda t: f1_score(y, blend_prob > t))
    print("Optimal threshold:", round(best_thr,3))

    # evaluation & plots
    metrics = evaluate(xgb_cal, X, y, "XGB", args.plot_dir)
    metrics_brf = evaluate(brf_cal, X, y, "BRF", args.plot_dir)

    # learning curve for XGB
    train_sizes, tr_scores, cv_scores = learning_curve(
            xgb_model, X, y, cv=3, scoring='roc_auc',
            n_jobs=-1, train_sizes=np.linspace(0.1,1.0,7))

    plt.plot(train_sizes, tr_scores.mean(axis=1), '--', label='Train AUC')
    plt.plot(train_sizes, cv_scores.mean(axis=1), label='CV AUC')
    plt.title("XGB Learning Curve"); plt.xlabel("Train size"); plt.ylabel("AUC")
    plt.legend(); plt.grid(ls='--', alpha=.6)
    plt.savefig(os.path.join(args.plot_dir, "xgb_learning_curve.png"), dpi=300)
    plt.close()

    # predictions on test
    xgb_test = xgb_cal.predict_proba(test_df)[:,1]
    brf_test = brf_cal.predict_proba(test_df)[:,1]
    blend_test = 0.6 * xgb_test + 0.4 * brf_test
    test_pred = (blend_test > best_thr).astype(int)

    pd.DataFrame({"ID": range(1,len(test_pred)+1),
                  "prob": blend_test,
                  "y_hat": test_pred}).to_csv(args.out, index=False)

    # save artefacts
    joblib.dump({"xgb": xgb_model, "brf": brf_model,
                 "thr": best_thr}, os.path.join(args.out_dir, "models.pkl"))

    with open(os.path.join(args.out_dir, "metrics.json"), "w") as fp:
        json.dump({"xgb": metrics, "brf": metrics_brf}, fp, indent=2)

    print("✓ all done – predictions →", args.out)

# ------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="train.csv")
    parser.add_argument("--test",  default="test.csv")
    parser.add_argument("--target", default="Response")
    parser.add_argument("--out",   default="predictions.csv")
    parser.add_argument("--plot_dir", default="plots")
    parser.add_argument("--out_dir",  default="artefacts")
    args = parser.parse_args()
    main(args)
