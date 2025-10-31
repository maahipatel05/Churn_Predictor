# evaluate_model.py
import os
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix, classification_report
from sklearn.inspection import permutation_importance
from sklearn.model_selection import learning_curve
from sklearn.calibration import calibration_curve

FIG_DIR = 'reports'
os.makedirs(FIG_DIR, exist_ok=True)

def load_processed(path='data/processed'):
    data_train = np.load(os.path.join(path, 'train.npz'))
    data_test = np.load(os.path.join(path, 'test.npz'))
    return data_train['X'], data_train['y'], data_test['X'], data_test['y']

def plot_roc_pr(models, X_test, y_test):
    plt.figure(figsize=(8,6))
    for name, model in models.items():
        y_proba = model.predict_proba(X_test)[:,1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr,tpr)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")
    plt.plot([0,1],[0,1],'k--', linewidth=0.8)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves — Model Comparison')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR,'roc_comparison.png'))
    plt.close()

    # PR curves
    plt.figure(figsize=(8,6))
    for name, model in models.items():
        y_proba = model.predict_proba(X_test)[:,1]
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        pr_auc = np.trapz(precision[::-1], recall[::-1])  # rough area
        plt.plot(recall, precision, label=f"{name} (area~{pr_auc:.3f})")
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR,'pr_comparison.png'))
    plt.close()

def plot_confusion_at_thresholds(model, X_test, y_test, thresholds=[0.3,0.4,0.5,0.6,0.7]):
    for thr in thresholds:
        y_proba = model.predict_proba(X_test)[:,1]
        y_pred = (y_proba >= thr).astype(int)
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(4,4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title(f'Confusion Matrix (threshold={thr})')
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, f'confusion_thr_{int(thr*100)}.png'))
        plt.close()

def plot_precision_recall_vs_threshold(model, X_test, y_test):
    y_proba = model.predict_proba(X_test)[:,1]
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
    # thresholds has len = len(precision)-1
    plt.figure(figsize=(8,5))
    plt.plot(thresholds, precision[:-1], label='Precision')
    plt.plot(thresholds, recall[:-1], label='Recall')
    plt.xlabel('Decision threshold')
    plt.ylabel('Score')
    plt.title('Precision & Recall vs Threshold')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR,'precision_recall_vs_threshold.png'))
    plt.close()

def plot_feature_correlation_heatmap(raw_csv='data/raw/sample_saas_customer_data.csv'):
    df = pd.read_csv(raw_csv)
    # Only numeric columns
    num = df.select_dtypes(include=['int64','float64'])
    corr = num.corr()
    plt.figure(figsize=(8,6))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1)
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR,'feature_correlation_heatmap.png'))
    plt.close()

def plot_permutation_importance(model, X_test, y_test, feature_names, n_repeats=10):
    r = permutation_importance(model, X_test, y_test, n_repeats=n_repeats, random_state=42, n_jobs=-1)
    imp = pd.Series(r.importances_mean, index=feature_names).sort_values(ascending=False)
    top = imp.head(12).sort_values()
    plt.figure(figsize=(8,6))
    top.plot(kind='barh')
    plt.title('Permutation Feature Importance (test)')
    plt.xlabel('Mean importance')
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR,'permutation_feature_importance.png'))
    plt.close()

def plot_learning_curve(estimator, X, y, title='Learning Curve'):
    train_sizes, train_scores, test_scores = learning_curve(estimator, X, y, cv=4, scoring='roc_auc', n_jobs=-1,
                                                            train_sizes=np.linspace(0.1,1.0,5), random_state=42)
    train_mean = np.mean(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    plt.figure(figsize=(8,5))
    plt.plot(train_sizes, train_mean, label='Train AUC')
    plt.plot(train_sizes, test_mean, label='CV AUC')
    plt.xlabel('Training set size')
    plt.ylabel('AUC')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    fname = title.lower().replace(' ','_') + '.png'
    plt.savefig(os.path.join(FIG_DIR, fname))
    plt.close()

def plot_calibration_curve(model, X_test, y_test):
    prob_pos = model.predict_proba(X_test)[:,1]
    fraction_of_positives, mean_predicted_value = calibration_curve(y_test, prob_pos, n_bins=10)
    plt.figure(figsize=(6,6))
    plt.plot(mean_predicted_value, fraction_of_positives, "s-", label='Calibration')
    plt.plot([0,1],[0,1],'k--', label='Perfectly calibrated')
    plt.xlabel('Mean predicted probability')
    plt.ylabel('Fraction of positives')
    plt.title('Calibration Curve')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR,'calibration_curve.png'))
    plt.close()

def main():
    print("Loading processed data...")
    X_train, y_train, X_test, y_test = load_processed()

    print("Loading all tuned models from models/ directory...")
    model_dir = 'models'
    models = {}
    # load all *_best.joblib and best_model.joblib
    for fname in os.listdir(model_dir):
        if fname.endswith('_best.joblib') or fname == 'best_model.joblib':
            name = fname.replace('_best.joblib','').replace('.joblib','')
            models[name] = joblib.load(os.path.join(model_dir, fname))

    # Plot ROC & PR comparisons (all models)
    print("Plotting ROC and PR comparisons...")
    plot_roc_pr(models, X_test, y_test)

    # Plot confusion matrices for top model at multiple thresholds
    top_model_name = 'best_model'  # this is the saved canonical name
    top_model = joblib.load(os.path.join(model_dir, 'best_model.joblib'))
    print("Plotting confusion matrices for top model at multiple thresholds...")
    plot_confusion_at_thresholds(top_model, X_test, y_test)

    # Precision/Recall vs threshold for top model
    plot_precision_recall_vs_threshold(top_model, X_test, y_test)

    # Feature correlation heatmap (raw csv)
    print("Plotting feature correlation heatmap...")
    plot_feature_correlation_heatmap()

    # Need feature names after preprocessing: load columns.joblib to get ohe feature names
    cols_info = joblib.load(os.path.join('data/processed','columns.joblib'))
    num_cols = cols_info['num_cols']
    cat_cols = cols_info['cat_cols']
    # reconstruct column names after transformer
    trans = joblib.load(os.path.join('data/processed','transformer.joblib'))
    # get OHE columns (if cat pipeline exists)
    try:
        ohe = trans.named_transformers_['cat'].named_steps['ohe']
        ohe_cols = list(ohe.get_feature_names_out(cat_cols))
    except Exception:
        ohe_cols = []
    feature_names = num_cols + ohe_cols

    # permutation importance (top N)
    print("Plotting permutation importances...")
    plot_permutation_importance(top_model, X_test, y_test, feature_names)

    # learning curve for top model
    print("Plotting learning curve (top model)...")
    plot_learning_curve(top_model, np.vstack([X_train, X_test]), np.concatenate([y_train, y_test]), title='Learning Curve (Top Model)')

    # calibration curve
    print("Plotting calibration curve...")
    plot_calibration_curve(top_model, X_test, y_test)

    # Save a combined classification report for top model (threshold=0.5)
    y_proba = top_model.predict_proba(X_test)[:,1]
    y_pred = (y_proba >= 0.5).astype(int)
    report = classification_report(y_test, y_pred, digits=4)
    with open(os.path.join(FIG_DIR,'classification_report_top_model.txt'),'w') as f:
        f.write(report)

    print("Evaluation plots and reports saved to", FIG_DIR)
    print("Files:", os.listdir(FIG_DIR))

if __name__ == '__main__':
    main()