# train_model.py
import os
import numpy as np
import joblib
import json
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score

def load_npz(path):
    data = np.load(path)
    return data['X'], data['y']

def run(input_dir='data/processed', out_dir='models'):
    os.makedirs(out_dir, exist_ok=True)
    X_train, y_train = load_npz(os.path.join(input_dir, 'train.npz'))
    X_test, y_test = load_npz(os.path.join(input_dir, 'test.npz'))

    # Candidate estimators with small but meaningful grids
    estimators = {
        'logistic': {
            'est': LogisticRegression(max_iter=2000),
            'params': {'C': [0.01, 0.1, 1.0], 'penalty': ['l2'], 'solver':['lbfgs']}
        },
        'random_forest': {
            'est': RandomForestClassifier(random_state=42),
            'params': {'n_estimators':[100,200], 'max_depth':[8,12,20], 'min_samples_leaf':[1,3]}
        },
        'grad_boost': {
            'est': GradientBoostingClassifier(random_state=42),
            'params': {'n_estimators':[100,200], 'learning_rate':[0.05,0.1], 'max_depth':[3,6]}
        }
    }

    results = []
    best_models = {}
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)

    for name, info in estimators.items():
        print(f"\nTraining & tuning: {name}")
        grid = GridSearchCV(info['est'], info['params'], scoring='roc_auc', cv=skf, n_jobs=-1, verbose=1)
        grid.fit(X_train, y_train)
        best = grid.best_estimator_
        print(f"Best params for {name}: {grid.best_params_} | CV best score: {grid.best_score_:.4f}")

        # cross-val on training set for stable estimate
        cv_scores = cross_val_score(best, X_train, y_train, cv=skf, scoring='roc_auc', n_jobs=-1)
        test_auc = roc_auc_score(y_test, best.predict_proba(X_test)[:,1])
        results.append({
            'model': name,
            'best_params': grid.best_params_,
            'cv_mean_auc': float(np.mean(cv_scores)),
            'cv_std_auc': float(np.std(cv_scores)),
            'test_auc': float(test_auc)
        })

        # save each tuned model
        joblib.dump(best, os.path.join(out_dir, f'{name}_best.joblib'))
        best_models[name] = best

    # Save results summary as CSV and JSON
    df = pd.DataFrame(results).sort_values('test_auc', ascending=False)
    df.to_csv(os.path.join(out_dir, 'model_comparison.csv'), index=False)
    with open(os.path.join(out_dir, 'model_comparison.json'), 'w') as f:
        json.dump(results, f, indent=2)

    # Save the top model as best_model.joblib for downstream scripts
    best_row = df.iloc[0]
    top_name = best_row['model']
    top_model = joblib.load(os.path.join(out_dir, f'{top_name}_best.joblib'))
    joblib.dump(top_model, os.path.join(out_dir, 'best_model.joblib'))
    print("\nModel training complete. Models saved in", out_dir)
    print("Model ranking (top -> bottom):")
    print(df[['model','test_auc']].to_string(index=False))

if __name__ == '__main__':
    run()