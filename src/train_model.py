"""
Imbalanced classification with multiple undersampling and ensemble prediction.
Evaluates Random Forest, SVM, and XGBoost using 5-fold CV and external test set.
Metrics: AUC and Top 0.5% Hit Rate.
"""

import os
import argparse
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline, clone
from sklearn.utils import resample
from xgboost import XGBClassifier


def evaluate_model(model, X_val, y_val):
    """Calculate AUC and Top 0.5% hit rate."""
    probs = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, probs)

    n_val = len(y_val)
    top_k = max(1, int(np.ceil(n_val * 0.005)))
    top_idx = np.argsort(probs)[-top_k:]
    hit_rate = y_val.iloc[top_idx].mean()
    return auc, hit_rate


def main(data_path, test_size=0.2, n_undersamples=5, random_state=42):
    # Load data
    print(f"Loading data from {data_path}")
    data = pd.read_csv(data_path)
    print(f"Dataset shape: {data.shape}")
    X = data.iloc[:, 1:-1]
    y = data.iloc[:, -1]

    # Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")

    # Model definitions
    models = {
        "Random Forest": Pipeline([
            ('scaler', StandardScaler()),
            ('model', RandomForestClassifier(
                class_weight='balanced_subsample',
                n_jobs=-1,
                random_state=random_state
            ))
        ]),
        "SVM": Pipeline([
            ('scaler', StandardScaler()),
            ('model', SVC(
                class_weight='balanced',
                probability=True,
                kernel='rbf',
                random_state=random_state
            ))
        ]),
        "XGBoost": XGBClassifier(
            scale_pos_weight=np.sum(y_train == 0) / np.sum(y_train == 1),
            eval_metric='auc',
            use_label_encoder=False,
            random_state=random_state
        )
    }

    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    results = {}

    # Create model output directory
    os.makedirs("models", exist_ok=True)

    for model_name, model in models.items():
        print(f"\n--- Training {model_name} ---")
        fold_metrics = {'auc': [], 'top0_5p': []}
        final_models = []

        # Cross‑validation with multiple undersampling
        for train_idx, val_idx in kf.split(X_train, y_train):
            X_fold_train = X_train.iloc[train_idx]
            y_fold_train = y_train.iloc[train_idx]
            X_fold_val = X_train.iloc[val_idx]
            y_fold_val = y_train.iloc[val_idx]

            fold_auc_scores = []
            fold_top_scores = []

            for sample_iter in range(n_undersamples):
                # Separate majority and minority
                majority_class = y_fold_train.value_counts().idxmax()
                if majority_class in [0, 1]:
                    minority_class = 1 - majority_class
                else:
                    minority_class = y_fold_train.unique()[0]

                X_majority = X_fold_train[y_fold_train == majority_class]
                y_majority = y_fold_train[y_fold_train == majority_class]
                X_minority = X_fold_train[y_fold_train == minority_class]
                y_minority = y_fold_train[y_fold_train == minority_class]

                # Undersample majority
                X_majority_under = resample(
                    X_majority,
                    n_samples=len(X_minority),
                    replace=False,
                    random_state=random_state + sample_iter
                )
                y_majority_under = resample(
                    y_majority,
                    n_samples=len(y_minority),
                    replace=False,
                    random_state=random_state + sample_iter
                )

                X_under = pd.concat([X_majority_under, X_minority])
                y_under = pd.concat([y_majority_under, y_minority])

                model_clone = clone(model)
                model_clone.fit(X_under, y_under)
                auc, hit = evaluate_model(model_clone, X_fold_val, y_fold_val)

                fold_auc_scores.append(auc)
                fold_top_scores.append(hit)

            fold_metrics['auc'].append(np.mean(fold_auc_scores))
            fold_metrics['top0_5p'].append(np.mean(fold_top_scores))

        # Train final models on full training set (multiple undersampling)
        for sample_iter in range(n_undersamples):
            majority_class = y_train.value_counts().idxmax()
            if majority_class in [0, 1]:
                minority_class = 1 - majority_class
            else:
                minority_class = y_train.unique()[0]

            X_majority = X_train[y_train == majority_class]
            y_majority = y_train[y_train == majority_class]
            X_minority = X_train[y_train == minority_class]
            y_minority = y_train[y_train == minority_class]

            X_majority_under = resample(
                X_majority,
                n_samples=len(X_minority),
                replace=False,
                random_state=random_state + sample_iter
            )
            y_majority_under = resample(
                y_majority,
                n_samples=len(y_minority),
                replace=False,
                random_state=random_state + sample_iter
            )

            X_under = pd.concat([X_majority_under, X_minority])
            y_under = pd.concat([y_majority_under, y_minority])

            model_clone = clone(model)
            model_clone.fit(X_under, y_under)
            final_models.append(model_clone)

        # External evaluation (average probabilities)
        test_probs = np.zeros(len(X_test))
        for m in final_models:
            test_probs += m.predict_proba(X_test)[:, 1]
        test_probs /= len(final_models)

        test_auc = roc_auc_score(y_test, test_probs)
        n_test = len(y_test)
        top_k = max(1, int(np.ceil(n_test * 0.005)))
        top_idx = np.argsort(test_probs)[-top_k:]
        test_hit = y_test.iloc[top_idx].mean()

        results[model_name] = {
            'cv_auc_mean': np.mean(fold_metrics['auc']),
            'cv_auc_std': np.std(fold_metrics['auc']),
            'cv_top0_5p_mean': np.mean(fold_metrics['top0_5p']),
            'cv_top0_5p_std': np.std(fold_metrics['top0_5p']),
            'test_auc': test_auc,
            'test_top0_5p': test_hit,
            'models': final_models
        }

        # Save models
        model_filename = f"models/{model_name.replace(' ', '_')}_models.pkl"
        with open(model_filename, 'wb') as f:
            pickle.dump(final_models, f)
        print(f"Saved {model_filename}")

    # Print summary
    print("\n" + "=" * 90)
    print("Model Evaluation Summary (TOP 0.5% Hit Rate)")
    print("=" * 90)
    print(f"{'Model':<15} | {'CV AUC (Mean±Std)':^25} | {'CV Top0.5% (Mean±Std)':^25} | {'Test AUC':^10} | {'Test Top0.5%':^12}")
    print("-" * 90)
    for name, m in results.items():
        cv_auc = f"{m['cv_auc_mean']:.4f} ± {m['cv_auc_std']:.4f}"
        cv_top = f"{m['cv_top0_5p_mean']:.4f} ± {m['cv_top0_5p_std']:.4f}"
        print(f"{name:<15} | {cv_auc:^25} | {cv_top:^25} | {m['test_auc']:^10.4f} | {m['test_top0_5p']:^12.4f}")
    print("=" * 90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train imbalanced classifiers with undersampling ensemble.")
    parser.add_argument("--data", type=str, required=True, help="Path to CSV file (features and last column as target)")
    parser.add_argument("--test_size", type=float, default=0.2, help="Proportion of test set (default: 0.2)")
    parser.add_argument("--n_undersamples", type=int, default=5, help="Number of undersampling iterations (default: 5)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()

    main(args.data, args.test_size, args.n_undersamples, args.seed)