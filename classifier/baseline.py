"""
classifier/baseline.py

Loads Person A's flat feature matrix and trains the simplest possible
classifier -- proves the pipeline works end to end before anything fancier.
"""

import os
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def load_features(
    x_path="data_pipeline/features_out/X_flat.npy",
    y_path="data_pipeline/features_out/y.npy",
):
    X = np.load(x_path)
    y = np.load(y_path)
    return X, y


def train_baseline(X, y):
    stratify = y if y.sum() > 1 and (len(y) - y.sum()) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    return clf, X_test, y_test


if __name__ == "__main__":
    print("Running Baseline Random Forest (scikit-learn multi-thread CPU)")
    X, y = load_features()
    print(f"Loaded {X.shape[0]} windows, {int(y.sum())} seizure windows")

    clf, X_test, y_test = train_baseline(X, y)
    accuracy = clf.score(X_test, y_test)
    print(f"Baseline accuracy: {accuracy:.3f}")

    os.makedirs("classifier/saved_models", exist_ok=True)
    joblib.dump(clf, "classifier/saved_models/baseline_rf.pkl")
    np.save("classifier/saved_models/X_test.npy", X_test)
    np.save("classifier/saved_models/y_test.npy", y_test)
    print("Saved model + test set to classifier/saved_models/")
