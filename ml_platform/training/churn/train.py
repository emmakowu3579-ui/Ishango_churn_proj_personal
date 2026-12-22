import json
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo


def main() -> None:
    # 1. Fetch UCI Iranian Churn dataset (ID 563)
    print("Fetching UCI Iranian Churn dataset (ID 563)...")
    dataset = fetch_ucirepo(id=563)
    X = dataset.data.features
    y = dataset.data.targets.iloc[:, 0]

    print(f"Dataset shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts(normalize=True).round(3)}\n")

    # 2. Stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Build and train the pipeline
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    # 4. Evaluate on the holdout set
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}\n")

    # 5. Save pipeline and feature names
    models_dir = Path(__file__).resolve().parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "churn_pipeline.joblib"
    features_path = models_dir / "feature_names.json"

    joblib.dump(pipeline, model_path)
    with open(features_path, "w", encoding="utf-8") as f:
        json.dump(list(X.columns), f, indent=2)

    print(f"Saved model to: {model_path}")
    print(f"Saved feature names to: {features_path}")


if __name__ == "__main__":
    main()
