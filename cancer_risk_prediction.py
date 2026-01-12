from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score

DATA_PATH = (
    Path(__file__).resolve().parent
    / "ds"
    / "cancer-risk-factors (CODECADEMY).xlsx"
)
TARGET = "Risk_Level"
DROP_COLUMNS = ["Patient_ID", "Cancer_Type", "Overall_Risk_Score"]


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    return df.drop(columns=DROP_COLUMNS)


def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[TARGET])
    X = pd.get_dummies(X, drop_first=True)
    y = df[TARGET].map({"Low": 0, "Medium": 1, "High": 2}).astype("int64")
    return X, y


def evaluate_models(X_train, X_test, y_train, y_test) -> pd.DataFrame:
    models = {
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred) * 100
        print(f"Accuracy {name}: {acc:.2f}%")
        results.append({"Model": name, "Accuracy": acc})

    return pd.DataFrame(results).sort_values(by="Accuracy", ascending=False)


def main() -> None:
    df = load_data(DATA_PATH)
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training models... please wait.")
    model_comparison = evaluate_models(X_train, X_test, y_train, y_test)
    print("\nModel comparison:")
    print(model_comparison)


if __name__ == "__main__":
    main()
