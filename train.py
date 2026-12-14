
import os
import time
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score


def create_preprocessor():

    numeric_features = ["Age", "Na_to_K"]
    categorical_features = ["Sex", "BP", "Cholesterol"]

    return ColumnTransformer([
        ("num", "passthrough", numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ])


def train_model(X_train, X_val, y_train, y_val):

    cv_strategy = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    models = {}
    comparison = {}

    decision_tree = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", DecisionTreeClassifier(random_state=42))
    ])

    decision_tree_params = {
        "classifier__criterion": ["gini", "entropy"],
        "classifier__max_depth": [3, 4, 5, 6, 7, None],
        "classifier__min_samples_split": [2, 5, 10],
        "classifier__min_samples_leaf": [1, 2, 4]
    }

    print("\nDECISION TREE HYPERPARAMETER TUNING")

    dt_search = GridSearchCV(
        decision_tree,
        decision_tree_params,
        cv=cv_strategy,
        scoring="accuracy",
        n_jobs=-1
    )

    start_time = time.perf_counter()
    dt_search.fit(X_train, y_train)
    dt_time = time.perf_counter() - start_time

    dt_model = dt_search.best_estimator_
    dt_predictions = dt_model.predict(X_val)

    dt_validation_accuracy = accuracy_score(y_val, dt_predictions)

    print("\nBEST DECISION TREE PARAMETERS")
    print(dt_search.best_params_)

    random_forest = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", RandomForestClassifier(
            random_state=42,
            n_jobs=1
        ))
    ])

    rf_params = {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 5, 10],
        "classifier__min_samples_split": [2, 5],
        "classifier__min_samples_leaf": [1, 2]
    }

    print("\nRANDOM FOREST HYPERPARAMETER TUNING")

    rf_search = GridSearchCV(
        random_forest,
        rf_params,
        cv=cv_strategy,
        scoring="accuracy",
        n_jobs=-1
    )

    start_time = time.perf_counter()
    rf_search.fit(X_train, y_train)
    rf_time = time.perf_counter() - start_time

    rf_model = rf_search.best_estimator_
    rf_predictions = rf_model.predict(X_val)

    rf_validation_accuracy = accuracy_score(y_val, rf_predictions)

    print("\nBEST RANDOM FOREST PARAMETERS")
    print(rf_search.best_params_)

    agreement = accuracy_score(dt_predictions, rf_predictions)

    comparison["Decision Tree"] = {
        "Cross-Validation Accuracy": dt_search.best_score_ * 100,
        "Validation Accuracy": dt_validation_accuracy * 100,
        "Training Time (seconds)": dt_time
    }

    comparison["Random Forest"] = {
        "Cross-Validation Accuracy": rf_search.best_score_ * 100,
        "Validation Accuracy": rf_validation_accuracy * 100,
        "Training Time (seconds)": rf_time
    }

    print("\nALGORITHM COMPARISON")

    comparison_df = pd.DataFrame(comparison).T

    print(comparison_df.round(2).to_string())

    print("\nPREDICTION AGREEMENT")
    print(f"Agreement: {agreement * 100:.2f}%")
    print(f"Disagreement: {(1 - agreement) * 100:.2f}%")

    X_combined = pd.concat([X_train, X_val])
    y_combined = pd.concat([y_train, y_val])

    models["Decision Tree"] = dt_model
    models["Random Forest"] = rf_model

    os.makedirs("models", exist_ok=True)

    for name, model in models.items():

        model.fit(X_combined, y_combined)

        filename = name.lower().replace(" ", "_")

        joblib.dump(model, f"models/{filename}_model.pkl")

        if name == "Decision Tree":
            joblib.dump(model, "models/drug_model.pkl")

        print(f"\n{name} model saved successfully.")

    return models, X_combined, y_combined
