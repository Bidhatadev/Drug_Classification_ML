
import os
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold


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
    print("Testing 108 combinations...")

    dt_search = GridSearchCV(
        decision_tree,
        decision_tree_params,
        cv=cv_strategy,
        scoring="accuracy",
        n_jobs=-1
    )

    dt_search.fit(X_train, y_train)

    print("\nBEST DECISION TREE PARAMETERS")
    print(dt_search.best_params_)
    print(f"Cross-Validation Accuracy: {dt_search.best_score_ * 100:.2f}%")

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
    print("Testing 24 combinations...")

    rf_search = GridSearchCV(
        random_forest,
        rf_params,
        cv=cv_strategy,
        scoring="accuracy",
        n_jobs=-1
    )

    rf_search.fit(X_train, y_train)

    print("\nBEST RANDOM FOREST PARAMETERS")
    print(rf_search.best_params_)
    print(f"Cross-Validation Accuracy: {rf_search.best_score_ * 100:.2f}%")

    models["Decision Tree"] = dt_search.best_estimator_
    models["Random Forest"] = rf_search.best_estimator_

    X_combined = pd.concat([X_train, X_val])
    y_combined = pd.concat([y_train, y_val])

    os.makedirs("models", exist_ok=True)

    for name, model in models.items():

        train_accuracy = model.score(X_train, y_train)
        validation_accuracy = model.score(X_val, y_val)

        print(f"\n{name} PERFORMANCE")
        print(f"Training Accuracy:   {train_accuracy * 100:.2f}%")
        print(f"Validation Accuracy: {validation_accuracy * 100:.2f}%")

        model.fit(X_combined, y_combined)

        filename = name.lower().replace(" ", "_")

        joblib.dump(model, f"models/{filename}_model.pkl")

        if name == "Decision Tree":
            joblib.dump(model, "models/drug_model.pkl")

        print(f"{name} model saved successfully.")

    return models, X_combined, y_combined
