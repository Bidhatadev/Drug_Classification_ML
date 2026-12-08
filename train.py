
import os
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier


def train_model(X_train, X_val, y_train, y_val):

    numerical_features = ["Age", "Na_to_K"]

    categorical_features = [
        "Sex",
        "BP",
        "Cholesterol"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numerical_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"),
             categorical_features)
        ]
    )

    best_accuracy = -1
    best_depth = None

    print("\nMODEL TRAINING AND VALIDATION")

    for depth in [3, 5, 7, None]:

        model = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", DecisionTreeClassifier(
                max_depth=depth,
                random_state=42
            ))
        ])

        model.fit(X_train, y_train)

        accuracy = model.score(X_val, y_val)

        print(f"Depth: {depth}, Validation Accuracy: {accuracy:.4f}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_depth = depth

    print("\nBEST MAX DEPTH:", best_depth)
    print("BEST VALIDATION ACCURACY:", best_accuracy)

    # Retrain selected model using training + validation data
    import pandas as pd

    X_train_val = pd.concat([X_train, X_val])
    y_train_val = pd.concat([y_train, y_val])

    final_model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=best_depth,
            random_state=42
        ))
    ])

    final_model.fit(X_train_val, y_train_val)

    os.makedirs("models", exist_ok=True)

    joblib.dump(final_model, "models/drug_model.pkl")

    print("\nFINAL MODEL SAVED SUCCESSFULLY")

    return final_model
