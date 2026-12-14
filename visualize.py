
import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import plot_tree
from sklearn.model_selection import learning_curve, StratifiedKFold


def visualize_tree(model):

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()

    os.makedirs("outputs", exist_ok=True)

    plt.figure(figsize=(24, 12))

    plot_tree(
        classifier,
        feature_names=feature_names,
        class_names=classifier.classes_,
        filled=True,
        rounded=True,
        fontsize=8
    )

    plt.title("Drug Classification Decision Tree")
    plt.tight_layout()
    plt.savefig("outputs/decision_tree.png")
    plt.close()

    print("\nDECISION TREE GRAPH SAVED")


def plot_learning_curves(models, X, y):

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    train_sizes = np.linspace(0.2, 1.0, 5)

    plt.figure(figsize=(10, 6))

    for name, model in models.items():

        sizes, train_scores, validation_scores = learning_curve(
            model,
            X,
            y,
            train_sizes=train_sizes,
            cv=cv,
            scoring="accuracy",
            n_jobs=-1
        )

        train_mean = train_scores.mean(axis=1)
        validation_mean = validation_scores.mean(axis=1)

        plt.plot(
            sizes,
            train_mean,
            marker="o",
            label=f"{name} Training"
        )

        plt.plot(
            sizes,
            validation_mean,
            marker="o",
            linestyle="--",
            label=f"{name} Cross-Validation"
        )

    plt.title("Learning Curves: Decision Tree vs Random Forest")
    plt.xlabel("Number of Training Records")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("outputs/learning_curves.png")
    plt.close()

    print("LEARNING CURVE SAVED")


def plot_model_comparison(results):

    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]

    model_names = list(results.keys())

    x = np.arange(len(metrics))
    width = 0.35

    plt.figure(figsize=(10, 6))

    for i, name in enumerate(model_names):

        values = [
            results[name][metric]
            for metric in metrics
        ]

        plt.bar(
            x + i * width,
            values,
            width,
            label=name
        )

    plt.title("Decision Tree vs Random Forest")
    plt.xlabel("Evaluation Metrics")
    plt.ylabel("Score")
    plt.xticks(x + width / 2, metrics)
    plt.ylim(0, 1.1)
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/model_comparison.png")
    plt.close()

    print("MODEL COMPARISON GRAPH SAVED")
