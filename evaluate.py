
import os
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


def evaluate_models(models, X_test, y_test):

    os.makedirs("outputs", exist_ok=True)

    results = {}

    for name, model in models.items():

        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            y_pred,
            average="weighted",
            zero_division=0
        )

        results[name] = {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-Score": f1
        }

        print(f"\n{name.upper()} TEST PERFORMANCE")
        print(f"Accuracy:  {accuracy * 100:.2f}%")
        print(f"Precision: {precision * 100:.2f}%")
        print(f"Recall:    {recall * 100:.2f}%")
        print(f"F1-Score:  {f1 * 100:.2f}%")

        print("\nCLASSIFICATION REPORT")
        print(classification_report(
            y_test,
            y_pred,
            zero_division=0
        ))

        labels = model.classes_

        cm = confusion_matrix(
            y_test,
            y_pred,
            labels=labels
        )

        total = cm.sum()

        print("\nTRUE POSITIVE, TRUE NEGATIVE, FALSE POSITIVE AND FALSE NEGATIVE")

        for i, label in enumerate(labels):

            tp = cm[i, i]
            fn = cm[i, :].sum() - tp
            fp = cm[:, i].sum() - tp
            tn = total - tp - fn - fp

            print(f"\nClass: {label}")
            print(f"True Positive:  {tp}")
            print(f"True Negative:  {tn}")
            print(f"False Positive: {fp}")
            print(f"False Negative: {fn}")

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=labels
        )

        display.plot(cmap="Blues", values_format="d")
        plt.title(f"{name} Confusion Matrix")
        plt.tight_layout()

        filename = name.lower().replace(" ", "_")

        plt.savefig(f"outputs/{filename}_confusion_matrix.png")
        plt.close()

    print("\nFINAL MODEL COMPARISON")

    for name, metrics in results.items():

        print(f"\n{name}")

        for metric, value in metrics.items():
            print(f"{metric}: {value * 100:.2f}%")

    return results
