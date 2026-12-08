
import os
import matplotlib.pyplot as plt

from sklearn.tree import plot_tree


def visualize_model(model):

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()

    os.makedirs("outputs", exist_ok=True)

    plt.figure(figsize=(30, 18))

    plot_tree(
        classifier,
        feature_names=feature_names,
        class_names=[
            str(c) for c in classifier.classes_
        ],
        filled=True,
        rounded=True,
        fontsize=9,
        proportion=False,
        impurity=True
    )

    plt.title(
        "Drug Classification - Decision Tree",
        fontsize=18
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/decision_tree.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nDecision Tree Generated Successfully!")
    print("Saved at: outputs/decision_tree.png")
