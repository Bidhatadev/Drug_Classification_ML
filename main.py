
from data_loader import load_data
from preprocessing import prepare_data
from split_data import split_data
from train import train_model
from evaluate import evaluate_models
from visualize import (
    visualize_tree,
    plot_learning_curves,
    plot_model_comparison
)


def main():

    data = load_data()

    X, y = prepare_data(data)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    models, X_combined, y_combined = train_model(
        X_train,
        X_val,
        y_train,
        y_val
    )

    results = evaluate_models(
        models,
        X_test,
        y_test
    )

    visualize_tree(models["Decision Tree"])

    plot_learning_curves(
        models,
        X_combined,
        y_combined
    )

    plot_model_comparison(results)

    print("\nDRUG CLASSIFICATION PROJECT COMPLETED")
    print("Check the outputs folder for generated graphs.")


if __name__ == "__main__":
    main()
