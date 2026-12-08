
from data_loader import load_dataset
from preprocessing import prepare_data
from split_data import split_dataset
from train import train_model
from evaluate import evaluate_model
from visualize import visualize_model


def main():

    print("\nDrug Classification Project\n")

    data = load_dataset()

    X, y = prepare_data(data)

    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test
    ) = split_dataset(X, y)

    model = train_model(
        X_train,
        X_val,
        y_train,
        y_val
    )

    evaluate_model(
        model,
        X_test,
        y_test
    )

    visualize_model(model)

    print("\nModel training completed.")
    print("Trained model saved in models/drug_model.pkl")


if __name__ == "__main__":
    main()
