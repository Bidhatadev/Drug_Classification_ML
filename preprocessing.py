
def prepare_data(data):

    X = data.drop("Drug", axis=1)
    y = data["Drug"]

    print("\nDATA PREPROCESSING COMPLETED")
    print("Features:", list(X.columns))
    print("Target: Drug")

    return X, y
