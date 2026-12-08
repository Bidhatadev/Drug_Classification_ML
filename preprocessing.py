def prepare_data(data):

    X = data.drop("Drug", axis=1)
    y = data["Drug"]

    print("\nINPUT FEATURES:")
    print(X.head())

    print("\nTARGET:")
    print(y.head())

    return X, y
