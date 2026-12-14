
import pandas as pd
import os


def load_data():

    file_path = "data/drug200.csv"

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    data = pd.read_csv(file_path)

    print("\nDATASET LOADED SUCCESSFULLY")
    print("Dataset Shape:", data.shape)

    print("\nFIRST FIVE RECORDS")
    print(data.head())

    print("\nDATASET INFORMATION")
    data.info()

    print("\nMISSING VALUES")
    print(data.isnull().sum())

    return data
