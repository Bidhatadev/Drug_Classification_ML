
import pandas as pd

def load_dataset():
    data = pd.read_csv("data/drug200.csv")

    print("\nDATASET LOADED SUCCESSFULLY")
    print("\nFirst 5 Records:")
    print(data.head())

    print("\nDataset Shape:")
    print(data.shape)

    print("\nDataset Information:")
    print(data.info())

    print("\nMissing Values:")
    print(data.isnull().sum())

    return data
