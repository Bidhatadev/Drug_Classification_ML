
import joblib
import pandas as pd


def predict_drug():

    model = joblib.load("models/drug_model.pkl")

    print("\nDrug Classification Prediction\n")

    age = int(input("Enter Age: "))

    sex = input("Enter Sex (M/F): ").upper()

    bp = input("Enter BP (LOW/NORMAL/HIGH): ").upper()

    cholesterol = input(
        "Enter Cholesterol (NORMAL/HIGH): "
    ).upper()

    na_to_k = float(input("Enter Na_to_K ratio: "))

    patient = pd.DataFrame([{
        "Age": age,
        "Sex": sex,
        "BP": bp,
        "Cholesterol": cholesterol,
        "Na_to_K": na_to_k
    }])

    prediction = model.predict(patient)

    print("\nPredicted Drug Category:", prediction[0])


if __name__ == "__main__":
    predict_drug()
