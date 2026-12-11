
import pandas as pd
import joblib

model = joblib.load("models/drug_model.pkl")

print("\nDrug Classification Prediction")

age = int(input("Enter Age: "))
sex = input("Enter Sex (M/F): ").upper()
bp = input("Enter BP (LOW/NORMAL/HIGH): ").upper()
cholesterol = input("Enter Cholesterol (NORMAL/HIGH): ").upper()
na_to_k = float(input("Enter Na_to_K ratio: "))

patient = pd.DataFrame([{
    "Age": age,
    "Sex": sex,
    "BP": bp,
    "Cholesterol": cholesterol,
    "Na_to_K": na_to_k
}])

prediction = model.predict(patient)
probabilities = model.predict_proba(patient)[0]

predicted_drug = prediction[0]
predicted_index = list(model.classes_).index(predicted_drug)
confidence = probabilities[predicted_index]

print("\nPREDICTION RESULT")
print("Predicted Drug Category:", predicted_drug)
print(f"Model Probability: {confidence * 100:.2f}%")

print("\nPROBABILITY FOR EACH CATEGORY")

for drug, probability in zip(model.classes_, probabilities):
    print(f"{drug}: {probability * 100:.2f}%")
