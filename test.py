import pickle
import numpy as np
import pandas as pd

# Load model and scaler
with open("student_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# ---------- INPUT VALIDATION ----------

# Study time
studytime = int(input("Study hours (1–4): "))
if studytime < 1 or studytime > 4:
    print("❌ Study hours must be between 1 and 4.")
    exit()

# Absences
absences = float(input("Absences (0–100): "))
if absences < 0 or absences > 100:
    print("❌ Absences must be between 0 and 100.")
    exit()

# Internal marks
internal = float(input("Internal marks (0–20): "))
if internal < 0 or internal > 20:
    print("❌ Internal marks must be between 0 and 20.")
    exit()

# ---------- PREDICTION ----------

# Use DataFrame to avoid sklearn warning
input_df = pd.DataFrame(
    [[studytime, absences, internal]],
    columns=["studytime", "absences", "G2"]
)

scaled_input = scaler.transform(input_df)

prob = model.predict_proba(scaled_input)[0][1] * 100
result = "PASS" if prob >= 50 else "FAIL"

print("\nPrediction:", result)
print("Confidence:", round(prob, 2), "%")
