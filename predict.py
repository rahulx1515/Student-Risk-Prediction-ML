import pickle
import numpy as np

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Load scaler
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Manual Student Input
attendance = float(input("Enter Attendance (%): "))
assignment = float(input("Enter Assignment Score: "))
quiz = float(input("Enter Quiz Score: "))
study_hours = float(input("Enter Study Hours: "))
prev_exam = float(input("Enter Previous Exam Score: "))

# Create input array
student_data = np.array([[attendance, assignment, quiz, study_hours, prev_exam]])

# Scale input
student_data_scaled = scaler.transform(student_data)

# Predict
prediction = model.predict(student_data_scaled)
probability = model.predict_proba(student_data_scaled)

risk_percent = probability[0][1] * 100

print("\n--- Prediction Result ---")
if prediction[0] == 1:
    print(f"⚠ Student is AT RISK ({risk_percent:.2f}% probability)")
else:
    print(f"✅ Student is SAFE ({100-risk_percent:.2f}% confidence)")