import pandas as pd
import numpy as np

np.random.seed(42)

rows = 200

attendance = np.random.randint(30, 100, rows)
assignment = np.random.randint(20, 100, rows)
quiz = np.random.randint(20, 100, rows)
study_hours = np.random.randint(1, 5, rows)
prev_exam = np.random.randint(20, 100, rows)

# Risk logic (realistic rule-based)
risk = []
for i in range(rows):
    avg_score = (assignment[i] + quiz[i] + prev_exam[i]) / 3
    if attendance[i] < 50 or avg_score < 50:
        risk.append(1)
    else:
        risk.append(0)

data = pd.DataFrame({
    "attendance": attendance,
    "assignment": assignment,
    "quiz": quiz,
    "study_hours": study_hours,
    "prev_exam": prev_exam,
    "risk": risk
})

data.to_csv("data/students.csv", index=False)

print("Dataset created successfully with 200 rows!")