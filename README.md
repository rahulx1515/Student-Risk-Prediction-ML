# 🎓 Student Risk Prediction using Machine Learning

## 🚀 Project Overview
This project predicts whether a student is at academic risk using Machine Learning models.

It compares multiple classification algorithms and applies threshold tuning to improve recall for at-risk students.

---

## 🎯 Problem Statement
Educational platforms often struggle to identify students who may fail or drop behind.

This system predicts student risk based on:

- Attendance
- Assignment Score
- Quiz Score
- Study Hours
- Previous Exam Score

---

## 🧠 ML Approach

- Logistic Regression
- Decision Tree (with depth control)
- Threshold tuning for recall optimization
- Feature importance analysis
- Model serialization using pickle

---

## 📊 Model Comparison

| Model | Accuracy | Recall (Risk) |
|--------|----------|---------------|
| Logistic Regression | ~72% | 0.68 |
| Decision Tree (max_depth=3) | ~82% | 0.82 |

Decision Tree provided better recall and reduced false negatives.

---

## 📂 Project Structure

```
Student-Risk-Prediction-ML
│
├── data/
│   └── students.csv
│
├── generate_data.py
├── train_model.py
├── predict.py
├── model.pkl
├── scaler.pkl
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run

1. Install dependencies:
   pip install -r requirements.txt

2. Generate dataset:
   python generate_data.py

3. Train model:
   python train_model.py

4. Run prediction:
   python predict.py

---

## 💡 Key Learning

- Binary classification
- Model comparison
- Threshold tuning
- Feature importance
- Model deployment preparation

---

## 👨‍💻 Author
Rahul   
B.Tech CSE