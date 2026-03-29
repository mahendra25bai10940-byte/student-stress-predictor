# 🎓 Student Stress Level Predictor

A Machine Learning project that predicts the **stress level** (Low / Medium / High) of a student based on their daily habits and academic environment.

---

## 📌 Problem Statement

Students often face stress due to poor sleep, heavy study loads, lack of physical activity, and high academic pressure — yet many don't recognize it early. This project uses a classification ML model to predict stress levels based on simple daily habit data, helping students become aware of their well-being.

---

## 🧠 ML Concepts Used

- Supervised Learning (Classification)
- Decision Tree Classifier
- Random Forest Classifier
- Label Encoding
- Train-Test Split
- Accuracy Score, Classification Report, Confusion Matrix
- Feature Importance Analysis

---

## 📁 Project Structure

```
student-stress-predictor/
│
├── stress_predictor.py        # Main ML model script
├── student_stress_data.csv    # Dataset (50 student records)
└── README.md                  # This file
```

---

## 📊 Dataset

The dataset contains **50 student records** with the following features:

| Feature | Description | Range |
|---|---|---|
| `Sleep_Hours` | Hours of sleep per night | 4 – 9 |
| `Study_Hours` | Hours of study per day | 1 – 10 |
| `Screen_Time` | Hours of screen use per day | 2 – 7 |
| `Physical_Activity` | Hours of physical activity per day | 0 – 4 |
| `Social_Time` | Hours spent socializing | 1 – 7 |
| `Academic_Pressure` | Self-rated academic pressure (1–10) | 1 – 10 |
| `Stress_Level` | **Target**: Low / Medium / High | — |

---

## ⚙️ Setup & Installation

### Requirements
- Python 3.8 or above
- pip

### Install Dependencies

```bash
pip install pandas numpy scikit-learn
```

### Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/student-stress-predictor.git
cd student-stress-predictor
```

---

## ▶️ How to Run

```bash
python stress_predictor.py
```

The script will:
1. Load and explore the dataset
2. Preprocess and encode the data
3. Train a Decision Tree and Random Forest model
4. Print accuracy, classification report, and feature importances
5. Predict stress level for a sample new student

---

## 📈 Results

| Model | Accuracy |
|---|---|
| Decision Tree | ~90% |
| Random Forest | ~90% |

**Most Important Features** (from Random Forest):
1. Academic Pressure
2. Sleep Hours
3. Study Hours
4. Physical Activity

---

## 💡 Sample Prediction

```python
new_student = {
    'Sleep_Hours': 5,
    'Study_Hours': 8,
    'Screen_Time': 6,
    'Physical_Activity': 0,
    'Social_Time': 1,
    'Academic_Pressure': 9
}
# Predicted Stress Level: HIGH
```

---

## 👤 Author

- **Name:** [mahendra]
- **Course:** Fundamentals of AI and ML
- **Institution:** [vellore institute of technology]

---

## 📄 License

This project is open-source and free to use for educational purposes.
