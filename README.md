# 🎓 Student Performance Prediction

A machine learning project that predicts student academic performance using demographic, academic, behavioral, and learning-related features.

The project compares multiple machine learning algorithms, including **Logistic Regression, Random Forest, and XGBoost**, and identifies the best-performing model for student performance prediction.

---

## 📌 Project Overview

Student academic performance can be influenced by several factors such as study habits, attendance, parental education, internet access, extracurricular activities, and previous academic performance.

This project uses machine learning to analyze these factors and predict a student's **final academic grade/performance**.

The main model used in this project is **XGBoost**, with **Random Forest** and **Logistic Regression** used for comparison.

---

## 🎯 Objectives

* Analyze factors affecting student academic performance.
* Perform data preprocessing and exploratory data analysis.
* Select relevant features for prediction.
* Train multiple machine learning models.
* Compare model performance using evaluation metrics.
* Identify the most important factors influencing predictions.
* Use the best-performing model for future student predictions.

---

## 🧠 Machine Learning Models

### 1. Logistic Regression

Used as a baseline classification model.

### 2. Random Forest

An ensemble learning algorithm that combines multiple decision trees to make predictions.

### 3. XGBoost ⭐

The primary model of this project.

XGBoost uses gradient boosting with decision trees and is particularly effective for structured/tabular datasets.

---

## 📊 Dataset

The project uses a student performance dataset containing **25,000 student records and 16 features**.

### Example Features

| Feature                 | Description                                 |
| ----------------------- | ------------------------------------------- |
| `age`                   | Student's age                               |
| `gender`                | Student's gender                            |
| `school_type`           | Type of school                              |
| `parent_education`      | Parent's education level                    |
| `study_hours`           | Daily study hours                           |
| `attendance_percentage` | Student attendance                          |
| `internet_access`       | Availability of internet access             |
| `travel_time`           | Travel time to school                       |
| `extra_activities`      | Participation in extracurricular activities |
| `study_method`          | Student's study method                      |
| `math_score`            | Mathematics score                           |
| `science_score`         | Science score                               |
| `english_score`         | English score                               |
| `overall_score`         | Overall academic score                      |
| `final_grade`           | Final performance/grade                     |

---

## ⚙️ Project Workflow

```text
Student Dataset
       ↓
Data Cleaning
       ↓
Exploratory Data Analysis
       ↓
Feature Selection
       ↓
Data Encoding
       ↓
Train/Test Split
       ↓
 ┌──────────────┬──────────────┬──────────────┐
 ↓              ↓              ↓
Logistic      Random Forest   XGBoost
Regression                    ⭐
 ↓              ↓              ↓
 └──────────────┴──────────────┘
                ↓
        Model Evaluation
                ↓
       Model Comparison
                ↓
       Best Performing Model
                ↓
       Student Performance
          Prediction
```

---

## 🔄 Data Preprocessing

Before training the models, the dataset goes through several preprocessing steps:

1. Load the dataset.
2. Check for missing values.
3. Remove duplicate records if necessary.
4. Separate input features and target variable.
5. Encode categorical variables into numerical values.
6. Select relevant features.
7. Split the dataset into training and testing sets.

### Categorical Encoding

Machine learning algorithms require numerical input.

For example:

```text
Internet Access

Yes → 1
No  → 0
```

Similarly, other categorical values are converted into appropriate numerical representations.

---

## 📈 Model Evaluation

The models will be evaluated using metrics such as:

* Accuracy
* Precision
* Recall
* F1-score
* Confusion Matrix

The performance of all three algorithms will be compared to determine which model performs best on the dataset.

---

## 🔍 Feature Importance

XGBoost will also be used to identify important features contributing to student performance predictions.

Example:

```text
Attendance
Study Hours
Previous Academic Performance
Parent Education
Absences
Study Method
```

This helps provide an understanding of **which factors have the greatest influence on student performance**.

---

## 📁 Project Structure

```text
Student-Performance-Prediction/
│
├── data/
│   └── Student_Performance.csv
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│   └── xgboost_model.pkl
│
├── outputs/
│   ├── confusion_matrix.png
│   └── feature_importance.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🛠️ Technologies Used

* **Python**
* **Pandas** – Data manipulation
* **NumPy** – Numerical operations
* **Scikit-learn** – Machine learning and evaluation
* **XGBoost** – Main prediction model
* **Matplotlib** – Data visualization
* **Seaborn** – Statistical visualization
* **Joblib** – Model saving and loading
* **VS Code** – Development environment
* **Git & GitHub** – Version control

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone <your-github-repository-url>
```

### 2. Navigate to the project

```bash
cd Student-Performance-Prediction
```

### 3. Install dependencies

If `pip` works:

```bash
pip install -r requirements.txt
```

If using the Python launcher on Windows:

```bash
py -m pip install -r requirements.txt
```

---

## ▶️ How to Run

### Train the models

```bash
py src/train.py
```

### Evaluate the models

```bash
py src/evaluate.py
```

### Make a prediction

```bash
py src/predict.py
```

---

## 📊 Expected Output

The project will provide:

* Model accuracy comparison
* Precision, recall, and F1-score
* Confusion matrix
* Feature importance visualization
* Final student performance prediction

Example:

```text
Model Performance

Logistic Regression : 82%
Random Forest       : 87%
XGBoost             : 90%

Best Model: XGBoost
```

*The actual results will depend on the dataset and model configuration.*

---

## 💡 Applications

This system can be used for:

* Early identification of students who may need academic support.
* Academic counseling.
* Personalized learning.
* Identifying factors affecting student performance.
* Supporting data-driven educational decisions.

---

## 🔮 Future Enhancements

* Develop a **Streamlit web application** for real-time predictions.
* Add SHAP explainability for individual predictions.
* Add student performance dashboards.
* Provide personalized recommendations for students.
* Deploy the model using a cloud platform.
* Add more academic and behavioral features.
* Implement automated model retraining.

---

## ⚠️ Limitations

* Predictions depend on the quality and representativeness of the dataset.
* Student behavior can change over time.
* Model predictions should support, not replace, academic decision-making.
* Educational data should be handled with appropriate privacy protections.

---

## 👩‍💻 Author

**Manjushree Prabath**

B.Tech – Artificial Intelligence & Data Science

---

## ⭐ Project Highlights

* Machine Learning based student performance prediction
* XGBoost as the primary model
* Random Forest comparison
* Logistic Regression baseline
* Data preprocessing
* Exploratory Data Analysis
* Model evaluation
* Feature importance analysis
* Future-ready for Streamlit deployment

---

## 📜 License

This project is intended for educational and academic purposes.
