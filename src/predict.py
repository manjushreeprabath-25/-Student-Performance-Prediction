import pandas as pd
import joblib


# ==========================================
# 1. LOAD MODEL AND ENCODERS
# ==========================================

model = joblib.load("models/student_grade_xgboost.pkl")
feature_encoders = joblib.load("models/feature_encoders.pkl")
target_encoder = joblib.load("models/target_encoder.pkl")


# ==========================================
# 2. GET STUDENT DETAILS
# ==========================================

print("\n===================================")
print("   STUDENT PERFORMANCE PREDICTOR")
print("===================================\n")

age = int(input("Age: "))

gender = input("Gender (male/female/other): ")

school_type = input("School Type (public/private): ")

parent_education = input(
    "Parent Education (high school/graduate/post graduate): "
)

study_hours = float(input("Study Hours: "))

attendance_percentage = float(
    input("Attendance Percentage: ")
)

internet_access = input(
    "Internet Access (yes/no): "
)

travel_time = input(
    "Travel Time (<15 min/15-30 min/30-60 min/>60 min): "
)

extra_activities = input(
    "Extra Activities (yes/no): "
)

study_method = input(
    "Study Method (notes/textbook/group study): "
)

math_score = float(input("Math Score: "))

science_score = float(input("Science Score: "))

english_score = float(input("English Score: "))

overall_score = float(input("Overall Score: "))


# ==========================================
# 3. CREATE INPUT DATAFRAME
# ==========================================

student = pd.DataFrame({
    "age": [age],
    "gender": [gender],
    "school_type": [school_type],
    "parent_education": [parent_education],
    "study_hours": [study_hours],
    "attendance_percentage": [attendance_percentage],
    "internet_access": [internet_access],
    "travel_time": [travel_time],
    "extra_activities": [extra_activities],
    "study_method": [study_method],
    "math_score": [math_score],
    "science_score": [science_score],
    "english_score": [english_score],
    "overall_score": [overall_score]
})


# ==========================================
# 4. ENCODE CATEGORICAL DATA
# ==========================================

for column, encoder in feature_encoders.items():

    student[column] = encoder.transform(student[column])


# ==========================================
# 5. PREDICT
# ==========================================

prediction = model.predict(student)

predicted_grade = target_encoder.inverse_transform(
    prediction
)[0]


# ==========================================
# 6. DISPLAY RESULT
# ==========================================

print("\n===================================")
print("          PREDICTION")
print("===================================")

print("Predicted Final Grade:", predicted_grade.upper())

print("===================================")