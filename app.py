import streamlit as st
import pandas as pd
import joblib


# ==========================================
# LOAD MODEL
# ==========================================

model = joblib.load("models/student_grade_xgboost.pkl")
feature_encoders = joblib.load("models/feature_encoders.pkl")
target_encoder = joblib.load("models/target_encoder.pkl")


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)


# ==========================================
# TITLE
# ==========================================

st.title("🎓 Student Performance Prediction System")

st.write(
    "Enter the student's academic and personal details "
    "to predict the final grade."
)


# ==========================================
# INPUTS
# ==========================================

st.header("Student Information")

col1, col2 = st.columns(2)

with col1:

    age = st.number_input(
        "Age",
        min_value=10,
        max_value=30,
        value=17
    )

    gender = st.selectbox(
        "Gender",
        ["male", "female", "other"]
    )

    school_type = st.selectbox(
        "School Type",
        ["public", "private"]
    )

    parent_education = st.selectbox(
        "Parent Education",
        ["high school", "graduate", "post graduate"]
    )

    study_hours = st.number_input(
        "Study Hours",
        min_value=0.0,
        max_value=15.0,
        value=5.0
    )

    attendance_percentage = st.number_input(
        "Attendance Percentage",
        min_value=0.0,
        max_value=100.0,
        value=75.0
    )

    internet_access = st.selectbox(
        "Internet Access",
        ["yes", "no"]
    )


with col2:

    travel_time = st.selectbox(
        "Travel Time",
        ["<15 min", "15-30 min", "30-60 min", ">60 min"]
    )

    extra_activities = st.selectbox(
        "Extra Activities",
        ["yes", "no"]
    )

    study_method = st.selectbox(
        "Study Method",
        ["notes", "textbook", "group study"]
    )

    math_score = st.number_input(
        "Math Score",
        min_value=0.0,
        max_value=100.0,
        value=60.0
    )

    science_score = st.number_input(
        "Science Score",
        min_value=0.0,
        max_value=100.0,
        value=60.0
    )

    english_score = st.number_input(
        "English Score",
        min_value=0.0,
        max_value=100.0,
        value=60.0
    )

    overall_score = st.number_input(
        "Overall Score",
        min_value=0.0,
        max_value=100.0,
        value=60.0
    )


# ==========================================
# PREDICTION
# ==========================================

if st.button("🔮 Predict Final Grade"):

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


    # Encode categorical columns
    for column, encoder in feature_encoders.items():
        student[column] = encoder.transform(student[column])


    # Predict
    prediction = model.predict(student)

    predicted_grade = target_encoder.inverse_transform(
        prediction
    )[0]


    # Display result
    st.success(
        f"🎯 Predicted Final Grade: {predicted_grade.upper()}"
    )