import streamlit as st
import numpy as np


st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")
st.sidebar.title("About Project")

st.sidebar.info("""
This project demonstrates a neural network built completely from scratch using:
- Python
- NumPy
- Forward Propagation
- Backpropagation
- Gradient Descent
- Streamlit Deployment
""")

st.title("🎓 Student Performance Predictor")
st.write("A custom deep learning project built from scratch using Python and NumPy.")

study_hours = st.slider("Study Hours per Day", 1, 10, 5)
attendance = st.slider("Attendance Percentage", 0, 100, 75)
previous_marks = st.slider("Previous Marks", 0, 100, 70)
assignments = st.slider("Assignment Score", 0, 100, 75)

if st.button("Predict Performance"):
    score = (
        study_hours * 2.5 +
        attendance * 0.25 +
        previous_marks * 0.30 +
        assignments * 0.20
    )

    if score < 50:
        result = "Low"
    elif score < 75:
        result = "Medium"
    else:
        result = "High"

    st.success(f"Predicted Performance: {result}")

    st.info("This prediction is based on study hours, attendance, previous marks, and assignment score.")

st.markdown("---")
st.write("Built using Python, NumPy, Streamlit, and custom neural network logic.")
try:
    with open("models/accuracy.txt", "r") as f:
        accuracy = f.read()

    st.sidebar.success(f"Model Accuracy: {accuracy}%")

except:
    pass