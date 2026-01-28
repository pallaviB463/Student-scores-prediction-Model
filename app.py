import streamlit as st  
import numpy as np
import joblib
import warnings
warnings.filterwarnings("ignore")

model=joblib.load('best_student_marks_model.pkl')
st.title("Student Marks Prediction")

study_hours=st.slider("Study Hours",0.0,12.0,2.0)
attendence=st.slider("Attendance Percentage",0.0,100.0,75.0)
mental_health=st.slider("Mental Health Score",0.0,10.0,5.0)
sleep_hours=st.slider("Sleep Hours",0.0,12.0,6.0)
part_time_job=st.selectbox("Part Time Job",["Yes","No"])
part_time_job=1 if part_time_job=="Yes" else 0

if st.button("Predict Marks"):
    input_data=np.array([[study_hours,attendence,mental_health,sleep_hours,part_time_job]])
    prediction=model.predict(input_data)[0]
    prediction=max(0,min(100,prediction))
    st.success(f"Predicted Marks: {prediction:.2f}")