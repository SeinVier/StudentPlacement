import streamlit as st
import joblib
import numpy as np
import pandas as pd

@st.cache_resource
def load_essentials():
    try:
        scaler = joblib.load("artifacts/scaler.pkl")
        features_list = joblib.load("artifacts/feature_names.pkl")
        model_clf = joblib.load("artifacts/model_classifier.pkl")
        model_reg = joblib.load("artifacts/model_regressor.pkl")
        return scaler, features_list, model_clf, model_reg
    except Exception as e:
        st.error(f"Error loading files: {e}")
        return None, None, None, None

scaler, features_list, model_clf, model_reg = load_essentials()

def main():
    st.set_page_config(page_title="Placement Predictor", page_icon="🎓")
    st.title('Student Placement & Salary Prediction')

    if features_list is None:
        st.warning("Pastikan folder 'artifacts' berisi file .pkl yang diperlukan.")
        st.stop()

    st.info("Aplikasi ini memprediksi status penempatan dan estimasi gaji mahasiswa.")

    col1, col2 = st.columns(2)
    with col1:
        cgpa = st.number_input('CGPA (0.0 - 10.0)', 0.0, 10.0, 8.0)
        coding = st.slider('Coding Skill Rating (1-5)', 1, 5, 3)
        internships = st.number_input('Total Internships', 0, 10, 1)
    with col2:
        projects = st.number_input('Total Projects', 0, 20, 2)
        attendance = st.slider('Attendance Percentage (%)', 0, 100, 85)
        backlogs = st.number_input('Current Backlogs', 0, 10, 0)

    if st.button('Predict Outcome'):
        input_df = pd.DataFrame(np.zeros((1, len(features_list))), columns=features_list)
        
        input_df['cgpa'] = cgpa
        input_df['coding_skill_rating'] = coding
        input_df['internships_completed'] = internships
        input_df['projects_completed'] = projects
        input_df['attendance_percentage'] = attendance
        input_df['backlogs'] = backlogs

        scaled_array = scaler.transform(input_df)
        scaled_df = pd.DataFrame(scaled_array, columns=features_list)

        status = model_clf.predict(scaled_df)
        salary = model_reg.predict(scaled_df)

        st.divider()
        if status[0] == 1:
            st.success("### Prediksi: Placed")
            st.metric("Estimasi Salary", f"{salary[0]:.2f}")
        else:
            st.error("### Prediksi: Not Placed")

if __name__ == "__main__":
    main()