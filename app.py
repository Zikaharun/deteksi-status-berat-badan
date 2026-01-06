import streamlit as st
import pandas as pd
import joblib as joblib

# load model dan preprocessing tools
clf = joblib.load("decision_tree_model.joblib")
jk_encoder = joblib.load("jk_encoder.joblib")
scaler = joblib.load("scaler.joblib")

st.title("Aplikasi Prediksi BMI dengan Decision Tree")

jk = st.selectbox("Jenis kelamin", options=["Laki-laki", "Perempuan"])
tb = st.number_input("Tinggi badan (cm)", min_value=100, max_value=220)
bb = st.number_input("Berat badan (kg)", min_value=30, max_value=200, value=95)

if st.button("Prediksi"):
    #dataframe dari input user
    new_data = pd.DataFrame({
        "Jenis Kelamin": [jk],
        "Tinggi Badan": [tb],
        "Berat Badan": [bb]
    })

    gender_map = {"Laki-laki": 0, "Perempuan": 1}
    new_data["Jenis Kelamin"] = new_data["Jenis Kelamin"].map(gender_map)

    new_data_scaled = scaler.transform(new_data)

    pred = clf.predict(new_data_scaled)

    bmi_labels = {
        0: "kurus kering",
        1: "kurus",
        2: "normal",
        3: "gemuk",
        4: "obesitas",
        5: "obesitas morbid"
    }

    status = bmi_labels.get(pred[0], "Tidak diketahui")

    st.success(f"Status berat badan Anda: {status} (Label {pred[0]})")

