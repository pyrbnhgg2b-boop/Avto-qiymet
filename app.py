"""
AVTOMOBİL QİYMƏT PROQNOZU - VEB SAYT (Streamlit)
==================================================
Bu fayl brauzerdə açılan interaktiv sayt yaradır.
Streamlit Cloud bu faylı avtomatik oxuyub canlı sayta çevirir.
"""

import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor

# ----------------------------------------------------------------------
# 1. SƏHİFƏ TƏNZİMLƏMƏLƏRİ
# ----------------------------------------------------------------------
st.set_page_config(page_title="Avtomobil Qiymət Proqnozu", page_icon="🚗")
st.title("🚗 Avtomobil Qiymət Proqnoz Sistemi")
st.write("Marka, il, yürüş və motor həcmini daxil et, təxmini qiyməti gör.")

# ----------------------------------------------------------------------
# 2. MƏLUMAT DƏSTİ (öz real datanla əvəz edə bilərsən)
# ----------------------------------------------------------------------
@st.cache_data
def data_yukle():
    return pd.DataFrame({
        "marka":   ["Toyota", "Toyota", "BMW", "BMW", "Mercedes", "Mercedes",
                    "Hyundai", "Hyundai", "Kia", "Kia", "Toyota", "BMW",
                    "Mercedes", "Hyundai", "Kia", "Toyota", "BMW", "Mercedes"],
        "il":      [2015, 2019, 2012, 2020, 2016, 2021,
                    2014, 2018, 2013, 2020, 2021, 2017,
                    2019, 2022, 2016, 2010, 2015, 2013],
        "km":      [180000, 60000, 220000, 30000, 150000, 20000,
                    190000, 80000, 210000, 25000, 15000, 120000,
                    70000, 10000, 140000, 250000, 170000, 200000],
        "motor":   [1.6, 2.0, 2.5, 3.0, 2.0, 2.5,
                    1.4, 1.6, 1.6, 1.6, 1.8, 2.0,
                    1.6, 1.6, 1.4, 1.6, 2.5, 3.0],
        "qiymet":  [18000, 32000, 15000, 55000, 25000, 60000,
                    12000, 17000, 10000, 19000, 34000, 24000,
                    33000, 21000, 11000, 6000, 19000, 20000]
    })

data = data_yukle()

# ----------------------------------------------------------------------
# 3. MODELİ ÖYRƏTMƏK (saytın hər açılışında bir dəfə, keşlənir)
# ----------------------------------------------------------------------
@st.cache_resource
def model_qur(data):
    marka_encoder = LabelEncoder()
    data = data.copy()
    data["marka_kod"] = marka_encoder.fit_transform(data["marka"])

    X = data[["marka_kod", "il", "km", "motor"]]
    y = data["qiymet"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    return model, marka_encoder

model, marka_encoder = model_qur(data)

# ----------------------------------------------------------------------
# 4. İSTİFADƏÇİ FORMASI
# ----------------------------------------------------------------------
st.subheader("Məlumatları daxil et")

col1, col2 = st.columns(2)

with col1:
    marka = st.selectbox("Marka", options=list(marka_encoder.classes_))
    il = st.number_input("İl", min_value=1990, max_value=2026, value=2018, step=1)

with col2:
    km = st.number_input("Yürüş (km)", min_value=0, max_value=1000000, value=90000, step=1000)
    motor = st.number_input("Motor həcmi (litr)", min_value=0.8, max_value=6.0, value=1.6, step=0.1)

# ----------------------------------------------------------------------
# 5. PROQNOZ DÜYMƏSİ
# ----------------------------------------------------------------------
if st.button("Qiyməti hesabla 🔍", type="primary"):
    marka_kod = marka_encoder.transform([marka])[0]
    giris = pd.DataFrame({
        "marka_kod": [marka_kod], "il": [il], "km": [km], "motor": [motor]
    })
    proqnoz = model.predict(giris)[0]
    proqnoz = round(proqnoz, -2)

    st.success(f"### Təxmini qiymət: {proqnoz:,.0f} AZN")
    st.caption("Qeyd: bu proqnoz nümunə data əsasında hesablanıb, real bazar qiymətindən fərqlənə bilər.")

st.divider()
st.caption("Bu sistem Random Forest maşın öyrənməsi modeli ilə işləyir.")
