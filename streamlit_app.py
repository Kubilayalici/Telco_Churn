import joblib
import pandas as pd
import streamlit as st

from src.components.data_ingestion import MODEL, load_data

st.set_page_config(page_title="Telco | Müşteri kaybı", layout="wide")


@st.cache_resource
def load_pipeline(modified):
    return joblib.load(MODEL)


@st.cache_data
def examples():
    return load_data()[0]


st.title("Müşteri kaybı analizi")
st.caption("Telco örnek verisi · Bir müşteri profili seçin ve sözleşme koşullarını değiştirin.")
if not MODEL.is_file():
    st.info("Önce proje klasöründe modeli eğitin.")
    st.code("python notebook/model_trainer.py")
    st.stop()

model = load_pipeline(MODEL.stat().st_mtime_ns)
data = examples()
contract = st.radio("Başlangıç profili", ["Month-to-month", "One year", "Two year"],
                    format_func={"Month-to-month": "Aylık", "One year": "Bir yıllık",
                                 "Two year": "İki yıllık"}.get, horizontal=True)
sample = data.loc[data.Contract.eq(contract) & data.TotalCharges.notna()].iloc[0]
fields = {}
groups = {
    "Sözleşme ve ödeme": ["Contract", "tenure", "MonthlyCharges", "TotalCharges",
                          "PaymentMethod", "PaperlessBilling"],
    "Hizmetler": ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
                  "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"],
    "Müşteri profili": ["gender", "SeniorCitizen", "Partner", "Dependents"],
}
names = ["Sözleşme", "Abonelik (ay)", "Aylık ücret", "Toplam ücret", "Ödeme yöntemi",
         "E-fatura", "Telefon", "Birden çok hat", "İnternet", "Çevrim içi güvenlik",
         "Yedekleme", "Cihaz koruması", "Teknik destek", "TV", "Film", "Cinsiyet",
         "İleri yaş (1 = evet)", "Partner", "Bakmakla yükümlü olduğu kişi"]
labels = dict(zip(sum(groups.values(), []), names))
with st.form("profile-" + contract):
    for heading, columns in groups.items():
        st.subheader(heading)
        slots = st.columns(3)
        for i, col in enumerate(columns):
            with slots[i % 3]:
                key = contract + col
                if col == "tenure":
                    value = st.number_input(labels[col], min_value=0, value=int(sample[col]), key=key)
                elif col in ("MonthlyCharges", "TotalCharges"):
                    value = st.number_input(labels[col], min_value=0., value=float(sample[col]), key=key)
                else:
                    options = sorted(data[col].unique().tolist())
                    value = st.selectbox(labels[col], options, index=options.index(sample[col]), key=key)
                fields[col] = value
    submitted = st.form_submit_button("Kaybetme riskini hesapla", type="primary")

if submitted:
    if any((fields[c] == "No internet service") != (fields["InternetService"] == "No")
           for c in groups["Hizmetler"][3:]) or (
            (fields["MultipleLines"] == "No phone service") != (fields["PhoneService"] == "No")):
        st.warning("Telefon veya internet seçimi ek hizmetlerle uyuşmuyor.")
    else:
        row = pd.DataFrame([fields], columns=data.columns)
        score = model.predict_proba(row)[0, 1]
        st.metric("Müşteri kaybı skoru", f"%{100 * score:.1f}")
        st.caption("Model skoru kesin bir olasılık veya sözleşme değişikliğinin nedensel etkisi değildir.")
