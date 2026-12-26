import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report

st.set_page_config(page_title="Fraud Detection", page_icon="👾", layout="wide")

st.title("👾Fraud Detection")
st.caption("Can Machine Learning catch a fraudulent transaction before the money leaves?")
st.write("This model checks **Amount** and **Hour of transaction** to flag suspicious activity. Big amount + strange hour = high risk.")
st.info("Built with Random Forest | Trained on past transactions, tested on transactions it has never seen")
st.divider()

data = {
    'Amount': [500,800,1200,2000,150000,200000,700,900,180000,1000,
               600,250000,1100,1300,170000,750,950,220000,850,1050],
    'Hour':   [10,11,14,15,2,3,12,13,1,16,
               9,2,14,15,3,10,12,1,11,13],
    'Is_Fraud':[0,0,0,0,1,1,0,0,1,0,
                0,1,0,0,1,0,0,1,0,0]
}
df = pd.DataFrame(data)
with st.expander("Records of Fraud"): st.dataframe(df)

X = df[['Amount','Hour']]
y = df['Is_Fraud']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

st.subheader("📊 How well is the model catching fraud?")
st.caption("Accuracy can lie when fraud is rare, so check Recall: of all real fraud, how many did we catch?")

pred = model.predict(X_test)
col1,col2,col3,col4 = st.columns(4)
col1.metric("Accuracy", round(accuracy_score(y_test, pred), 1))
col2.metric("Precision", round(precision_score(y_test, pred, zero_division=0), 1))
col3.metric("Recall", round(recall_score(y_test, pred, zero_division=0), 2))
col4.metric("F1 Score", round(f1_score(y_test, pred, zero_division=0), 2))



st.subheader("Confusion Matrix")
st.write(confusion_matrix(y_test, pred))

st.subheader("Classification Report")
st.text(classification_report(y_test, pred, zero_division=0))

st.divider()
st.caption("🚨 Demo project with sample data. A real bank system would use location, device, card type, and spending history too.")