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

df = pd.DataFrame({
    "Amount": [5000, 12000, 8000, 45000, 3000, 20000, 15000, 60000, 7000, 25000,
               9000, 18000, 55000, 4000, 30000, 11000, 75000, 6000, 22000, 14000,
               85000, 95000, 70000, 120000, 40000, 15000, 90000, 65000, 20000, 110000,
               50000, 80000, 30000, 100000, 45000, 25000, 88000, 72000, 18000, 95000],
    "Hour":   [10, 14, 9, 13, 11, 16, 8, 15, 12, 17,
               10, 19, 14, 9, 20, 13, 18, 7, 15, 11,
               2, 3, 1, 0, 14, 2, 4, 23, 15, 2,
               3, 1, 22, 0, 13, 3, 2, 4, 16, 1],
    "Fraud":  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
               0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
               1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
               1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
})
st.subheader("📁 Summary of the Data")

col1, col2, col3 = st.columns(3)
col1.metric("Total Transactions", len(df))
col2.metric("Fraud Cases", int(df["Fraud"].sum()))
col3.metric("Normal Cases", int((df["Fraud"] == 0).sum()))

st.write("Average amount - Normal vs Fraud:")
st.bar_chart(df.groupby("Fraud")["Amount"].mean())

st.write("Amount vs Hour (1 = Fraud, 0 = Normal):")
st.scatter_chart(df, x="Hour", y="Amount", color="Fraud")

st.divider()
   
with st.expander("Records of Fraud"): st.dataframe(df)

X = df[['Amount','Hour']]
y = df['Fraud']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)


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