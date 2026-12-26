# 👾 Fraud Detection System

A Machine Learning app that flags suspicious transactions based on transaction amount and hour.

**Live App:** https://xuvctmdra2aktmrjmccjmf.streamlit.app/
**Author:** Victor Evie 

## What it does
Fraudsters often move big money at strange hours.

This model learns that pattern from past transactions and predicts:
- **0 = Normal transaction**
- **1 = Fraud**

Features used:
- `Amount` - how much was transferred
- `Hour` - what time the transaction happened

## Model Performance
The data is split into training and testing, so the model is judged on transactions it has never seen before.

The app shows:
- **Accuracy** - how often the model is right overall
- **Precision** - when it flags fraud, how often it is correct
- **Recall** - of all real fraud, how many it caught
- **F1 Score** - balance of Precision and Recall
- **Confusion Matrix**
- **Classification Report**

Recall matters most here. Missing real fraud costs a bank more than a false alarm.

## Tech Used
- Python
- Streamlit
- Pandas
- Scikit-learn
- Random Forest Classifier

