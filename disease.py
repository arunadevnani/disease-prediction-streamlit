import streamlit as st
import pandas as pd 
from sklearn.linear_model import LogisticRegression

st.title("Disease Prediction App")

# Read CSV
df = pd.read_csv("disease.csv")

st.subheader("Disease Dataset")
st.dataframe(df)

# model
model = LogisticRegression()
X = df[["Age", "BP", "SugarLevel", "Cholesterol", "BMI"]]
Y = df["Disease"]

model.fit(X,Y)

# Input
age = st.number_input("Enter Age:", 0, 100 )
bp = st.number_input("Enter Blood Pressure:", 0, 300)
sugar = st.number_input("Enter Sugar Level:", 0, 500)
cholesterol = st.number_input("Enter Cholesterol Level:", 0, 500)
bmi = st.number_input("Enter BMI:", 0.0, 50.0)

if st.button("Predict Disease"):
    pred = model.predict([[age, bp, sugar, cholesterol, bmi]])


    if pred[0] == 1:
        st.error("Disease Detected")
    else:
        st.success("No Disease Detected")

