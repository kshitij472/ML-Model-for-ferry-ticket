import streamlit as st
import pandas as pd

st.title("Ferry Demand Forecast System 🚢")

# Load data
df = pd.read_csv("DATA.csv")

st.subheader("Raw Data")
st.write(df.head())

st.subheader("Sales Trend")
st.line_chart(df['Sales Count'])

st.success("System Working ✅")