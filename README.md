# 🚢 Ferry Ticket Demand Forecasting System

## 📌 Overview

This project predicts short-term ferry ticket demand using machine learning and time-series forecasting. It helps ferry operators make proactive decisions instead of reacting to crowd situations.

## 🎯 Objectives

* Forecast ticket demand for next 15 min to 2 hours
* Improve ferry scheduling
* Support crowd management and safety planning

## 📊 Dataset

The dataset contains:

* Timestamp (15-minute intervals)
* Sales Count (tickets sold)
* Redemption Count (tickets used)

## ⚙️ Methodology

* Data preprocessing and time-series formatting
* Feature engineering:

  * Lag features
  * Rolling statistics
  * Time-based features
* Model training:

  * Linear Regression
  * Random Forest Regressor

## 📈 Results

* Random Forest performed better than Linear Regression
* Model successfully captures short-term demand patterns

## 🚀 Features

* Demand forecasting
* Trend visualization
* Short-term prediction (next 15 minutes)

## 🖥️ Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* Matplotlib
* Streamlit

## ▶️ How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 🌐 Deployment

Streamlit App Link: (Add your deployed link here)

## 📄 Research Paper
https://docs.google.com/document/d/1O-5v9NiVEBkXKpU1NJSP4jKwJva6Rz2kgt8hxWdTE_o/edit?tab=t.0



## 📌 Conclusion

This project demonstrates how machine learning can improve real-world transportation systems by providing predictive insights.

---

## 👨‍💻 Author

Your Name
Kshitij Chauhan