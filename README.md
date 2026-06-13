# 📈 Sales Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.12-blue?style=flat\&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=flat\&logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=flat)
![License](https://img.shields.io/badge/License-MIT-yellow?style=flat)

A machine learning project that predicts product sales based on advertising budgets spent on **TV**, **Radio**, and **Newspaper** channels using multiple regression algorithms.

---

## 📌 Project Overview

This project utilizes the famous **Advertising Dataset** to analyze the relationship between advertising expenditures and product sales. Through comprehensive **Exploratory Data Analysis (EDA)** and multiple regression models, the project aims to accurately forecast future sales and provide actionable business insights.

---

## 📊 Dataset

| Detail              | Info                |
| ------------------- | ------------------- |
| **Source**          | Advertising Dataset |
| **Total Samples**   | 200                 |
| **Target Variable** | Sales               |
| **Features**        | 3                   |

**Features Used:**

* 📺 TV Advertising Budget ($K)
* 📻 Radio Advertising Budget ($K)
* 📰 Newspaper Advertising Budget ($K)

**Target Variable:**

* 💰 Sales ($K)

---

## 🛠️ Tech Stack

| Library        | Purpose                |
| -------------- | ---------------------- |
| `Python 3.12`  | Programming Language   |
| `Pandas`       | Data Manipulation      |
| `NumPy`        | Numerical Computing    |
| `Matplotlib`   | Data Visualization     |
| `Seaborn`      | Statistical Plots      |
| `Scikit-learn` | ML Models & Evaluation |

---

## 🤖 Models Trained & Results

| Model                       | Performance Metric       |
| --------------------------- | ------------------------ |
| Linear Regression           | High Accuracy            |
| Decision Tree Regressor     | Moderate Performance     |
| Random Forest Regressor     | Excellent Performance    |
| Gradient Boosting Regressor | Best Overall Performance |

> 📊 See `output/sales_model_comparison.png` for a visual comparison of all models.

---

## 📁 Project Structure

```bash
Sales-Prediction/
│
├── dataset/
│   └── Advertising.csv
│
├── output/
│   ├── sales_budget_vs_sales.png
│   ├── sales_distribution.png
│   ├── sales_pairplot.png
│   ├── sales_correlation.png
│   ├── sales_actual_vs_predicted.png
│   ├── sales_model_comparison.png
│   └── sales_feature_importance.png
│
├── sales_prediction.py          # Main script with EDA + model training
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

**1. Clone the repository**

```bash
git clone https://github.com/Mayank-Kaneriya1442/Sales-Prediction.git
cd Sales-Prediction
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Run the project**

```bash
python sales_prediction.py
```

---

## 📈 Key Insights

* 📺 **TV advertising budget** shows the strongest correlation with sales.
* 📻 **Radio advertising** also contributes significantly to sales growth.
* 📰 **Newspaper advertising** has comparatively lower influence on sales predictions.
* 🌟 **Gradient Boosting** and **Random Forest** deliver the most accurate predictions.
* 📊 Feature importance analysis highlights which advertising channels drive sales the most.

---

## 📊 Evaluation Metrics

The models were evaluated using:

* 🎯 **R² Score** – Measures prediction accuracy.
* 📉 **Mean Absolute Error (MAE)** – Average prediction error.
* 📏 **Root Mean Squared Error (RMSE)** – Penalizes larger prediction errors.

---

## 🔮 Sample Prediction

The trained model predicts sales for new advertising campaigns.

**Example Input:**

| TV Budget | Radio Budget | Newspaper Budget |
| --------- | ------------ | ---------------- |
| $200K     | $30K         | $10K             |

The best-performing model generates an estimated sales prediction based on these advertising investments.

---

## 👨‍💻 Author

**Mayank Kaneriya**  
[![GitHub](https://img.shields.io/badge/GitHub-Mayank--Kaneriya1442-black?style=flat&logo=github)](https://github.com/Mayank-Kaneriya1442)

---

⭐ **If you found this project helpful, please give it a star!**
