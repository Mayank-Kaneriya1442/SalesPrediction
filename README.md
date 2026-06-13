# 📈 Sales Prediction

> Predict product sales based on advertising spend across TV, Radio, and Newspaper channels using Machine Learning regression models.

---

## 📌 Overview

This project aims to predict the **sales of a product** based on the amount invested in different advertising channels — **TV**, **Radio**, and **Newspaper**. By analyzing the relationship between advertising budgets and sales outcomes, the model helps businesses make smarter, data-driven marketing decisions.

---

## 🎯 Objectives

- Explore and visualize the relationship between advertising spend and sales
- Identify which advertising channel has the most impact on sales
- Build and evaluate regression models to predict future sales
- Achieve a reliable R² Score to validate model performance

---

## 📊 Dataset

| Feature | Description |
|---------|-------------|
| `TV` | Advertising budget spent on TV (in thousands) |
| `Radio` | Advertising budget spent on Radio (in thousands) |
| `Newspaper` | Advertising budget spent on Newspaper (in thousands) |
| `Sales` | Units of product sold (target variable) |

- **Source:** Classic advertising dataset (commonly used for regression)
- **Size:** 200 rows × 4 columns

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3776ab?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-f7931e?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c?style=for-the-badge&logo=python&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-3776ab?style=for-the-badge&logo=python&logoColor=white)

---

## 🔍 Project Workflow

```
1. Data Loading & Inspection
        ↓
2. Exploratory Data Analysis (EDA)
   - Distribution plots
   - Correlation heatmap
   - Pairplot visualization
        ↓
3. Feature Engineering & Preprocessing
   - Checking for null values
   - Feature selection
        ↓
4. Model Building
   - Linear Regression
   - Multiple Linear Regression
        ↓
5. Model Evaluation
   - R² Score
   - Mean Absolute Error (MAE)
   - Mean Squared Error (MSE)
        ↓
6. Prediction & Insights
```

---

## 📈 Model Performance

| Model | R² Score | MAE | MSE |
|-------|----------|-----|-----|
| Linear Regression (TV only) | ~0.81 | — | — |
| Multiple Linear Regression | **~0.90** | Low | Low |

> ✅ **Multiple Linear Regression** gave the best results by considering all three advertising channels together.

---

## 💡 Key Insights

- **TV advertising** has the strongest positive correlation with sales
- **Radio** has a moderate positive impact on sales
- **Newspaper** has minimal contribution to sales compared to TV and Radio
- Combining all three features in a multiple regression model significantly improves prediction accuracy

---

## 📁 Project Structure

```
SalesPrediction/
│
├── sales_prediction.ipynb     # Main Jupyter Notebook
├── advertising.csv            # Dataset
├── README.md                  # Project documentation
```

---

## 🚀 How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/Mayank-Kaneriya1442/SalesPrediction.git
   cd SalesPrediction
   ```

2. **Install required libraries**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```

3. **Open the notebook**
   ```bash
   jupyter notebook sales_prediction.ipynb
   ```

---

## 🌐 Connect with Me

[![Portfolio](https://img.shields.io/badge/Portfolio-4CAF50?style=for-the-badge&logo=netlify&logoColor=white)](https://mayankkaneriya1442.netlify.app/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077b5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/mayank-kaneriya-011729363/)
[![GitHub](https://img.shields.io/badge/GitHub-000000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Mayank-Kaneriya1442)
[![Email](https://img.shields.io/badge/Email-d14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:mayankkaneriya15@gmail.com)

---

⭐ *If you found this project helpful, feel free to star the repository!*
