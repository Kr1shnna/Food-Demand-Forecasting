# 🍽️ Food Demand Forecasting

## Overview

Food Demand Forecasting is a machine learning project that predicts the number of food orders using historical sales and promotional data. Accurate demand forecasting helps food service providers optimize inventory, reduce food waste, improve operational efficiency, and enhance customer satisfaction.

The project applies data preprocessing, feature engineering, regression modeling, and model evaluation to build a predictive system capable of estimating future food demand.

> **Note:** This repository contains work completed as part of an academic data science project.

---

# Features

* Historical food demand analysis
* Data preprocessing and cleaning
* Feature engineering
* Regression-based demand prediction
* Interactive prediction interface
* Performance evaluation using regression metrics
* Data visualization and insights

---

# Technologies Used

### Programming Language

* Python

### Libraries

* Pandas
* NumPy
* Matplotlib
* Scikit-learn

### Machine Learning

* Random Forest Regressor
* Linear Regression
* Feature Engineering

### Development Tools

* Google Colab
* Git
* GitHub

---

# Dataset

The project uses a historical food demand dataset containing information such as:

* Week
* Center ID
* Meal ID
* Checkout Price
* Base Price
* Promotional Offers
* Homepage Featured
* Number of Orders

---

# Project Workflow

## 1. Data Collection

Load historical food demand data.

↓

## 2. Data Preprocessing

* Handle missing values
* Convert data types
* Encode categorical variables
* Scale and clean data

↓

## 3. Feature Engineering

Generate additional features including:

* Discount Percentage
* Price Ratio
* Promotion Effect
* Promotional Combination
* Price–Promotion Interaction

↓

## 4. Model Training

Train regression models to predict future food demand.

Models explored include:

* Linear Regression
* Random Forest Regression

↓

## 5. Model Evaluation

Evaluate model performance using:

* Mean Squared Error (MSE)
* Root Mean Squared Error (RMSE)
* R² Score

↓

## 6. Prediction

The trained model predicts the expected number of food orders based on user-provided input features.

---

# Project Structure

```text
Food-Demand-Forecasting/

│

├── dataset/

├── notebooks/

├── models/

├── app/

├── images/

├── requirements.txt

├── README.md

├── LICENSE

└── .gitignore
```

---

# Applications

* Restaurant demand forecasting
* Inventory planning
* Food delivery optimization
* Supply chain management
* Catering services
* Business analytics

---

# Skills Demonstrated

* Data Science
* Machine Learning
* Regression Analysis
* Feature Engineering
* Data Visualization
* Predictive Analytics
* Python Programming
* Data Preprocessing
* Model Evaluation

---

# Future Enhancements

* Time-series forecasting models
* XGBoost and LightGBM integration
* Deep learning-based forecasting
* Cloud deployment
* Interactive dashboard
* Real-time demand prediction

---

# License

This project is licensed under the MIT License.
