📊 Sales Forecasting Using Machine Learning
📌 Project Overview

This project focuses on predicting future sales using historical sales data through machine learning techniques. The objective is to analyze past sales patterns, engineer time-based features, and train regression models to forecast future sales accurately.

The project uses time-series forecasting techniques combined with machine learning models such as Linear Regression and XGBoost. Various feature engineering methods like lag features, rolling averages, and seasonal decomposition are applied to improve forecasting performance.

📂 Dataset

The project uses the Walmart Sales Forecast dataset, which contains historical weekly sales data from multiple stores and departments.

Dataset includes:

Store ID

Department ID

Weekly sales

Date

Holiday indicator

Economic indicators (CPI, unemployment)

Environmental features (temperature, fuel price)

The dataset is merged from multiple files:

train.csv

features.csv

stores.csv

🛠️ Tools and Libraries

The project is implemented in Python using the following libraries:

Pandas – data manipulation and preprocessing

NumPy – numerical computations

Matplotlib – data visualization

Scikit-learn – machine learning models and evaluation

XGBoost – gradient boosting regression model

Statsmodels – seasonal decomposition for time-series analysis

⚙️ Project Workflow
1️⃣ Data Preprocessing

Loaded and merged dataset files

Converted date column into datetime format

Sorted data chronologically

Handled missing values

2️⃣ Exploratory Data Analysis (EDA)

Visualized sales trends over time

Observed seasonal patterns in sales

3️⃣ Feature Engineering

To capture temporal patterns, several features were created:

Time-Based Features

Year

Month

Week

Day

Lag Features

Sales from previous 1 week

Sales from previous 4 weeks

Sales from previous 12 weeks

Rolling Statistics

4-week rolling average

12-week rolling average

4️⃣ Seasonal Decomposition

Seasonal decomposition was applied to identify:

Trend

Seasonality

Residual components

This helps understand how sales vary over time.

5️⃣ Model Training

Two regression models were implemented:

Linear Regression

XGBoost Regressor

These models were trained to predict weekly sales.

6️⃣ Time-Aware Validation

Instead of random splitting, the project uses TimeSeriesSplit, which preserves chronological order and avoids data leakage.

7️⃣ Hyperparameter Tuning

Grid Search was used to find optimal parameters for the XGBoost model.

8️⃣ Model Evaluation

Models were evaluated using:

Root Mean Squared Error (RMSE)

9️⃣ Visualization

Results were visualized by plotting:

Actual vs Predicted sales

Feature importance (XGBoost)

📈 Results

The XGBoost model performed better than Linear Regression because it can capture nonlinear relationships and complex seasonal patterns in sales data.

Feature importance analysis showed that lag features and rolling averages were among the most influential predictors for forecasting sales.

📊 Example Visualization

The project includes visualizations such as:

Sales trend over time

Seasonal decomposition plots

Actual vs predicted sales comparison

Feature importance graph
