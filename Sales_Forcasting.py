import zipfile
import os

zip_path = r"C:\Users\Admins\Desktop\Elevvo Pathways Internship\Task 3 Sales Forcasting Description\archive.zip"  # change to your file name

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall("data")

os.listdir("data")

#Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import xgboost as xgb
from statsmodels.tsa.seasonal import seasonal_decompose

# Load Dataset
train = pd.read_csv("data/train.csv")
features = pd.read_csv("data/features.csv")
stores = pd.read_csv("data/stores.csv")
train.head()

# Merge All Files
df = train.merge(features, on=["Store","Date","IsHoliday"], how="left")
df = df.merge(stores, on="Store", how="left")

df.head()

# Convert Date & Sort
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')

df = df.fillna(method='ffill')

# Exploratory Data Analysis (EDA)
plt.figure(figsize=(10,5))
plt.plot(df['Date'], df['Weekly_Sales'])
plt.title("Weekly Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.show()

# Seasonal Decomposition
import matplotlib as mpl
mpl.rcParams['agg.path.chunksize'] = 10000 # Increased chunk size to handle large data points
decomposition = seasonal_decompose(df['Weekly_Sales'], model='additive', period=52)

decomposition.plot()
plt.show()

# Feature Engineering
# Time Features
df['year'] = df['Date'].dt.year
df['month'] = df['Date'].dt.month
df['week'] = df['Date'].dt.isocalendar().week

#Lag Features
df['lag_1'] = df['Weekly_Sales'].shift(1)
df['lag_4'] = df['Weekly_Sales'].shift(4)
df['lag_12'] = df['Weekly_Sales'].shift(12)

# Rolling Mean
df['rolling_mean_4'] = df['Weekly_Sales'].rolling(4).mean()
df['rolling_mean_12'] = df['Weekly_Sales'].rolling(12).mean()

df = df.dropna()

#Feature Selection
features = [
'Store','Dept','Temperature','Fuel_Price','CPI','Unemployment',
'year','month','week',
'lag_1','lag_4','lag_12',
'rolling_mean_4','rolling_mean_12'
]

X = df[features]
y = df['Weekly_Sales']

# Time-Aware Validation
tscv = TimeSeriesSplit(n_splits=5)

# Train Models
# Linear Regression
lr = LinearRegression()

for train_index, test_index in tscv.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]

lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)

rmse_lr = np.sqrt(mean_squared_error(y_test, pred_lr))
print("Linear Regression RMSE:", rmse_lr)


# XGBoost Model
model = xgb.XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=6
)

model.fit(X_train, y_train)

pred_xgb = model.predict(X_test)

rmse_xgb = np.sqrt(mean_squared_error(y_test, pred_xgb))
print("XGBoost RMSE:", rmse_xgb)

# Hyperparameter Tuning
from sklearn.model_selection import GridSearchCV

params = {
'max_depth':[4,6,8],
'n_estimators':[100,200],
'learning_rate':[0.01,0.05]
}

grid = GridSearchCV(
    xgb.XGBRegressor(),
    params,
    cv=3,
    scoring='neg_mean_squared_error'
)

grid.fit(X_train, y_train)
print(grid.best_params_)

# Actual vs Predicted Visualization
plt.figure(figsize=(10,5))
plt.plot(y_test.values[:200], label="Actual")
plt.plot(pred_xgb[:200], label="Predicted")
plt.legend()
plt.title("Actual vs Predicted Sales")
plt.show()

#Feature Importance (XGBoost)
xgb.plot_importance(model)
plt.show()

print("Linear Regression RMSE:", rmse_lr)
print("XGBoost RMSE:", rmse_xgb)