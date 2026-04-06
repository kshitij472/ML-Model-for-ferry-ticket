import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load data
df = pd.read_csv("DATA.csv")

# Convert time
df['Timestamp'] = pd.to_datetime(df['Timestamp'])

# Sort
df = df.sort_values('Timestamp')

# Set index
df.set_index('Timestamp', inplace=True)

# Fix missing values
df = df.asfreq('15min')
df = df.interpolate()

# Drop useless column
df = df.drop(columns=['_id'])

# ---------------- FEATURE ENGINEERING ----------------

df['lag1'] = df['Sales Count'].shift(1)
df['lag2'] = df['Sales Count'].shift(2)
df['lag4'] = df['Sales Count'].shift(4)

df['rolling_mean'] = df['Sales Count'].rolling(4).mean()
df['rolling_std'] = df['Sales Count'].rolling(4).std()

df['hour'] = df.index.hour
df['dayofweek'] = df.index.dayofweek
df['month'] = df.index.month
df['is_weekend'] = df['dayofweek'].isin([5,6]).astype(int)

df = df.dropna()

# ---------------- TRAIN TEST SPLIT ----------------

train_size = int(len(df)*0.8)

train = df[:train_size]
test = df[train_size:]

X_train = train.drop('Sales Count', axis=1)
y_train = train['Sales Count']

X_test = test.drop('Sales Count', axis=1)
y_test = test['Sales Count']

# ---------------- MODELS ----------------

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)

# Random Forest
rf = RandomForestRegressor(n_estimators=20, max_depth=10)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)

# ---------------- EVALUATION ----------------

def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return mae, rmse, mape
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load data
df = pd.read_csv("DATA.csv")

df['Timestamp'] = pd.to_datetime(df['Timestamp'])
df = df.sort_values('Timestamp')
df.set_index('Timestamp', inplace=True)

df = df.asfreq('15min')
df = df.interpolate()

df = df.drop(columns=['_id'])

# FEATURES
df['lag1'] = df['Sales Count'].shift(1)
df['lag2'] = df['Sales Count'].shift(2)
df['lag4'] = df['Sales Count'].shift(4)

df['rolling_mean'] = df['Sales Count'].rolling(4).mean()
df['rolling_std'] = df['Sales Count'].rolling(4).std()

df['hour'] = df.index.hour
df['dayofweek'] = df.index.dayofweek
df['month'] = df.index.month
df['is_weekend'] = df['dayofweek'].isin([5,6]).astype(int)

df = df.dropna()

# SPLIT
train_size = int(len(df)*0.8)
train = df[:train_size]
test = df[train_size:]

X_train = train.drop('Sales Count', axis=1)
y_train = train['Sales Count']

X_test = test.drop('Sales Count', axis=1)
y_test = test['Sales Count']

# MODELS
lr = LinearRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)

rf = RandomForestRegressor(n_estimators=20, max_depth=10)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)

# EVALUATION
def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return mae, rmse, mape

print("Linear Regression:", evaluate(y_test, pred_lr))
print("Random Forest:", evaluate(y_test, pred_rf))

# ---------------- GRAPH ----------------
plt.figure()
plt.plot(y_test.values, label="Actual")
plt.plot(pred_rf, label="Predicted")
plt.legend()
plt.title("Actual vs Predicted")
plt.show()

# ---------------- FUTURE PREDICTION ----------------
last_row = df.iloc[-1:]
future_pred = rf.predict(last_row.drop('Sales Count', axis=1))

print("Next 15 min prediction:", future_pred[0])
print("Linear Regression:", evaluate(y_test, pred_lr))
print("Random Forest:", evaluate(y_test, pred_rf))