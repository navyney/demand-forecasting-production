from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import pandas as pd
import matplotlib.pyplot as plt

# get data
df = pd.read_csv('data/train.csv')

# change Date column to datetime type
df['Date'] = pd.to_datetime(df['Date'])

# sort by Date
df = df.sort_values('Date')

# sum Weekly_Sales by Date
weekly_sales = df.groupby('Date', as_index=False)['Weekly_Sales'].sum()

print(weekly_sales.head())
print("\nShape:", weekly_sales.shape)

plt.figure(figsize=(12,5))
plt.plot(weekly_sales['Date'], weekly_sales['Weekly_Sales'])
plt.title("Total Weekly Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Weekly Sales")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# create lag features
weekly_sales['lag_1'] = weekly_sales['Weekly_Sales'].shift(1)
weekly_sales['lag_2'] = weekly_sales['Weekly_Sales'].shift(2)

# remove rows with NaN values
weekly_sales = weekly_sales.dropna()

print(weekly_sales.head())

# split x and y
X = weekly_sales[['lag_1', 'lag_2']]
y = weekly_sales['Weekly_Sales']

# use first 80% of data for training
split_index = int(len(weekly_sales) * 0.8)
X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("Train size:", len(X_train))
print("Test size:", len(X_test))

# train model
model = LinearRegression()
model.fit(X_train, y_train)

# predict on test set
y_pred = model.predict(X_test)

# evaluate model
mae = mean_absolute_error(y_test, y_pred)
print("Mean Absolute Error on Test Set:", mae)

# plot actual vs predicted
test_dates = weekly_sales['Date'].iloc[split_index:]  # dates ของ test set

plt.figure(figsize=(12,5))
plt.plot(test_dates, y_test.values, label='Actual')
plt.plot(test_dates, y_pred, label='Predicted')
plt.title("Actual vs Predicted (Test Set)")
plt.xlabel("Date")
plt.ylabel("Weekly Sales")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()

# save figure for README
plt.savefig("notebook/actual_vs_pred.png", dpi=200)
plt.show()
print("Saved plot: notebook/actual_vs_pred.png")

# forecast next 12 weeks
future_weeks = 12
last_data = weekly_sales.copy()

future_predictions = []

for i in range(future_weeks):
    last_row = last_data.iloc[-1]
    
    new_lag_1 = last_row['Weekly_Sales']
    new_lag_2 = last_data.iloc[-2]['Weekly_Sales']
    
    X_future = [[new_lag_1, new_lag_2]]
    y_future = model.predict(X_future)[0]
    
    next_date = last_row['Date'] + pd.Timedelta(weeks=1)
    
    new_row = {
        'Date': next_date,
        'Weekly_Sales': y_future,
        'lag_1': new_lag_1,
        'lag_2': new_lag_2
    }
    
    last_data = pd.concat([last_data, pd.DataFrame([new_row])], ignore_index=True)
    future_predictions.append((next_date, y_future))

future_df = pd.DataFrame(future_predictions, columns=['Date', 'Forecast'])

print("\nFuture 12 Weeks Forecast:")
print(future_df)

# for PowerBI ja
future_df.to_csv("data/future_12_weeks_forecast.csv", index=False)
print("Saved file: data/future_12_weeks_forecast.csv")