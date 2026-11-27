import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
# Fetch hsitorical data from NVIDIA
data = yf.download('NVDA', period="2y") # period from the last 2 years stock_price of NVDA 

if data.empty:
   raise ValueError('No data downloaded')

# yfinance returns MultiIndex columns like ('Close','NVDA'); flatten to 'Close'
data.columns = data.columns.get_level_values(0)


#Display NVDIA datas
#print(data.head())
#We need the close of NVDA(End of the day prices)
close = data['Close'] 
#print(close.tail()) # Most recent prices
#print(len(close)) # thhis indicates how many trading days we got
print('Trading days: ', len(close))
# Check stock prices
print('Latest close: ', round(close.iloc[-1],2))


# Clean 
data = data.sort_index() # old -> new
data = data.dropna()# we remove missing val

# we want to calculate returns fromm closing prices 
# (curr_val - yest_val) / yest_val = closing prices
data['return'] = data['Close'].pct_change()  # the idea calcualte 2yrs each day

print(data['return'].tail())

#check features
data['ret_lag1'] = data['return'].shift(1) # yesterday's return
data['ret_lag2'] = data['return'].shift(2) # 2 days ago
# vs data 5-day average
data['ma_5'] = data['Close'].rolling(5).mean() / data['Close']-1
data['vol_10'] = data['return'].rolling(10).std() # recent volatility
data['vol_chg'] = data['Volume'].pct_change() # volume change
data['range'] = (data['High']-data['Low']) / data['Close'] # daily price

features = ["return", "ret_lag1", "ret_lag2", "ma_5", "vol_10", "vol_chg", "range"]

# Our datarget is tomorws return
data['target'] = data['return'].shift(-1)

#Drop the rows after the shifting and rollinng to prevent error (0/0) -> clean
data = data.replace([np.inf, -np.inf],np.nan)
latest_X = data[features].dropna().iloc[[-1]]   # today's features (tomorrow unknown)
S0 = data["Close"].iloc[-1]                     # today's close
data = data.dropna()

#We need to split our dataset
split = int(len(data) * 0.8) # 80% training and 20% test
#now split in into tw tables
train, test = data.iloc[:split], data.iloc[split:]

# our data for the model 
X_train, y_train = train[features],train['target']
X_test, y_test = test[features],test['target']



#Scale to fit on the training data only
scaler = StandardScaler().fit(X_train)
X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)


print(f'Train: {len(X_train)} rows | Test: {len(X_test)} rows')

#Train our model using linearRegression 
model = LinearRegression().fit(X_train,y_train)
pred = model.predict(X_test)


# Eval against the predict 0% change as a baseline 
mae_model = mean_absolute_error(y_test,pred)
mae_base =  mean_absolute_error(y_test,np.zeros(len(y_test)))
print('MAE model:  ', mae_model)

print('MAE baseline:  ', mae_base)

# Tomorrow's predicted price
pred_return = model.predict(scaler.transform(latest_X))[0]
pred_price  = S0 * (1 + pred_return)

print(f"Today's close:        {S0:.2f}")
print(f"Predicted return:     {pred_return:.2%}")
print(f"Predicted price tmrw: {pred_price:.2f}")



"""
# Actual vs predicted returns
plt.figure(figsize=(12, 5))
plt.plot(test.index, y_test, label="Actual return")
plt.plot(test.index, pred,   label="Predicted return")
plt.axhline(0, color="gray", linewidth=0.8)      # the "no change" baseline
plt.title("NVDA: actual vs predicted daily returns (test set)")
plt.ylabel("Daily return")
plt.legend()
plt.show()
"""


