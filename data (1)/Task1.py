import pandas, matplotlib.pyplot as plt, numpy
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
df = pandas.read_csv('FuelPrice_NSW.csv')

# Task 1.1
df['PriceUpdatedDate']= pandas.to_datetime(df['PriceUpdatedDate'])
df['PriceUpdatedDate']= df['PriceUpdatedDate'].dt.date

df = df.drop_duplicates(keep='last')

# plt.plot(df['PriceUpdatedDate'], df['Price'])
# plt.show()
# From here I can state a valid range of (95,235) as the spikes in the data are implausible prices
df = df[(df['Price'] >= 95) & (df['Price'] <= 235)]

# print(df)

daily_min=df.groupby(['FuelCode','PriceUpdatedDate'])['Price'].min().reset_index().rename(columns={'Price':'DailyMinPrice'})

print(daily_min)

fuelcodes = df['FuelCode'].unique()
# print(fuelcodes)
# stations = df['ServiceStationName'].unique()
# print(stations)

# For fuel station "7-Eleven Minchinbury", plot daily price for "E10" and "U91"
stationPrice=df[df['ServiceStationName']=='7-Eleven Minchinbury']
# print(stationPrice)

for fuel in ['E10', 'U91']:
    subf = stationPrice[stationPrice['FuelCode'] == fuel]
    plt.plot(subf['PriceUpdatedDate'], subf['Price'], label=fuel)
plt.legend()
plt.xticks(rotation=45)
plt.show()
# It is clear that the prices have a very similar trend.

# box plot comparing daily prices across all available FuelCodes
stationPrice.boxplot(column='Price', by='FuelCode')

plt.title("Price against FuelCode")
plt.xlabel("FuelCode")
plt.ylabel("Price")
plt.show()
# It is clear that fuel LPG has a much lower price than all other groups.
# Also, station "7-Eleven Minchinbury" does not have fuel "DL".

# Task 1.2

def build_dataset(df, station, fuel):
    # filter to relevant station + fuel
    sub = df[(df['ServiceStationName']==station)&(df['FuelCode']==fuel)].copy()
    sub['PriceUpdatedDate'] = pandas.to_datetime(sub['PriceUpdatedDate'])
    sub = sub.sort_values('PriceUpdatedDate')
    # remove duplicates
    sub = sub.groupby('PriceUpdatedDate', as_index=False).last()
    # set date as index
    sub = sub.set_index('PriceUpdatedDate').asfreq('D')
    # forward fill missing prices
    sub['Price'] = sub['Price'].ffill()
    # forward fill latitude and longitude if missing
    sub['Latitude'] = sub['Latitude'].ffill()
    sub['Longitude'] = sub['Longitude'].ffill()
    # restore column
    sub = sub.reset_index()
    # convert date to numeric (days since first date)
    sub['DateNumeric'] = (sub['PriceUpdatedDate'] - sub['PriceUpdatedDate'].min()).dt.days
    # build lag features
    for i in range(1, 33):
        sub[f'day_{i}'] = sub['Price'].shift(i)
    sub['target'] = sub['Price'].shift(-1)
    # drop missing rows
    sub = sub.dropna().reset_index(drop=True)
    return sub


# Do prediction on station "7-Eleven Croydon Park" and Fuel code "E10"
stationChosen = "7-Eleven Croydon Park"
codeChosen = "E10"
# Just change here if we want a different prediction

dataset = build_dataset(df,station=stationChosen,fuel=codeChosen)
# print(dataset)
def train_val_test_split(df, val_ratio, test_ratio):
    # We don't want a random split here as future data will leak into model
    df = df.sort_values('PriceUpdatedDate').reset_index(drop=True)
    n = len(df)
    test_start   = round(n * float(1 - test_ratio))
    val_start    = round(n * float(1 - val_ratio-test_ratio))
    train = df.iloc[:val_start].reset_index(drop=True)
    val   = df.iloc[val_start:test_start].reset_index(drop=True)
    test  = df.iloc[test_start:].reset_index(drop=True)
    return train, val, test

train, val, test = train_val_test_split(dataset, val_ratio=0.1, test_ratio=0.1)
#print(train['PriceUpdatedDate'].min(), train['PriceUpdatedDate'].max())
#print(val['PriceUpdatedDate'].min(), val['PriceUpdatedDate'].max())
#print(test['PriceUpdatedDate'].min(), test['PriceUpdatedDate'].max())

# No overlapping. Good.
# All features: lag + additional
lag_cols = [f'day_{i}' for i in range(1, 33)]
additional_cols = ['DateNumeric', 'Latitude', 'Longitude']
all_features = lag_cols + additional_cols

# Extract X and y
X_train = train[all_features].values
X_val   = val[all_features].values
X_test  = test[all_features].values

y_train = train['target'].values
y_val   = val['target'].values
y_test  = test['target'].values
print(len(y_test))

# Scale all features using MinMaxScaler
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled   = scaler.transform(X_val)
X_test_scaled  = scaler.transform(X_test)

# Convert to torch tensors
X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)

X_val_t   = torch.tensor(X_val_scaled, dtype=torch.float32)
y_val_t   = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)

X_test_t  = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_t  = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)


class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(35, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.ReLU(),
            nn.Linear(4, 1)
        )
        
    def forward(self, x):
        return self.net(x)
    
model = NeuralNetwork()
optimizer = torch.optim.Adam(model.parameters(), lr=8e-4)
criterion = nn.MSELoss()
epochs = 999
best_loss = float('inf')
patience = 20
wait = 0

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    pred = model(X_train_t)
    loss = criterion(pred, y_train_t)
    loss.backward()
    optimizer.step()
    
    model.eval()
    with torch.no_grad():
        val_pred = model(X_val_t)
        val_loss = criterion(val_pred, y_val_t)

    print(f"Epoch {epoch+1}/{epochs} | train_loss={loss:.4f} | val_loss={val_loss:.4f}")

    if val_loss < best_loss:
        best_loss = val_loss
        wait = 0
        # save best model weights
        best_state = model.state_dict().copy()
    else:
        wait += 1
        if wait >= patience:
            print("Early stopping triggered!")
            break

# load best weights
model.load_state_dict(best_state)
# test
model.eval()
with torch.no_grad():
    pred_test = model(X_test_t).numpy()
mse = mean_squared_error(y_test, pred_test)
print("NN MSE:", mse)
#plot
dates = test['PriceUpdatedDate']
print(dates)
plt.figure(figsize=(12,6))
plt.plot(dates, y_test, label='Actual Price', marker='o')
plt.plot(dates, pred_test, label='Predicted Price', marker='x')
plt.xlabel('Date')
plt.ylabel('Price')
plt.xticks(rotation=45)
plt.legend()
plt.show()