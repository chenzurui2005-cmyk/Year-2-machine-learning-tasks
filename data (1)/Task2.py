# For a linear regression model, we have
# x = a0 + a1*rssi_1 + a2*rssi_2 + ... + an*rssi_n
# y = b0 + b1*rssi_1 + b2*rssi_2 + ... + bn*rssi_n
# Where a0~an and b0~bn are trainable parameters.

import pandas,numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

train_df=pandas.read_csv("Wifi_train_dataset.csv")
# First of all, as there are different numbers of rssi values for each row, we want to make them equal in size, so we fill the empty places with a very low value.
# Uses -100dB here.

unique_set=set()
for lst in train_df['mac_addrs_idx']:
    for item in lst.split(','):
        unique_set.add(int(item))
unique_list=sorted(list(unique_set))
#print("Unique mac_addrs_idx:", unique_list)
# From here we can see the unique mac_addrs_idx are from 1 to 562
# Therefore we can find the missing rssi values

# Full range of mac_addrs_idx
full_range = list(range(1, 563))

# Function to fill missing RSSI values
def fill_missing_rssi(rssi_str, mac_idx_str,missing_number_filling):
    # Convert the strings to lists of integers
    rssi_list = [int(x) for x in rssi_str.split(',')]
    mac_list = [int(x) for x in mac_idx_str.split(',')]
    # Create a dictionary {mac_idx: rssi_value} for this row
    rssi_dict = dict(zip(mac_list, rssi_list))
    # Fill all full_range indices, using -100 if missing
    filled_rssi = [rssi_dict.get(idx, missing_number_filling) for idx in full_range]
    return filled_rssi

# Apply the function to your DataFrame
train_df['rssi_filled'] = train_df.apply(lambda row: fill_missing_rssi(row['rssi'], row['mac_addrs_idx'],-100),axis=1)
# print(train_df)

# Train test split
X = np.array(train_df['rssi_filled'].tolist())
y = train_df[['x','y']].values
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
# print("X_val sample:", X_val[0])
# print("y_val sample:", y_val[0])

model_x = LinearRegression()
model_y = LinearRegression()
model_x.fit(X_train, y_train[:, 0])
model_y.fit(X_train, y_train[:, 1])
# Validation
val_pred_x = model_x.predict(X_val)
val_pred_y = model_y.predict(X_val)
val_pred = np.column_stack((val_pred_x, val_pred_y))
#print("Validation Predictions Sample:", val_pred[0])
# Mean Squared error
mse_x = mean_squared_error(y_val[:, 0], val_pred_x)
mse_y = mean_squared_error(y_val[:, 1], val_pred_y)
print("MSE for x:", mse_x)
print("MSE for y:", mse_y)
# MSE for x: 21.20608696723066
# MSE for y: 26.661891950115812

X_train_t = torch.tensor(X_train, dtype=torch.float32)
X_val_t   = torch.tensor(X_val,   dtype=torch.float32)

y_train_t = torch.tensor(y_train, dtype=torch.float32)
y_val_t   = torch.tensor(y_val,   dtype=torch.float32)

class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(562, 64),
            nn.ReLU(),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, 2)
        )
    def forward(self, x):
        return self.net(x)

model = NeuralNetwork()

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

epochs = 999
patience = 20
wait = 0
best_val = float('inf')
best_state = None

for epoch in range(epochs):
    model.train()
    pred = model(X_train_t)
    loss = criterion(pred, y_train_t)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        val_pred = model(X_val_t)
        val_loss = criterion(val_pred, y_val_t)

    print(f"Epoch {epoch+1}/{epochs} | train_loss={loss:.4f} | val_loss={val_loss:.4f}")

    if val_loss < best_val:
        best_val = val_loss
        best_state = model.state_dict().copy()
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            print("Early stopped")
            break

model.load_state_dict(best_state)

with torch.no_grad():
    pred_val = model(X_val_t).numpy()

pred_x = pred_val[:,0]
pred_y = pred_val[:,1]

mse_x_nn = mean_squared_error(y_val[:,0], pred_x)
mse_y_nn = mean_squared_error(y_val[:,1], pred_y)

print("NN MSE_x:", mse_x_nn)
print("NN MSE_y:", mse_y_nn)
# NN MSE_x: 16.60958948966035
# NN MSE_y: 17.635923243143722
# Smaller than that from linear regression model

# ---- extract features from trained model ----
features = []

def hook_fn(module, input, output):
    features.append(output.detach())

hook = model.net[1].register_forward_hook(hook_fn)

with torch.no_grad():
    pred_val = model(X_val_t).numpy()

hook.remove()

feature_vectors = features[0].cpu().numpy()
print("Feature shape:", feature_vectors.shape)

# Apply DBScan
# 1. Standardize features (very important for DBSCAN in high dimensions)
X_feat = StandardScaler().fit_transform(feature_vectors)

# 2. Run DBSCAN
db = DBSCAN(eps=1.4, min_samples=5)   # You can tune eps later
labels = db.fit_predict(X_feat)

print("Unique clusters:", np.unique(labels))
print("Cluster counts:", {c: sum(labels==c) for c in np.unique(labels)})

# 3. Visualize clusters using PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_feat)

plt.figure(figsize=(7,5))
plt.scatter(X_pca[:,0], X_pca[:,1], c=labels, cmap='viridis', s=20)
plt.title("DBSCAN Clusters on NN Feature Embeddings (PCA 2D)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.colorbar(label="Cluster ID")
plt.show()

# Test

test_df=pandas.read_csv("Wifi_test_dataset.csv")
test_df['rssi_filled']= test_df.apply(lambda row: fill_missing_rssi(row['rssi'], row['mac_addrs_idx'],-100),axis=1)
X_test = np.array(test_df['rssi_filled'].tolist())
X_test_t = torch.tensor(X_test, dtype=torch.float32)

with torch.no_grad():
    test_pred = model(X_test_t).numpy()
test_pred_x = test_pred[:,0]
test_pred_y = test_pred[:,1]
# print("Test Predictions Sample:", test_pred[0])
# Save test predictions to CSV
submission_df = pandas.DataFrame({'x': test_pred_x,'y': test_pred_y})
submission_df.to_csv("submission.csv", index=False)