import pandas as pd
import numpy as np

from catboost import CatBoostRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt



df = pd.read_csv(
    "C:\\Users\\richerd\\Downloads\\archive\\DataCoSupplyChainDataset.csv",
    encoding="latin1"
)


df = df[
    [
        "Order Item Quantity",
        "Sales",
        "Shipping Mode",
        "Days for shipment (scheduled)",
        "Order Region",
        "Order Status",
        "Days for shipping (real)"
    ]
].dropna()


X = df[
    [
        "Order Item Quantity",
        "Sales",
        "Shipping Mode",
        "Days for shipment (scheduled)",
        "Order Region",
        "Order Status"
    ]
]

y = df["Days for shipping (real)"]

cat_features = [
    "Shipping Mode",
    "Order Region",
    "Order Status"
]


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)


delivery_model = CatBoostRegressor(
    iterations=500,
    depth=8,
    learning_rate=0.1,
    loss_function="RMSE",
    eval_metric="R2",
    verbose=False
)

delivery_model.fit(
    X_train,
    y_train,
    cat_features=cat_features
)


y_pred = delivery_model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n--- DELIVERY TIME PREDICTION METRICS ---")
print("RMSE:", round(rmse, 2))
print("MAE :", round(mae, 2))
print("R²  :", round(r2, 3))


plt.figure()
plt.hist(y_test - y_pred, bins=30)
plt.xlabel("Prediction Error (Days)")
plt.ylabel("Frequency")
plt.title("Delivery Time Prediction Error Distribution")
plt.savefig("delivery_time_error_distribution.png", dpi=300)
plt.close()

print("\nGraph saved: delivery_time_error_distribution.png")
