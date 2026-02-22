import numpy as np
import pandas as pd
import pickle
from model import compute_cost, gradient_descent

data = pd.read_csv("housing.csv")

x_raw = data["Avg. Area Income"].values
y_raw = data["Price"].values

x_mean = np.mean(x_raw)
x_std = np.std(x_raw)
y_mean = np.mean(y_raw)
y_std = np.std(y_raw)

x = (x_raw - x_mean) / x_std
y = (y_raw - y_mean) / y_std

w = 5
b = 5

alpha = 0.01
iterations = 10000
w, b = gradient_descent(x, y, w, b, alpha, iterations)

print("Final w:", w)
print("Final b:", b)
print("Final cost:", compute_cost(x, y, w, b))
print("Training complete.")

model_data = {
    "w": w,
    "b": b,
    "x_mean": x_mean,
    "x_std": x_std,
    "y_mean": y_mean,
    "y_std": y_std
}

with open("trained_model.pkl", "wb") as f:
    pickle.dump(model_data, f)
