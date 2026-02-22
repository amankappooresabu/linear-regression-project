import pickle

with open("trained_model.pkl", "rb") as f:
    model = pickle.load(f)

w = model["w"]
b = model["b"]
x_mean = model["x_mean"]
x_std = model["x_std"]
y_mean = model["y_mean"]
y_std = model["y_std"]

def predict(x_value):
    x_scaled = (x_value - x_mean) / x_std
    y_scaled = w * x_scaled + b
    return y_scaled * y_std + y_mean

income = 75000
price = predict(income)

print(f"Predicted price for income {income}: {price}")