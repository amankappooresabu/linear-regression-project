import numpy as np

def compute_cost(x, y, w, b):
    m = len(x)
    f_wb = w*x + b
    cost = np.sum((f_wb - y)**2) / (2*m)
    return cost

def compute_gradient(x, y, w, b):
    m = len(x)
    error = (w*x + b) - y
    dj_dw = np.sum(error * x) / m
    dj_db = np.sum(error) / m
    return dj_dw, dj_db 

def gradient_descent(x, y, w, b, alpha, num_iters):
    for i in range(num_iters):
        dj_dw, dj_db = compute_gradient(x, y, w, b)
        w = w-(alpha * dj_dw)
        b = b-(alpha * dj_db)
    return w, b
