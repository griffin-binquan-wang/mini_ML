import numpy as np

x = np.array([[1,2,3,4,5],[2,3,4,5,6],[3,4,5,6,7],[4,5,6,7,8],[5,6,7,8,9]])
y = np.array([[2],[4],[5],[4],[5]])
m,n = x.shape
w = np.zeros(n)
b = 0
iterations = 100
learning_rate = 0.01

for k in range(iterations):
    y_ = x @ w + b
    error = y_ - y
    cost = (error ** 2).mean()
    for i in range(n):
        w[i] = w[i] - learning_rate * (error * x[:,i]).mean()
    b = b - learning_rate * error.mean()
print(w,b)
print(cost)

def cost_function(X,y,w,b):
    m = X.shape[0]
    y_wb = X @ w + b
    cost = (y_wb - y) ** 2
    return cost.mean()

def gradient(X,y,w,b):
    m,n = X.shape
    y_wb =predict(X,w,b)
    error = y_wb - y
    dw = (error * X).mean(axis=0)
    db = error.mean()
    return dw,db

def gradient_descent(X,y,w,b,learning_rate,iterations):
    for i in range(iterations):
        dw,db = gradient(X,y,w,b)
        w -= learning_rate * dw
        b -= learning_rate * db
    return w,b

def predict(X,w,b):
    y_pred = X @ w + b
    return y_pred
