import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def predict(X,w,b):
    z = X @ w + b
    y_wb = sigmoid(z)
    return (y_wb >= 0.5).astype(int)

def cost_function(X,y,w,b):
    m,n = X.shape
    cost = -1/m * (y * np.log(predict(X,w,b)) + (1-y) * np.log(1-predict(X,w,b))).sum()
    return cost

def gradient(X,y,w,b):
    error = predict(X,w,b) - y
    dw = (error * X).mean(axis=0)
    db = error.mean()
    return dw,db 

def gradient_descent(X,y,w,b,learning_rate,iterations):
    for i in range(iterations):
        dw,db = gradient(X,y,w,b)
        w -= learning_rate * dw
        b -= learning_rate * db
    return w,b

