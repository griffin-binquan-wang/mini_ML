import numpy as np

class LogisticRegression:
    """二元逻辑回归模型，使用梯度下降法优化参数"""

    def __init__(self, learning_rate=0.01, iterations=300):
        """
        初始化参数
        Parameters:
        learning_rate:float 默认=0.01 学习率，控制梯度下降的步长
        iterations:int 默认=300 梯度下降的迭代次数
        """
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.w = None
        self.b = None
        self.cost_history = []
    
    def sigmoid(self, z):
        """sigmoid函数
        """
        return 1 / (1 + np.exp(-z))
    
    def cost_function(self, X, y):
        """
        计算代价函数
        J(w,b) = -1/m * Σ [y*log(h) + (1-y)*log(1-h)]
        """
        m,_ = X.shape
        h = self.predict(X)
        # 为了避免log(0)的情况，添加一个小的常数epsilon
        epsilon = 1e-15
        h = np.clip(h, epsilon, 1 - epsilon)
        cost = -1/m * (y * np.log(h) + (1-y) * np.log(1-h)).sum()
        return cost
    
    def gradient(self, X, y):
        error = self.predict(X) - y
        dw = (error * X).mean(axis=0)
        db = error.mean()
        return dw,db 
    
    def predict(self, X):
        z = X @ self.w + self.b
        y_wb = self.sigmoid(z)
        return (y_wb >= 0.5).astype(int)
    
    def fit(self, X, y):
        m,n = X.shape
        self.w = np.zeros(n)
        self.b = 0.0
        self.cost_history = []
        self.w,self.b = self.gradient_descent(X,y)
        return self
    
    def gradient_descent(self, X, y):
        """
        梯度下降优化参数
        """
        for i in range(self.iterations):
            dw,db = self.gradient(X,y)
            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db
            if i %100 == 0:
                cost = self.cost_function(X,y)
                self.cost_history.append(cost)
        return self.w,self.b
    
    def score(self, X, y):
        """
        计算模型在测试集上的准确率
        """
        y_pred = self.predict(X)
        accuracy = (y_pred == y).mean()
        return accuracy
    
    def get_cost_history(self):
        """返回代价函数历史记录"""
        return self.cost_history