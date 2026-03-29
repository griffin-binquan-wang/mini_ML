import numpy as np

class LinearRegression:
    """多元线性回归模型
    使用梯度下降法优化参数"""

    def __init__(self, learning_rate=0.01, iterations=300):
        """初始化参数
        Parameters:
        learning_rate:float 默认=0.01 学习率，控制梯度下降的步长
        iterations:int 默认=300 梯度下降的迭代次数
        """
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.w = None
        self.b = None
        self.cost_history = []
    
    def cost_function(self, X, y):
        """计算代价函数
        Parameters:
        X：ndarray,shape=(m,n) 训练数据特征矩阵
        y: ndarray,shape=(m,) 训练数据标签向量
        Returns:
        float 代价函数值
        """
        m = X.shape[0]
        y_wb = self.predict(X)
        cost = (y_wb - y) ** 2
        return cost.mean()
    
    def gradient(self, X, y):
        """计算梯度
        Parameters:
        X: ndarray,shape=(m,n) 训练数据特征矩阵
        y: ndarray,shape=(m,) 训练数据标签向量
        Returns:
        dw: ndarray,shape=(n,) 权重梯度
        db: float 偏置梯度
        """
        m,n = X.shape
        y_wb = self.predict(X)
        error = y_wb - y
        dw = (error * X).mean(axis=0)
        db = error.mean()
        return dw,db
    
    def fit(self, X, y):
        """训练模型
        Parameters:
        X: ndarray,shape=(m,n) 训练数据特征矩阵
        y: ndarray,shape=(m,) 训练数据标签向量
        """
        m,n = X.shape
        self.w = np.zeros(n)
        self.b = 0.0
        self.cost_history = []
        self.w,self.b = self.gradient_descent(X,y)
        return self

        #for _ in range(self.iterations):
        #    dw,db = self.gradient(X,y)
        #    self.w -= self.learning_rate * dw
        #    self.b -= self.learning_rate * db

    def predict(self, X):
        """预测函数
        Parameters:
        X: ndarray,shape=(m,n) 测试数据特征矩阵
        Returns:
        y_pred: ndarray,shape=(m,) 预测结果向量
        """
        y_pred = X @ self.w + self.b
        return y_pred

    def gradient_descent(self, X, y):
        """梯度下降优化参数
        Parameters:
        X: ndarray,shape=(m,n) 训练数据特征矩阵
        y: ndarray,shape=(m,) 训练数据标签向量
        Returns:
        w: ndarray,shape=(n,) 优化后的权重向量
        b: float 优化后的偏置
        """
        for i in range(self.iterations):
            dw,db = self.gradient(X,y)
            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db
            if i %100 == 0:
                cost = self.cost_function(X,y)
                self.cost_history.append(cost)
        return self.w,self.b
    
    def get_cost_history(self):
        """获取训练过程中代价函数的历史记录
        Returns:
        list 代价函数历史记录列表
        """
        return self.cost_history
    
    def score(self, X, y):
        """计算模型的R^2分数
        Parameters:
        X: ndarray,shape=(m,n) 测试数据特征矩阵
        y: ndarray,shape=(m,) 测试数据标签向量
        Returns:
        float R^2分数
        """
        y_wb = self.predict(X)
        ss_res = ((y - y_wb) ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum()
        r2 = 1 - (ss_res / ss_tot)
        return r2