# 手写线性回归 vs sklearn 线性回归
import numpy as np
from matplotlib import pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression


# 标准化函数
def standarlization(X):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    return (X - mean) / std

# 加载数据
def load_data(standarlized=True):
    data = fetch_california_housing()
    X = data.data
    y = data.target.reshape(-1, 1)
    if standarlized:
        X = standarlization(X)
    return X, y

# 均方误差
def MSE(y, y_pre):
    return np.mean((y - y_pre) ** 2)

# 预测函数
def prediction(X, w, bias):
    return np.matmul(X, w) + bias   # [m, n] @ [n, 1] = [m, 1]

# 损失函数
def cost_function(X, y, W, bias):
    m, n = X.shape
    y_hat = prediction(X, W, bias)
    return 0.5 * (1 / m) * np.sum((y - y_hat) ** 2)

# 梯度下降
def gradient_descent(X, y, W, bias, alpha):
    m, n = X.shape
    y_hat = prediction(X, W, bias)
    grad_w = -(1 / m) * np.matmul(X.T, (y - y_hat))     # [n, m] @ [m, 1] = [n, 1]
    grad_b = -(1 / m) * np.sum(y - y_hat)   # 求解梯度
    W = W - alpha * grad_w
    bias = bias - alpha * grad_b
    return W, bias

def train(X, y, ite=200):
    m, n = X.shape
    W = np.random.randn(n, 1)
    b = 0.1
    alpha = 0.2
    costs = []
    for i in range(ite):
        J = cost_function(X, y, W, b)
        costs.append(J)
        W, b = gradient_descent(X, y, W, b, alpha)
    y_pre = prediction(X, W, b)
    print("MSE by implementation: ", MSE(y, y_pre))
    return costs

def train_by_sklearn(x, y):
    model = LinearRegression()
    model.fit(x, y)
    y_pre = model.predict(x)
    print("MSE by sklearn: ", MSE(y, y_pre))

if __name__ == '__main__':
    x, y = load_data(standarlized=True)
    train_by_sklearn(x, y)
    costs = train(x, y)
    plt.plot(range(len(costs)), costs, label='cost')
    plt.legend(fontsize=15)
    plt.tight_layout()  # 调整子图间距
    plt.show()