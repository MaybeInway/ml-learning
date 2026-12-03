# 一元非线性回归
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import PolynomialFeatures


def standarlization(X):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    return (X - mean) / std

def make_nonlinear_reg_data():
    np.random.seed(0)
    num_points = 100
    x = np.linspace(-5, 5, num_points).reshape(-1, 1)
    y = x ** 2 + np.random.randn(num_points).reshape(-1, 1)
    x = standarlization(x)
    return x, y

def MSE(y, y_pre):
    return np.mean((y - y_pre) ** 2)

def prediction(X, w, bias):
    return np.matmul(X, w) + bias   # [m, n] @ [n, 1] = [m, 1]

# 损失函数
def cost_funciton(X, y, w, bias):
    m, n = X.shape
    y_hat = prediction(X, w, bias)
    return 0.5 * (1 / m) * np.sum((y - y_hat) ** 2)

# 梯度下降
def gradient_descent(X, y, w, bias, alpha):
    m, n = X.shape
    y_hat = prediction(X, w, bias)
    grad_w = -(1 / m) * np.matmul(X.T, (y - y_hat))  # [n, m] @ [m, 1] = [n, 1]
    grad_b = -(1 / m) * np.sum(y - y_hat)
    w = w - alpha * grad_w
    bias = bias - alpha * grad_b
    return w, bias

def train(X, y, ite=200):
    m, n = X.shape
    W = np.random.randn(n, 1)
    b = 0.1
    alpha = 0.2
    costs = []
    for i in range(ite):
        J = cost_funciton(X, y, W, b)
        costs.append(J)
        W, b = gradient_descent(X, y, W, b, alpha)
    y_pre = prediction(X, W, b)
    print("MSE: ", MSE(y, y_pre))
    return y_pre

if __name__ == '__main__':
    x, y = make_nonlinear_reg_data()
    poly = PolynomialFeatures(degree=2, include_bias=False)
    x_pol = poly.fit_transform(x)
    y_pre = train(x_pol, y)
    plt.figure(1, figsize=(6, 5))
    plt.rcParams['ytick.direction'] = 'in'  # 刻度向内
    plt.rcParams['xtick.direction'] = 'in'  # 刻度向内
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.scatter(x, y, label='训练数据', c='black')
    plt.plot(x, y_pre, linewidth=2, label='拟合曲线')
    # plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体 # windows
    plt.legend(fontsize=15)
    plt.tight_layout()  # 调整子图间距
    plt.show()