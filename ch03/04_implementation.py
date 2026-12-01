# 从零实现逻辑回归  二分类
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import classification_report
import numpy as np
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

# Z-score标准化（减均值、除标准差）
def feature_scalling(X):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    return (X - mean) / std

# 加载并处理数据
def load_data():
    data = load_breast_cancer()
    x, y = data.data, data.target.reshape(-1, 1)
    x = feature_scalling(x)
    return x, y

# 计算准确率
def accuracy(y, y_pre):
    return np.mean((y.flatten() == y_pre.flatten()) * 1)

# sigmoid 激活函数
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# sigmoid 的导数
def sigmoid_prime(z):
    return sigmoid(z) * (1 - sigmoid(z))

# 假设函数
def hypothesis(X, W, bias):
    z = np.matmul(X, W) + bias
    h_x = sigmoid(z)
    return h_x

# 预测类别
def prediction(X, W, bias, thre=0.5):
    h_x = hypothesis(X, W, bias)
    y_pre = (h_x > thre) * 1
    return y_pre

# 交叉熵损失函数
def cost_function(X, y, W, bias):
    m, n = X.shape
    h_x = hypothesis(X, W, bias)
    cost = np.sum(y * np.log(h_x) + (1 - y) * np.log(1 - h_x))
    return -cost / m

# 梯度下降更新
def gradient_descent(X, y, W, bias, alpha):
    m, n = X.shape
    h_x = hypothesis(X, W, bias)
    grad_w = (1 / m) * np.matmul(X.T, (h_x - y))  # [n,m] @ [m,1]
    grad_b = (1 / m) * np.sum(h_x - y)
    W = W - alpha * grad_w  # 梯度下降
    bias = bias - alpha * grad_b
    return W, bias

# 训练主循环
def train(X, y, ite=200):
    m, n = X.shape  # 506,13
    # W = np.random.randn(n, 1)
    W = np.random.uniform(-0.1, 0.1, n).reshape(n, 1)
    b = 0.1
    alpha = 0.08
    costs = []
    for i in range(ite):
        J = cost_function(X, y, W, b)
        costs.append(J)
        W, b = gradient_descent(X, y, W, b, alpha)
    y_pre = prediction(X, W, b)
    print("Results by implementation:")
    print(classification_report(y, y_pre))
    return costs


def train_by_sklearn(x, y):
    model = LogisticRegression(multi_class='ovr')
    model.fit(x, y.ravel())
    print("Accuracy by sklearn: ", model.score(x, y))


if __name__ == '__main__':
    x, y = load_data()
    costs = train(x, y)
    train_by_sklearn(x, y)
    plt.rcParams['ytick.direction'] = 'in'  # 刻度向内
    plt.rcParams['xtick.direction'] = 'in'  # 刻度向内
    plt.rcParams['font.sans-serif'] = ['MicroSoft YaHei']
    plt.plot(range(len(costs)), costs, label='损失值', c='black')
    plt.legend(fontsize=15)
    # plt.rcParams['font.sans-serif'] = ['SimHei']  # 指定默认字体
    plt.tight_layout()  # 调整子图间距
    plt.show()