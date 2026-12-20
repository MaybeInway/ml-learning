import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


# 1. 加载数据
def load_data():
    x, y = load_iris(return_X_y=True)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y,
        test_size=0.3,  # 7:3 划分训练集和测试集
        random_state=42,
        stratify=y  # 分层抽样，使训练集和测试集中各类别的比例与原始数据一致
    )

    return x_train, x_test, y_train, y_test

# 2. 数据标准化：标准化对 KNN 很重要，因为 KNN 基于距离，量纲大的特征会主导距离计算。
def standardize(x_train, x_test):
    mean = np.mean(x_train, axis=0)
    std = np.std(x_train, axis=0)

    std[std == 0] = 1 # 防止某个特征标准差为 0 导致除以零

    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    return x_train, x_test

# 3. 计算欧氏距离
def compute_distances(x_test, x_train):
    distances = np.sqrt(
        np.sum(
            (x_test[:, np.newaxis, :] -
             x_train[np.newaxis, :, :]) ** 2,
            axis=2
        )
    )
    return distances

# 4. 寻找k个最近邻
def find_neighbors(distances, k):
    neighbors_indices = np.argsort(
        distances, axis=1  # 对每一行（每个测试样本到所有训练样本的距离）按升序排序，返回的是索引
    )[:, :k]

    return neighbors_indices

# 5. 多数投票
def majority_vote(neighbors_labels):
    predictions = []

    for labels in neighbors_labels:
        classes, counts = np.unique(
            labels, return_counts=True
        )

        pred = classes[np.argmax(counts)]
        predictions.append(pred)

    return np.array(predictions)

# 6. KNN类
class KNN:
    def __init__(self, k=5):
        self.k = k
    # KNN 并没有进行传统意义上的模型参数训练，而是将训练数据保存到模型中
    # KNN 属于惰性学习算法（Lazy Learning），它通常不需要像神经网络那样通过反向传播更新参数，而是在预测时才计算距离、寻找近邻。
    def fit(self, x_train, y_train):
        if not 1 <= self.k <= len(x_train):
            raise ValueError("k must be between 1 and len(x_train)")

        self.x_train = x_train
        self.y_train = y_train

    def predict(self, x_test):
        distances = compute_distances(
            x_test, self.x_train
        )

        neighbors_indices = find_neighbors(
            distances, self.k
        )

        neighbors_labels = self.y_train[neighbors_indices]

        return majority_vote(neighbors_labels)

def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)

if __name__ == '__main__':
    x_train, x_test, y_train, y_test = load_data()
    x_train, x_test = standardize(x_train, x_test)
    model = KNN(k=5)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    acc = accuracy(y_test, y_pred)

    print("真实标签：", y_test)
    print("预测标签：", y_pred)
    print("KNN 准确率：", acc)
