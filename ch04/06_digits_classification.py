# 手写体识别
import numpy as np
from matplotlib import pyplot as plt
from sklearn.datasets import load_digits
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split, KFold
from sklearn.preprocessing import StandardScaler


def load_data():
    data = load_digits()
    x, y = data.data, data.target
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=20)
    ss = StandardScaler()
    x_train = ss.fit_transform(x_train)
    x_test = ss.transform(x_test)
    return x_train, x_test, y_train, y_test

def visualization(x):
    images = x.reshape(-1, 8, 8)  # 将原始输入的形状从[n,64]变形为[n,8,8]
    fig, ax = plt.subplots(3, 5)  # 定义一个包含有3行5列的子图画布
    for i, axi in enumerate(ax.flat):  # 循环展示每一张图片
        image = images[i]
        axi.imshow(image)
        axi.set(xticks=[], yticks=[])   # 去掉每个子图对应的横纵坐标轴
    plt.tight_layout()  # 自适应各子图间的距离
    plt.show() # 结果可视化

def model_selection(X, y, k=5):
    learning_rates = [0.001, 0.03, 0.01, 0.03, 0.1, 0.3, 1, 3]
    penalties = [0, 0.01, 0.03, 0.1, 0.3, 1, 3]
    all_models = []
    for lr in learning_rates:
        for p in penalties:
            print(f"正在训练模型：learning_rate = {lr}, penalty = {p}")
            # 通过loss='log_loss'来指定为逻辑回归，penalty='l2'来指定为l2正则化
            # 通过learning_rate='constant'来指定使用自定义的学习率，即根据eta0=lr来设定
            # 因为默认SGDClassifier中的学习率都是根据训练过程动态适应的，通过alpha=p来指定相应的惩罚系数。
            model = SGDClassifier(loss='log_loss', penalty='l2', learning_rate='constant', eta0=lr, alpha=p)
            kf = KFold(n_splits=k, shuffle=True, random_state=10) # 训练集随机打乱
            model_score = []
            for train_index, dev_index in kf.split(X):
                X_train, X_dev = X[train_index], X[dev_index]
                y_train, y_dev = y[train_index], y[dev_index]
                model.fit(X_train, y_train)
                s = model.score(X_dev, y_dev)
                model_score.append(s)
            all_models.append([np.mean(model_score), lr, p])
    print("最优模型： ", sorted(all_models, reverse=True, key=lambda x: x[0])[0]) # 对所有的模型以二维列表中内层列表的第0个元素为比较对象进行降序排序，并输出平均准确率最大的模型对应的一组超参数。

if __name__ == '__main__':
    x_train, x_test, y_train, y_test = load_data()
    print(x_train.shape)
    print(x_test.shape)

    # visualization(x_train)

    # model_selection(x_train, y_train)

    # 在下面的模型参数填入上面模型选择结束后的最优参数：
    model = SGDClassifier(loss='log_loss', penalty='l2', learning_rate='constant', eta0=0.03, alpha=0.0)
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    print(classification_report(y_test, y_pred))  #