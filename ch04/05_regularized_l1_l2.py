from sklearn.datasets import fetch_california_housing, load_breast_cancer
from sklearn.linear_model import SGDRegressor, SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def regression_penalty():
    x, y = fetch_california_housing(return_X_y=True)  # 回归任务，预测房价中位数
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=2020)
    ss = StandardScaler()  # 标准化
    x_train = ss.fit_transform(x_train) # 先学习参数（fit）+ 再应用参数转换（transform）
    x_test = ss.transform(x_test) # 只用已经学到的参数去转换数据，不学习任何东西
    # 正则化类型为 ElasticNet（L1 + L2 混合）
    model = SGDRegressor(loss='squared_error', l1_ratio=0.4, penalty='elasticnet', alpha=0.001) # 用随机梯度下降训练的线性回归器
    model.fit(x_train, y_train)
    print(model.predict(x_test)[:5])
    print(y_test[:5])


def classification_penalty():
    x, y= load_breast_cancer(return_X_y=True) # 分类任务，良性/恶性 二分类
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=2020)
    ss = StandardScaler() # 标准化
    x_train = ss.fit_transform(x_train) # 训练集：学习参数 + 转换
    x_test = ss.transform(x_test) # 测试集：只用训练集的参数转换
    # 正则化类型为 ElasticNet（L1 + L2 混合）， L1占40%
    model = SGDClassifier(loss='log_loss', l1_ratio=0.4, penalty='elasticnet', alpha=0.001) # 用随机梯度下降训练的线性分类器
    model.fit(x_train, y_train)
    print(model.score(x_test, y_test))
    print(model.predict(x_test)[:5])
    print(y_test[:5])

if __name__ == '__main__':
    # regression_penalty()
    classification_penalty()