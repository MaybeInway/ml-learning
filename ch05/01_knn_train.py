from sklearn.datasets import load_digits
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def load_data():
    data = load_digits()
    x, y= data.data, data.target
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=10)
    ss = StandardScaler()
    x_train = ss.fit_transform(x_train)
    x_test = ss.transform(x_test)
    return x_train, x_test, y_train, y_test

# 网格搜索调参，找最优参数
def model_selection(x_train, y_train):
    paras = {'n_neighbors': [5, 6, 7, 8, 9, 10], 'p': [1, 2]}
    model = KNeighborsClassifier()
    gs = GridSearchCV(model, paras, verbose=2, cv=5)  # verbose用来控制训练过程中输出提示信息的详细程度，cv=5表示在训练过程中使用5折交叉验证
    gs.fit(x_train, y_train)
    print('最佳模型:', gs.best_params_, '准确率:', gs.best_score_)


def train(x_train, x_test, y_train, y_test):
    model = KNeighborsClassifier(5, p=1) # p=1 为曼哈顿距离, p=2 为欧氏距离
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    print(classification_report(y_test, y_pred))
    print("Accuracy: ", model.score(x_test, y_test))  # 0.963

if __name__ == '__main__':
    x_train, x_test, y_train, y_test = load_data()
    # model_selection(x_train, y_train)
    train(x_train, x_test, y_train, y_test)