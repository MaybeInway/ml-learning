# 逻辑回归：多分类任务
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

def load_data():
    data = load_iris()
    x, y = data.data, data.target
    return x, y

# 训练模型
def train(x, y):
    model = LogisticRegression(multi_class='ovr')
    model.fit(x, y)
    print("得分： ", model.score(x, y)) # 指的模型分类的准确率，意思是有95%的样本被模型正确分类

if __name__ == '__main__':
    x, y = load_data()
    train(x, y)
