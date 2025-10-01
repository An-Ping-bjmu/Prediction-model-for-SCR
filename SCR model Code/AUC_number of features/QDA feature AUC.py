import pandas as pd
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


# 读取数据
data = pd.read_excel('data/QDA_feature_AUC.xlsx')
X_train = data.iloc[:, :-1].values
y_train = data.iloc[:, -1].values

# 数据标准化
scaler = StandardScaler()
X_train= scaler.fit_transform(X_train)
# 初始化结果列表
results = []

# 逐个添加特征进行训练
for i in range(1, 42):
    # 训练模型
    model = QuadraticDiscriminantAnalysis(priors=None, reg_param=0.5,tol=0.001)
    model.fit(X_train[:, :i], y_train)

    # 计算测试集AUC
    auc = roc_auc_score(y_train, model.predict_proba(X_train[:, :i])[:, 1])

    # 将结果添加到列表
    results.append((i, auc))

# 将结果写入Excel
df_results = pd.DataFrame(results, columns=['Number of Features', 'AUC'])
df_results.to_excel('result/QDA_AUC_results.xlsx', index=False)