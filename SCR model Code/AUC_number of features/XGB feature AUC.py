import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import openpyxl
from sklearn.svm import SVC
from xgboost import XGBClassifier

# 读取数据
data = pd.read_excel('data/Xgboost_feature_AUC.xlsx')
X_train = data.iloc[:, :-1].values
y_train = data.iloc[:, -1].values

# 数据标准化
scaler = StandardScaler()
X_train= scaler.fit_transform(X_train)
# 初始化结果列表
results = []
# 初始化结果列表
results = []

# 逐个添加特征进行训练
for i in range(1, 42):
    # 训练模型
    model = XGBClassifier(n_estimators=300, max_depth=7, learning_rate=0.05,subsample=0.6, gamma=13, reg_alpha=0.05, reg_lambda=0.7, colsample_bytree=1, min_child_weight=3,  random_state=1386)
    model.fit(X_train[:, :i], y_train)

    # 计算测试集AUC
    auc = roc_auc_score(y_train, model.predict_proba(X_train[:, :i])[:, 1])

    # 将结果添加到列表
    results.append((i, auc))

# 将结果写入Excel
df_results = pd.DataFrame(results, columns=['Number of Features', 'AUC'])
df_results.to_excel('result/XGBoost_AUC_results.xlsx', index=False)