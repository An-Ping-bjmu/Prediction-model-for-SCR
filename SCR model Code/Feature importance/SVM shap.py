

import pandas as pd
import shap
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 读取训练集和测试集数据
data_train = pd.read_excel(io="Training set.xlsx")

# 提取特征和标签
X_train = data_train.iloc[:, :-1]
y_train = data_train.iloc[:, -1]


# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)


# Train SVM model
model = SVC(C=1, gamma=0.01, kernel='linear', probability=True, random_state=1386)
model.fit(X_train_scaled, y_train)

# 创建解释器
explainer = shap.LinearExplainer(model, X_train_scaled, feature_perturbation="interventional")

# 计算SHAP值
shap_values = explainer.shap_values(X_train_scaled)

# 将SHAP值转换为DataFrame
feature_importance = pd.DataFrame(shap_values, columns=X_train.columns)

# 计算每个特征的平均绝对SHAP值
mean_importance = feature_importance.abs().mean().sort_values(ascending=False)

# 保存到Excel文件
mean_importance.to_excel("result/SVM_shap_feature_importance.xlsx")