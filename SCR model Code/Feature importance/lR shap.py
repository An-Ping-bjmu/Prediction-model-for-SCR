from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import shap
import pandas as pd

# 读取训练集和测试集数据
data_train = pd.read_excel(io="Training set.xlsx")


# 提取特征和标签
X_train = data_train.iloc[:, :-1]
y_train = data_train.iloc[:, -1]


# 特征缩放
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)


# 创建逻辑回归模型
model = LogisticRegression(penalty='l1', C=0.3, solver='liblinear', random_state=1386)

# 拟合模型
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
mean_importance.to_excel("result/Lr_shap_feature_importance.xlsx")