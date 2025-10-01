from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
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
model = QuadraticDiscriminantAnalysis(priors=None, reg_param=0.5,tol=0.001)

# 拟合模型
model.fit(X_train_scaled, y_train)

# 创建解释器
background = shap.sample(X_train_scaled, 100)  # 使用 shap.sample 函数选择一些背景样本
explainer = shap.KernelExplainer(model.predict_proba, background)

# 计算SHAP值
shap_values = explainer.shap_values(X_train_scaled)

# 取出第一个类别的SHAP值，或者可以考虑合并两个类别的SHAP值
shap_values_class0 = shap_values[0]

# 将SHAP值转换为DataFrame
feature_importance = pd.DataFrame(shap_values_class0, columns=X_train.columns)

# 计算每个特征的平均绝对SHAP值
mean_importance = feature_importance.abs().mean().sort_values(ascending=False)

# 保存到Excel文件
mean_importance.to_excel("result/QDA Bayes_shap_feature_importance.xlsx")