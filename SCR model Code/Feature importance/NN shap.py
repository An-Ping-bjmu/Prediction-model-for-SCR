from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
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
model = MLPClassifier(activation='tanh', alpha=0.0001, hidden_layer_sizes=(50, 50), learning_rate='constant', solver='sgd', random_state=1386)

# 拟合模型
model.fit(X_train_scaled, y_train)

# 创建解释器
background = shap.sample(X_train_scaled, 100)  # 使用shap.sample函数选择400个背景样本
explainer = shap.KernelExplainer(lambda x: model.predict_proba(x), background)

# 计算SHAP值
shap_values = explainer.shap_values(X_train_scaled)

# 重塑 shap_values 数组
shap_values_2d = shap_values[0]  # 选择正类别的 SHAP 值
shap_values_2d = shap_values_2d.reshape(len(shap_values_2d), -1)

# 创建 DataFrame
feature_importance = pd.DataFrame(shap_values_2d, columns=X_train.columns)

# 计算平均绝对 SHAP 值
mean_importance = feature_importance.abs().mean().sort_values(ascending=False)

# 保存到 Excel 文件
mean_importance.to_excel("result/NN_shap_feature_importance.xlsx")
