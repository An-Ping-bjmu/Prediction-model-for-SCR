import pandas as pd
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import shap
import matplotlib.pyplot as plt

# 读取数据集
data_train = pd.read_excel(io="training set.xlsx")
data_test = pd.read_excel(io="testing set.xlsx")
X_train = data_train.iloc[:, :-1].values
y_train = data_train.iloc[:, -1].values
X_test = data_test.iloc[:, :-1].values
y_test = data_test.iloc[:, -1].values

# 特征缩放
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 训练模型
model = XGBClassifier(n_estimators=300, max_depth=7, learning_rate=0.05, subsample=0.6,
                      gamma=13, reg_alpha=0.05, reg_lambda=0.7, colsample_bytree=1,
                      min_child_weight=3,  random_state=1386)
model.fit(X_train_scaled, y_train)

# 创建SHAP解释器
explainer = shap.TreeExplainer(model)

# 获取第97个样本的SHAP值
shap_values = explainer.shap_values(X_test_scaled[25:26])

# 定义特征名称
feature_names = ['Age', 'FPG', 'BMI', 'T2DM', 'VitB12', 'Ca', 'TC', 'GGT']

# 绘制SHAP force plot并指定特征名称
shap.force_plot(explainer.expected_value, shap_values, X_test[25:26], feature_names=feature_names, matplotlib=True, show=False)

# 保存图形为SVG格式文件
# 设置图的属性
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 600  # 分辨率
plt.rcParams['svg.fonttype'] = 'none'

plt.savefig('shap_force_plot_sample_Low risk.svg')
