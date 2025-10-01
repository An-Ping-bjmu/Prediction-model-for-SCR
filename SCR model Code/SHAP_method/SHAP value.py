#%%
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, roc_curve, precision_score, recall_score
from sklearn.preprocessing import StandardScaler


#%%
# 读取数据集
data_train = pd.read_excel(io="training set.xlsx")
data_test = pd.read_excel(io="testing set.xlsx")
X_train = data_train.iloc[:, :-1].values
y_train = data_train.iloc[:, -1].values
X_test = data_test.iloc[:, :-1].values
y_test = data_test.iloc[:, -1].values
print(data_test.info())


#特征缩放
scaler = StandardScaler()
X_train= scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)
print(X_train)
#%%
from xgboost import XGBClassifier
#%%
model = XGBClassifier(n_estimators=300, max_depth=7, learning_rate=0.05,subsample=0.6, gamma=13, reg_alpha=0.05, reg_lambda=0.7, colsample_bytree=1, min_child_weight=3,  random_state=1386)
model.fit(X_train, y_train)

import shap
from matplotlib import pyplot as plt


plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 600  # 分辨率
plt.rcParams['svg.fonttype'] = 'none'
explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(X_train)
# features = data.columns[:5]
shap.summary_plot(shap_values,data_train.iloc[:,:-1], plot_type="violin",show=False)
plt.grid(visible=False)
plt.savefig("model_SHAP value 1.svg")
plt.show()

##
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 600  # 分辨率
plt.rcParams['svg.fonttype'] = 'none'
explainer = shap.TreeExplainer(model)
shap.summary_plot(shap_values,data_train.iloc[:,:-1],plot_type="bar",show=False)
plt.grid(visible=False)
plt.savefig("model_SHAP value feather importance 1.svg")
plt.show()