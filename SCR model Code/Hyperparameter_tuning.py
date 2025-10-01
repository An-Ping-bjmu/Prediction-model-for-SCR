import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# 读取数据集
data = pd.read_excel(io="derivation_cohort.xlsx")

# 分离特征和标签
X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=384)
# 数据标准化
scaler = StandardScaler()
X_train= scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)
print(X_train)

# 定义参数网格_SVM
param_grid = {
    'penalty': ['l1', 'l2'],
    'C': [1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3],
}

# 初始化 LogisticRegression 模型
lr = LogisticRegression(solver='liblinear', random_state=1784)

# 创建 GridSearchCV 对象
grid_search = GridSearchCV(estimator=lr, param_grid=param_grid, cv=5, scoring='roc_auc', n_jobs=-1)

# 在训练数据上执行网格搜索
grid_search.fit(X_train, y_train)

# 输出最佳参数和对应的 AUC 分数
print("hyperparameters_LR:", grid_search.best_params_)
print("AUC_cv_LR:", grid_search.best_score_)

# 定义参数网格_SVM
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': [0.01, 0.1, 1, 'scale', 'auto'],
    'kernel': ['linear']
}

# 初始化 SVM 模型
svm = SVC(probability=True, random_state=1591)

# 创建 GridSearchCV 对象
grid_search = GridSearchCV(estimator=svm, param_grid=param_grid, cv=5, scoring='roc_auc', n_jobs=-1)

# 在训练数据上执行网格搜索
grid_search.fit(X_train, y_train)

# 输出最佳参数和对应的 AUC 分数
print("hyperparameters_SVM:", grid_search.best_params_)
print("AUC_cv_SVM:", grid_search.best_score_)

# 定义参数网格_XGB
param_grid = {
    'n_estimators': [100,200,300,400],
    'max_depth': [2],
    'learning_rate': [0.1],
    'subsample': [0.6, 0.7, 0.8, 0.9],
    'gamma': [0.6],
    'reg_lambda':[0],
    'reg_alpha':[0],
    'min_child_weight':[1,2,3,4,5,6],
    'colsample_bytree':[0.6, 0.7, 0.8, 0.9],
    'scale_pos_weight':[1.2]

}

# 初始化 XGBoost 模型
xgb = XGBClassifier(objective='binary:logistic', random_state=320)

# 创建 GridSearchCV 对象
grid_search = GridSearchCV(estimator=xgb, param_grid=param_grid, cv=5, scoring='roc_auc', n_jobs=-1)

# 在训练数据上执行网格搜索
grid_search.fit(X_train, y_train)

# 输出最佳参数和对应的 AUC 分数
print("hyperparameters_XGB:", grid_search.best_params_)
print("AUC_cv_XGB:", grid_search.best_score_)

# 定义参数网格_QDA
param_grid = {
    'reg_param': [0.0, 0.1, 0.3, 0.5],  # Example of regularization parameter choice
    'tol': [1e-3, 1e-4, 1e-5],           # Tolerance for optimization
    'priors': [None, [0.5, 0.5], [0.7, 0.3]],  # Class priors
    # Add more parameters as needed
}

# 初始化 QuadraticDiscriminantAnalysis 模型并设置参数
qda = QuadraticDiscriminantAnalysis()

# 创建 GridSearchCV 对象，将 estimator 参数更改为 QuadraticDiscriminantAnalysis 对象
grid_search = GridSearchCV(estimator=qda, param_grid=param_grid, cv=5, scoring='roc_auc', n_jobs=-1)

# 在训练数据上执行网格搜索
grid_search.fit(X_train, y_train)

# 输出最佳参数和对应的 AUC 分数
print("hyperparameters_QDA:", grid_search.best_params_)
print("AUC_cv_QDA:", grid_search.best_score_)

# 定义参数网格_NN
param_grid = {
    'hidden_layer_sizes': [(100,), (50,50), (100,50,100)],  # Example of different hidden layer configurations
    'activation': ['relu', 'tanh'],  # Activation functions to try
    'solver': ['adam', 'sgd'],  # Optimizers to try
    'alpha': [0.0001, 0.001],  # L2 penalty (regularization term) parameter
    'learning_rate': ['constant', 'adaptive'],  # Learning rate schedule
}

# 初始化 NN 模型
mlp = MLPClassifier(random_state=1386)

# 创建 GridSearchCV 对象，将 estimator 参数更改为 MLPClassifier 对象
grid_search = GridSearchCV(estimator=mlp, param_grid=param_grid, cv=5, scoring='roc_auc', n_jobs=-1)

# 在训练数据上执行网格搜索
grid_search.fit(X_train, y_train)

# 输出最佳参数和对应的 AUC 分数
print("hyperparameters_NN:", grid_search.best_params_)
print("AUC_cv_NN:", grid_search.best_score_)
