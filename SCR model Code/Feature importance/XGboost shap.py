import pandas as pd
import xgboost
import shap
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, roc_curve, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, plot_importance
from sklearn.ensemble import GradientBoostingClassifier

# Load data
data_train = pd.read_excel(io="Training set.xlsx")

X_train = data_train.iloc[:, :-1].values
y_train = data_train.iloc[:, -1].values

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)


# Train XGBoost model
model = XGBClassifier(n_estimators=300, max_depth=7, learning_rate=0.05,subsample=0.6, gamma=13, reg_alpha=0.05, reg_lambda=0.7, colsample_bytree=1, min_child_weight=3,  random_state=1386)
model.fit(X_train_scaled, y_train)

# Compute SHAP values
explainer = shap.Explainer(model)
shap_values = explainer.shap_values(X_train_scaled)

# Summarize the importance of each feature across all the samples
feature_importance = pd.DataFrame(shap_values, columns=data_train.columns[:-1]).abs().mean(axis=0).sort_values(ascending=False)

# Save feature importance to Excel
feature_importance.to_excel("result/Xgboost_shap_feature_importance.xlsx")




