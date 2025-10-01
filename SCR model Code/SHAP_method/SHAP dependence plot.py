import pandas as pd
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import shap
import matplotlib.pyplot as plt

# Load the training and testing datasets
data_train = pd.read_excel("training set.xlsx")
data_test = pd.read_excel("testing set.xlsx")

# Separate features and target variable
X_train = data_train.iloc[:, :-1].values
y_train = data_train.iloc[:, -1].values
X_test = data_test.iloc[:, :-1].values
y_test = data_test.iloc[:, -1].values

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train the XGBoost classifier
model = XGBClassifier(n_estimators=300, max_depth=7, learning_rate=0.05, subsample=0.6,
                      gamma=13, reg_alpha=0.05, reg_lambda=0.7, colsample_bytree=1,
                      min_child_weight=3, random_state=1386)
model.fit(X_train, y_train)

# Initialize the SHAP TreeExplainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values for all features
shap_values = explainer.shap_values(X_train)

# Specify the feature name for SHAP dependence plot
feature_name = "Age"

# Find the index of the feature with name "Age"
feature_index = data_train.columns.get_loc(feature_name)

# Plot SHAP dependence plot
shap.dependence_plot(feature_index, shap_values, data_train.iloc[:, :-1],
                     feature_names=data_train.columns[:-1], interaction_index=None, show=False)

# Customize plot properties
plt.grid(visible=True, linestyle='--')  # Add dashed gridlines

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 600  # 分辨率
plt.rcParams['svg.fonttype'] = 'none'

# Save the plot as SVG file
plt.savefig(f"SHAP_dependence_plot_{feature_name}.svg")

# Display the plot
plt.show()


