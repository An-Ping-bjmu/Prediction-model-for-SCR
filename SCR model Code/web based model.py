import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import shap
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from flask import Flask, request, render_template

def web_model(*args):
    if len(args) != 8:
        raise Exception("Invalid number of arguments")

    # Load training and testing data
    data_train = pd.read_excel("Pmodel_training cohort.xlsx")
    data_test = pd.read_excel("Pmodel_Internal testing set.xlsx")

    X_train = data_train.iloc[:, :-1].values
    y_train = data_train.iloc[:, -1].values
    X_test = data_test.iloc[:, :-1].values
    X_test = np.append(X_test, np.array([list(args)]), axis=0)

    # Scaling data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model
    model = XGBClassifier(n_estimators=300, max_depth=7, learning_rate=0.05, subsample=0.6, gamma=13,
                          reg_alpha=0.05, reg_lambda=0.7, colsample_bytree=1, min_child_weight=3,
                          random_state=1386)
    model.fit(X_train_scaled, y_train)

    # Predict probabilities
    proba = model.predict_proba(X_test_scaled)
    last_proba = proba[-1][-1]  # probability of the last added test example

    # SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test_scaled[-1:])

    # Plot SHAP force plot
    feature_names = ['Age', 'BMI', 'Diabetes', 'FPG', 'VitB12', 'Ca', 'TC', 'GGT']
    shap.force_plot(explainer.expected_value, shap_values[0], X_test[-1], feature_names=feature_names,
                    matplotlib=True)
    plt.savefig('static/img/shap_force_plot.svg')

    plt.close()  # Close the plot to free up memory

    return last_proba


app = Flask(__name__)


@app.route('/')
def index():
    return render_template('weightloss.html')


@app.route('/calculate', methods=['POST'])
def calculate():
    if request.method == 'POST':
        Age = int(request.form['Age'])
        BMI = float(request.form['BMI'])
        Diabetes = int(request.form['Diabetes'])
        FPG = float(request.form['FPG'])
        VitB12 = float(request.form['VitB12'])
        Ca = float(request.form['Ca'])
        TC = float(request.form['TC'])
        GGT = float(request.form['GGT'])
        print(
            f'Received: Age={Age}, BMI={BMI}, Diabetes={Diabetes}, FPG={FPG}, VitB12={VitB12}, Ca={Ca}, TC={TC}, GGT={GGT}')

        r_result = web_model(Age, BMI, Diabetes, FPG, VitB12, Ca, TC, GGT)
        print(f'Probability: {r_result}')
        r_result = r_result * 100
        r_result = round(r_result, 2)

        return render_template('weightloss.html', r_result=r_result)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=80, debug=True)
