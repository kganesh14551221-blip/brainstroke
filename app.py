from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=['GET'])
def predict():
    gender = int(request.args["gender"]); age = int(request.args["age"])
    hypertension = int(request.args["hypertension"]); heart_disease = int(request.args["heart_disease"])
    ever_married = int(request.args["ever_married"]); work_type = int(request.args["work_type"])
    residence_type = int(request.args["residence_type"])
    avg_glucose_level = float(request.args["avg_glucose_level"]); bmi = float(request.args["bmi"])
    smoking_status = int(request.args["smoking_status"])
    newdata = [[gender, age, hypertension, heart_disease, ever_married, work_type,
                residence_type, avg_glucose_level, bmi, smoking_status]]
    with open('model.pkl', 'rb') as fp:
        nb = pickle.load(fp)
    y_pred = nb.predict(newdata)
    res = "Stroke" if y_pred[0] == 1 else "No Stroke"
    return render_template("index.html", r=res)

if __name__ == "__main__":
    app.run(debug=True)
