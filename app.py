from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        gender = float(request.form["gender"])
        married = float(request.form["married"])
        dependents = float(request.form["dependents"])
        education = float(request.form["education"])
        self_employed = float(request.form["self_employed"])
        income = float(request.form["income"])
        co_income = float(request.form["co_income"])
        loan = float(request.form["loan"])
        term = float(request.form["term"])
        credit = float(request.form["credit"])

        data = np.array([[gender, married, dependents, education,
                          self_employed, income, co_income,
                          loan, term, credit]])

        prediction = model.predict(data)[0]
        probability = model.predict_proba(data)[0][1]

        if prediction == 1:
            result = "Loan Approved ✅"
        else:
            result = "Loan Rejected ❌"

        graph = [float(1-probability), float(probability)]

        return render_template(
            "index.html",
            prediction=result,
            prob=round(probability*100,2),
            graph=graph
        )

    except Exception as e:
        return render_template("index.html", prediction=str(e))


if __name__ == "__main__":
    app.run(debug=True)