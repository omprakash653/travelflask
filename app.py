from flask import Flask, render_template, request
import pandas as pd
import joblib
import mysql.connector

app = Flask(__name__)

# ================= DB =================
def get_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="shivam35",
        database="ml_app"
    )

def save_to_db(data, prediction, probability):
    conn = get_connection()
    cursor = conn.cursor()

    query = """
    INSERT INTO predictions (
        Age, TypeofContact, CityTier, DurationOfPitch, Occupation, Gender,
        NumberOfFollowups, ProductPitched, PreferredPropertyStar, MaritalStatus,
        NumberOfTrips, Passport, PitchSatisfactionScore, OwnCar, Designation,
        MonthlyIncome, TotalVisiting, Prediction, Probability
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """

    values = (
    int(data["Age"][0]),
    str(data["TypeofContact"][0]),
    int(data["CityTier"][0]),
    int(data["DurationOfPitch"][0]),
    str(data["Occupation"][0]),
    str(data["Gender"][0]),
    int(data["NumberOfFollowups"][0]),
    str(data["ProductPitched"][0]),
    int(data["PreferredPropertyStar"][0]),
    str(data["MaritalStatus"][0]),
    int(data["NumberOfTrips"][0]),
    int(data["Passport"][0]),
    int(data["PitchSatisfactionScore"][0]),
    int(data["OwnCar"][0]),
    str(data["Designation"][0]),
    int(data["MonthlyIncome"][0]),
    int(data["TotalVisiting"][0]),
    int(prediction),                         # ✅ FIX
    float(probability) if probability else None  # ✅ FIX
)

    cursor.execute(query, values)
    conn.commit()
    conn.close()

 

# ================= Load Model =================
model = joblib.load("model.joblib")
preprocessor = joblib.load("preprocessor.joblib")

# ================= Routes =================
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict-page')
def predict_page():
    return render_template('predict.html')

@app.route('/predict', methods=['POST'])
def predict():
    form_data = request.form.to_dict()
    input_df = pd.DataFrame([form_data])

    numeric_cols = [
        "Age","CityTier","DurationOfPitch","NumberOfFollowups",
        "PreferredPropertyStar","NumberOfTrips","Passport",
        "PitchSatisfactionScore","OwnCar","MonthlyIncome","TotalVisiting"
    ]

    for col in numeric_cols:
        input_df[col] = input_df[col].astype(float)

    X_processed = preprocessor.transform(input_df)
    prediction = model.predict(X_processed)[0]

    prob = None
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X_processed)[0][1]

    # ✅ Save data
    save_to_db(form_data, prediction, prob)

    return render_template("result.html",
                           prediction=prediction,
                           probability=round(prob, 2) if prob else None)

@app.route('/view-data')
def view_data():
    conn = get_connection()
    query = "SELECT * FROM predictions ORDER BY id DESC"
    df = pd.read_sql(query, conn)
    conn.close()

    return render_template("data.html", tables=[df.to_html(classes='table', index=False)])

if __name__ == '__main__':
    app.run(debug=True)