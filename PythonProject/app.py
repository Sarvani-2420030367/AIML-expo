# app.py
from flask import Flask, render_template, request
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import os

app = Flask(__name__)

# -------- Utility: convert yes/no/gender to numeric ----------
def to_num(value):
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("yes", "y", "true", "1"):
            return 1.0
        if v in ("no", "n", "false", "0"):
            return 0.0
        if v in ("male", "m"):
            return 1.0
        if v in ("female", "f"):
            return 0.0
    try:
        return float(value)
    except:
        return 0.0

# -------- Train / prepare models (runs at startup) ----------
def train_alzheimer():
    # Use the Alzheimer's CSV you already have
    df = pd.read_csv("alzheimers_disease_data.csv")
    # drop non-numeric identifiers
    df = df.drop(columns=["PatientID", "DoctorInCharge"], errors="ignore")

    # selected friendly features (must exist in your CSV)
    cols = ["Age", "BMI", "FamilyHistoryAlzheimers",
            "MemoryComplaints", "Confusion", "DifficultyCompletingTasks"]
    # keep only columns that exist (safe)
    cols = [c for c in cols if c in df.columns]
    if "Diagnosis" not in df.columns:
        raise ValueError("Alzheimer dataset missing 'Diagnosis' column.")
    X = df[cols]
    y = df["Diagnosis"]

    # If any columns are categorical, convert
    X = pd.get_dummies(X, drop_first=True)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(Xs, y)

    joblib.dump((model, scaler, X.columns.tolist(), False), "model_alzheimer.pkl")

def train_heart():
    df = pd.read_csv("heart.csv")
    # choose friendly fields if they exist
    # common heart dataset columns: age, sex, trestbps, chol, fbs, exang, cp, ca
    # We'll pick age, sex, trestbps, chol, fbs, exang (exercise angina) / smoke if exists
    candidate = []
    # maps of preferred columns to friendly names
    preferred = ["age", "sex", "trestbps", "chol", "fbs", "exang", "smoke"]
    for c in preferred:
        if c in df.columns:
            candidate.append(c)
    if "target" not in df.columns:
        # try other possible names
        if "target" not in df.columns:
            raise ValueError("Heart dataset must have 'target' column.")
    X = df[candidate]
    y = df["target"]

    # Convert any non-numeric columns (like sex='M'/'F' or exang 'Yes'/'No')
    X = X.copy()
    for col in X.columns:
        if X[col].dtype == object:
            # simple mapping: male/female, yes/no
            X[col] = X[col].map(lambda v: to_num(v))

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(Xs, y)

    joblib.dump((model, scaler, X.columns.tolist(), False), "model_heart.pkl")

def train_cancer():
    # Uses your uploaded Cancer_Data (1).csv; we saw its columns include 'diagnosis' and many numeric features
    df = pd.read_csv("Cancer_Data (1).csv")  # filename as you provided when checking
    # drop id and any unnamed trailing column
    df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")

    # target
    if "diagnosis" not in df.columns:
        raise ValueError("Cancer file missing 'diagnosis' column.")
    # map diagnosis letters to numeric: M -> 1 (malignant), B -> 0 (benign)
    df["diagnosis_binary"] = df["diagnosis"].map(lambda v: 1 if str(v).strip().upper().startswith("M") else 0)

    # Choose a short set of features a user can realistically input:
    # We'll ask for: radius_mean, texture_mean, perimeter_mean, area_mean, smoothness_mean, concavity_mean
    chosen = ["radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean", "concavity_mean"]
    chosen = [c for c in chosen if c in df.columns]  # keep only existing ones

    X = df[chosen]
    y = df["diagnosis_binary"]

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(Xs, y)

    joblib.dump((model, scaler, X.columns.tolist(), False), "model_cancer.pkl")

# Train models at startup (if model files already exist, we can skip training to save time)
def ensure_trained():
    # Alzheimer
    if not os.path.exists("model_alzheimer.pkl"):
        train_alzheimer()
    # Heart
    if not os.path.exists("model_heart.pkl"):
        train_heart()
    # Cancer
    if not os.path.exists("model_cancer.pkl"):
        train_cancer()

ensure_trained()


# -------- Routes --------
@app.route('/')
def index():
    return render_template("index.html")


@app.route('/form/<disease>')
def form(disease):
    disease = disease.lower()
    # Provide a small set of user-facing questions (friendly names)
    if disease == "alzheimer":
        # these keys must match the columns used when training saved in model file
        model, scaler, cols, regression = joblib.load("model_alzheimer.pkl")
        # Build a friendly form specification: (field_name, label, type)
        questions = [
            ("Age", "Age (years)", "number"),
            ("BMI", "BMI (body mass index)", "number"),
            ("FamilyHistoryAlzheimers", "Family history of Alzheimer’s?", "select_yesno"),
            ("MemoryComplaints", "Frequent memory complaints?", "select_yesno"),
            ("Confusion", "Experience confusion/disorientation?", "select_yesno"),
            ("DifficultyCompletingTasks", "Have trouble completing daily tasks?", "select_yesno"),
        ]
        return render_template("form.html", disease="alzheimer", questions=questions)

    elif disease == "heart":
        model, scaler, cols, regression = joblib.load("model_heart.pkl")
        # Map the trained columns to friendly questions (handle presence gracefully)
        questions = []
        for c in cols:
            if c == "age":
                questions.append(("age", "Age (years)", "number"))
            elif c == "sex":
                # if dataset used numeric sex, we still present male/female
                questions.append(("sex", "Gender", "select_gender"))
            elif c == "trestbps":
                questions.append(("trestbps", "Resting (systolic) blood pressure (mm Hg)", "number"))
            elif c == "chol":
                questions.append(("chol", "Total cholesterol (mg/dL)", "number"))
            elif c == "fbs":
                questions.append(("fbs", "Fasting blood sugar > 120 mg/dL?", "select_yesno"))
            elif c == "exang":
                questions.append(("exang", "Exercise-induced angina?", "select_yesno"))
            elif c == "smoke":
                questions.append(("smoke", "Do you smoke?", "select_yesno"))
            else:
                # fallback numeric
                questions.append((c, c, "number"))
        return render_template("form.html", disease="heart", questions=questions)


    elif disease == "cancer":

        model, scaler, cols, regression = joblib.load("model_cancer.pkl")

        # questions correspond to chosen features used in training

        # use friendly labels for these feature names

        mapping_labels = {

            "radius_mean": "Radius (mean)",

            "texture_mean": "Texture (mean)",

            "perimeter_mean": "Perimeter (mean)",

            "area_mean": "Area (mean)",

            "smoothness_mean": "Smoothness (mean)",

            "concavity_mean": "Concavity (mean)"

        }

        questions = []
        for c in cols:
            label = mapping_labels.get(c, c)
            questions.append((c, label, "number", {"step":"any"}))
        return render_template("form.html", disease="cancer", questions=questions)

    else:
        return "Unknown disease type.", 404


@app.route('/predict/<disease>', methods=["POST"])
def predict(disease):
    disease = disease.lower()
    model_file = f"model_{disease}.pkl"
    if not os.path.exists(model_file):
        return "Model not found. Please check server logs.", 500

    model, scaler, cols, regression = joblib.load(model_file)

    # Build input vector in same order as cols
    input_vals = []
    for col in cols:
        raw = request.form.get(col)
        if raw is None:
            # maybe user provided friendly name variants for heart/alz where keys differ
            raw = request.form.get(col.lower(), "0")
        num = to_num(raw)
        input_vals.append(num)

    # scale and predict
    X_in = scaler.transform([input_vals])
    pred = model.predict(X_in)

    if disease == "cancer":
        # cancer model trained mapping: 1 malignant, 0 benign
        label = "Malignant (likely cancer)" if int(pred[0]) == 1 else "Benign (unlikely cancer)"
        result = f"Cancer prediction: {label}"
    else:
        # classification 0/1 for disease
        if int(pred[0]) == 1:
            result = f"{disease.title()} Detected 😟"
        else:
            result = f"No {disease.title()} 😊"

    return render_template("result.html", result=result)


if __name__ == "__main__":
    # debug True OK for local development
    app.run(debug=True)
