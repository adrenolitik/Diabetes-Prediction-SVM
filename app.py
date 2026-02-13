import warnings
warnings.simplefilter('ignore')

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from flask import Flask, request, render_template_string

# ── Train Model ──────────────────────────────────────────────
data = pd.read_csv("diabetesdata.csv")
X = data.drop(columns='Outcome')
y = data['Outcome']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=20, stratify=y
)

model = SVC(kernel='linear')
model.fit(X_train, y_train)

train_acc = accuracy_score(model.predict(X_train), y_train)
test_acc = accuracy_score(model.predict(X_test), y_test)
print(f"Model trained — Train acc: {train_acc:.2%}, Test acc: {test_acc:.2%}")

# ── Flask App ────────────────────────────────────────────────
app = Flask(__name__)

FIELDS = [
    {"name": "pregnancies",  "label": "Pregnancies",                "placeholder": "e.g. 6",    "min": 0,  "max": 20,   "step": 1,    "default": ""},
    {"name": "glucose",      "label": "Glucose (mg/dL)",            "placeholder": "e.g. 148",  "min": 0,  "max": 300,  "step": 1,    "default": ""},
    {"name": "bp",           "label": "Blood Pressure (mm Hg)",     "placeholder": "e.g. 72",   "min": 0,  "max": 200,  "step": 1,    "default": ""},
    {"name": "skin",         "label": "Skin Thickness (mm)",        "placeholder": "e.g. 35",   "min": 0,  "max": 100,  "step": 1,    "default": ""},
    {"name": "insulin",      "label": "Insulin (mu U/ml)",          "placeholder": "e.g. 0",    "min": 0,  "max": 900,  "step": 1,    "default": ""},
    {"name": "bmi",          "label": "BMI (kg/m²)",                "placeholder": "e.g. 33.6", "min": 0,  "max": 80,   "step": 0.1,  "default": ""},
    {"name": "dpf",          "label": "Diabetes Pedigree Function", "placeholder": "e.g. 0.627","min": 0,  "max": 3,    "step": 0.001,"default": ""},
    {"name": "age",          "label": "Age (years)",                "placeholder": "e.g. 50",   "min": 1,  "max": 120,  "step": 1,    "default": ""},
]

HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Diabetes Prediction</title>
<style>
  :root {
    --bg: #f0f4f8; --card: #ffffff; --primary: #4f46e5;
    --primary-hover: #4338ca; --text: #1e293b; --muted: #64748b;
    --border: #e2e8f0; --success: #16a34a; --danger: #dc2626;
    --success-bg: #f0fdf4; --danger-bg: #fef2f2;
    --radius: 12px; --shadow: 0 4px 24px rgba(0,0,0,.08);
  }
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text);
    min-height: 100vh; display: flex; align-items: center; justify-content: center;
    padding: 2rem 1rem;
  }
  .container { width: 100%; max-width: 520px; }
  .card {
    background: var(--card); border-radius: var(--radius);
    box-shadow: var(--shadow); padding: 2.5rem 2rem; margin-bottom: 1.5rem;
  }
  h1 {
    font-size: 1.65rem; font-weight: 700; text-align: center;
    margin-bottom: .35rem;
  }
  .subtitle {
    text-align: center; color: var(--muted); font-size: .92rem;
    margin-bottom: 2rem;
  }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
  .field { display: flex; flex-direction: column; }
  .field label {
    font-size: .8rem; font-weight: 600; color: var(--muted);
    margin-bottom: .3rem; letter-spacing: .02em;
  }
  .field input {
    padding: .6rem .75rem; border: 1.5px solid var(--border);
    border-radius: 8px; font-size: .95rem; transition: border .2s;
    outline: none; background: #f8fafc;
  }
  .field input:focus { border-color: var(--primary); background: #fff; }
  .btn {
    width: 100%; padding: .8rem; margin-top: 1.5rem;
    background: var(--primary); color: #fff; border: none;
    border-radius: 8px; font-size: 1rem; font-weight: 600;
    cursor: pointer; transition: background .2s;
  }
  .btn:hover { background: var(--primary-hover); }

  /* Result */
  .result {
    border-radius: var(--radius); padding: 1.5rem 2rem;
    text-align: center; box-shadow: var(--shadow);
  }
  .result.diabetic    { background: var(--danger-bg);  border-left: 5px solid var(--danger);  }
  .result.nondiabetic { background: var(--success-bg); border-left: 5px solid var(--success); }
  .result .icon { font-size: 2.5rem; margin-bottom: .5rem; }
  .result .title { font-size: 1.3rem; font-weight: 700; }
  .result .desc  { color: var(--muted); font-size: .9rem; margin-top: .35rem; }
  .result.diabetic  .title { color: var(--danger);  }
  .result.nondiabetic .title { color: var(--success); }

  .accuracy {
    text-align: center; color: var(--muted); font-size: .82rem;
    margin-top: 1rem;
  }
  a.back {
    display: block; text-align: center; margin-top: 1.25rem;
    color: var(--primary); text-decoration: none; font-weight: 600;
  }
  a.back:hover { text-decoration: underline; }

  @media (max-width: 480px) {
    .grid { grid-template-columns: 1fr; }
    .card { padding: 1.5rem 1.25rem; }
  }
</style>
</head>
<body>
<div class="container">
{% if result is not none %}
  <div class="result {{ 'diabetic' if result == 1 else 'nondiabetic' }}">
    <div class="icon">{{ '⚠️' if result == 1 else '✅' }}</div>
    <div class="title">{{ 'Diabetic' if result == 1 else 'Non-Diabetic' }}</div>
    <div class="desc">
      {{ 'The model predicts a high risk of diabetes. Please consult a doctor.'
          if result == 1
          else 'The model predicts a low risk of diabetes.' }}
    </div>
  </div>
  <div class="accuracy">Model test accuracy: {{ test_acc }}</div>
  <a class="back" href="/">← Make another prediction</a>
{% else %}
  <div class="card">
    <h1>Diabetes Prediction</h1>
    <p class="subtitle">Enter patient data to get an SVM-based prediction</p>
    <form method="post" action="/predict">
      <div class="grid">
      {% for f in fields %}
        <div class="field">
          <label for="{{ f.name }}">{{ f.label }}</label>
          <input id="{{ f.name }}" name="{{ f.name }}" type="number"
                 placeholder="{{ f.placeholder }}"
                 min="{{ f.min }}" max="{{ f.max }}" step="{{ f.step }}"
                 required />
        </div>
      {% endfor %}
      </div>
      <button class="btn" type="submit">Predict</button>
    </form>
  </div>
  <div class="accuracy">SVM (linear) · Train {{ train_acc }} · Test {{ test_acc }}</div>
{% endif %}
</div>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(
        HTML,
        fields=FIELDS,
        result=None,
        train_acc=f"{train_acc:.2%}",
        test_acc=f"{test_acc:.2%}",
    )


@app.route("/predict", methods=["POST"])
def predict():
    values = [
        float(request.form["pregnancies"]),
        float(request.form["glucose"]),
        float(request.form["bp"]),
        float(request.form["skin"]),
        float(request.form["insulin"]),
        float(request.form["bmi"]),
        float(request.form["dpf"]),
        float(request.form["age"]),
    ]
    arr = scaler.transform(np.array(values).reshape(1, -1))
    prediction = int(model.predict(arr)[0])
    return render_template_string(
        HTML,
        fields=FIELDS,
        result=prediction,
        train_acc=f"{train_acc:.2%}",
        test_acc=f"{test_acc:.2%}",
    )


if __name__ == "__main__":
    print("\n  Open http://127.0.0.1:5000 in your browser\n")
    app.run(debug=False, port=5000)
