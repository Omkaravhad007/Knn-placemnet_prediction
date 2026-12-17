import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).with_name("knn.pkl"), "rb") as f:
    model = pickle.load(f)

# Training points, used to draw the chart
X = model._fit_X
y = model.classes_[model._y]
LIMITS = {"cgpa": (0, 10), "iq": (40, 250)}


def to_xy(cgpa, iq):
    """Convert a (cgpa, iq) pair to chart coordinates."""
    return round(40 + cgpa / 10 * 440, 1), round(300 - (iq - 30) / 220 * 280, 1)


PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Placement Predictor</title>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,800&display=swap" rel="stylesheet">
<style>
  :root{--ink:#14213d;--paper:#eef2f7;--card:#fff;--yes:#0f8a6a;--no:#d1495b;--accent:#3a56d4}
  *{box-sizing:border-box}
  body{margin:0;background:var(--paper);color:var(--ink);font-family:'Bricolage Grotesque',system-ui,sans-serif;line-height:1.5}
  main{max-width:1000px;margin:auto;padding:48px 20px}
  h1{font-size:clamp(2rem,6vw,3.4rem);font-weight:800;line-height:1.05;margin:0 0 8px}
  .intro{margin:0 0 32px;max-width:56ch}
  .grid{display:grid;grid-template-columns:320px 1fr;gap:24px;align-items:start}
  .panel{background:var(--card);border-radius:18px;padding:24px;min-width:0}
  label{display:block;margin-bottom:18px;font-weight:500}
  input{width:100%;margin-top:6px;padding:12px;font:inherit;font-size:1.2rem;border:2px solid #cbd3e1;border-radius:10px}
  input:focus,button:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
  button{width:100%;padding:14px;border:0;border-radius:10px;background:var(--accent);color:#fff;font:inherit;font-weight:800;cursor:pointer}
  .result{margin-top:20px;padding:16px;border-radius:12px;color:#fff}
  .result strong{display:block;font-size:1.7rem}
  .yes{background:var(--yes)} .no{background:var(--no)}
  .error{color:#a3243b;font-weight:500}
  svg{width:100%;height:auto;font-size:12px;fill:var(--ink)}
  .legend{display:flex;flex-wrap:wrap;gap:16px;font-size:.9rem}
  .legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
  @media(max-width:760px){.grid{grid-template-columns:1fr}main{padding:28px 14px}}
</style>
</head>
<body>
<main>
  <h1>Will this student get placed?</h1>
  <p class="intro">Enter a CGPA and IQ score. The model finds the {{ k }} most similar past students and takes a vote.</p>
  <div class="grid">
    <section class="panel">
      <form method="post">
        <label>CGPA (0 to 10)
          <input type="number" name="cgpa" min="0" max="10" step="0.01" value="{{ cgpa }}" required>
        </label>
        <label>IQ (40 to 250)
          <input type="number" name="iq" min="40" max="250" step="1" value="{{ iq }}" required>
        </label>
        <button type="submit">Predict placement</button>
      </form>
      {% if error %}<p class="error" role="alert">{{ error }}</p>{% endif %}
      {% if result %}
      <div class="result {{ 'yes' if result.placed else 'no' }}" role="status">
        <strong>{{ 'Likely placed' if result.placed else 'Likely not placed' }}</strong>
        {{ result.votes }} of {{ k }} similar students were placed.
      </div>
      {% endif %}
    </section>
    <section class="panel">
      <svg viewBox="0 0 500 340" role="img" aria-label="Past students plotted by CGPA and IQ">
        {% for v in [50,100,150,200,250] %}
        <line x1="40" x2="480" y1="{{ 300-(v-30)/220*280 }}" y2="{{ 300-(v-30)/220*280 }}" stroke="#e3e8f0"/>
        <text x="8" y="{{ 304-(v-30)/220*280 }}">{{ v }}</text>
        {% endfor %}
        {% for v in [0,2,4,6,8,10] %}<text x="{{ 36+v*44 }}" y="318">{{ v }}</text>{% endfor %}
        <text x="245" y="336">CGPA</text><text x="8" y="12">IQ</text>
        {% if result %}{% for n in result.neighbours %}
        <line x1="{{ result.me[0] }}" y1="{{ result.me[1] }}" x2="{{ n[0] }}" y2="{{ n[1] }}" stroke="#14213d" stroke-opacity=".35"/>
        {% endfor %}{% endif %}
        {% for p in points %}
        <circle cx="{{ p[0] }}" cy="{{ p[1] }}" r="5" fill="{{ '#0f8a6a' if p[2] else '#d1495b' }}"/>
        {% endfor %}
        {% if result %}<circle cx="{{ result.me[0] }}" cy="{{ result.me[1] }}" r="9" fill="#3a56d4" stroke="#14213d" stroke-width="2"/>{% endif %}
      </svg>
      <div class="legend">
        <span><i style="background:var(--yes)"></i>Placed</span>
        <span><i style="background:var(--no)"></i>Not placed</span>
        <span><i style="background:var(--accent)"></i>Your student</span>
      </div>
    </section>
  </div>
</main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    result, error = None, None
    values = {name: request.form.get(name, "") for name in LIMITS}

    if request.method == "POST":
        try:
            nums = {name: float(values[name]) for name in LIMITS}
            if not all(lo <= nums[n] <= hi for n, (lo, hi) in LIMITS.items()):
                raise ValueError
        except ValueError:
            error = "Enter a CGPA from 0 to 10 and an IQ from 40 to 250."
        else:
            row = pd.DataFrame([nums])[list(model.feature_names_in_)]
            idx = model.kneighbors(row, return_distance=False)[0]
            result = {
                "placed": int(model.predict(row)[0]) == 1,
                "votes": int((y[idx] == 1).sum()),
                "me": to_xy(nums["cgpa"], nums["iq"]),
                "neighbours": [to_xy(*X[i]) for i in idx],
            }

    points = [(*to_xy(*p), int(label)) for p, label in zip(X, y)]
    return render_template_string(
        PAGE, result=result, error=error, points=points,
        k=model.n_neighbors, **values,
    )


if __name__ == "__main__":
    app.run(debug=False)
