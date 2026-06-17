"""
API web con Flask que sirve el modelo de predicción de precio de autos.
Tiene una página HTML simple (/) y un endpoint JSON (/predict).
"""
import os
import joblib
import pandas as pd
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# Cargar artefactos del modelo al iniciar
modelo = joblib.load('modelo.pkl')
encoder = joblib.load('encoder.pkl')
columnas = joblib.load('columnas.pkl')
cat_columns = ['name', 'color', 'condition']

# --- Página HTML simple ---
HTML = """
<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Predicción de Precio de Autos</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 540px; margin: 40px auto; padding: 0 16px; }
    h1 { font-size: 1.4rem; }
    label { display:block; margin-top: 12px; font-weight: 600; font-size: .9rem; }
    input { width: 100%; padding: 8px; margin-top: 4px; box-sizing: border-box; }
    button { margin-top: 18px; padding: 10px 18px; font-size: 1rem; cursor: pointer; }
    .resultado { margin-top: 20px; padding: 16px; background: #f0f4f8; border-radius: 8px; font-size: 1.2rem; }
  </style>
</head>
<body>
  <h1>Predicción de Precio de Autos</h1>
  <form method="post" action="/">
    <label>Marca y modelo (name)</label>
    <input name="name" value="{{ form.name or '' }}" required>
    <label>Año (year)</label>
    <input name="year" type="number" value="{{ form.year or '' }}" required>
    <label>Millas (miles)</label>
    <input name="miles" type="number" value="{{ form.miles or '' }}" required>
    <label>Color</label>
    <input name="color" value="{{ form.color or '' }}" required>
    <label>Condición (condition)</label>
    <input name="condition" value="{{ form.condition or '' }}" required>
    <button type="submit">Predecir precio</button>
  </form>
  {% if precio is not none %}
    <div class="resultado">Precio estimado: <strong>${{ precio }}</strong></div>
  {% endif %}
</body>
</html>
"""


def predecir(payload):
    """Recibe un dict con las 5 features y devuelve el precio predicho."""
    df = pd.DataFrame([{
        'name': payload['name'],
        'year': float(payload['year']),
        'miles': float(payload['miles']),
        'color': payload['color'],
        'condition': payload['condition'],
    }])
    df[cat_columns] = encoder.transform(df[cat_columns])
    df = df[columnas]  # asegurar el orden correcto de columnas
    pred = modelo.predict(df)[0]
    return round(float(pred), 2)


@app.route('/', methods=['GET', 'POST'])
def index():
    precio = None
    form = {}
    if request.method == 'POST':
        form = request.form
        precio = predecir(request.form)
    return render_template_string(HTML, precio=precio, form=form)


@app.route('/predict', methods=['POST'])
def predict_api():
    """Endpoint JSON. Body esperado:
    {"name": "...", "year": 2018, "miles": 40000, "color": "...", "condition": "..."}
    """
    datos = request.get_json(force=True)
    try:
        precio = predecir(datos)
        return jsonify({'precio_estimado': precio})
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/health')
def health():
    return jsonify({'status': 'ok'})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)