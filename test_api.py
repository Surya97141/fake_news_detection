"""Smoke test for the Flask app. Start it with `python app.py`, then run this file."""

import requests

response = requests.post(
    "http://127.0.0.1:5000/predict",
    json={"text": "The Senate passed the spending bill on Tuesday, officials said."},
    timeout=10,
)
print(response.status_code, response.json())
