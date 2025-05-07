import requests

data = {"text": "Elon Musk Owns Tesla"}
headers = {
    "Accept": "application/json",
    "Content-Type": "application/json"
}

response = requests.post("http://127.0.0.1:5000/predict", json=data, headers=headers)
print(response.json())