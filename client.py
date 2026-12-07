import json
import requests
from config.cfg import MODEL_NAMES

URL_BASE = 'http://127.0.0.1:8000/predict'

penguins = [
    {
        'island':               'Torgersen',
        'bill_length_mm':       39.1,
        'bill_depth_mm':        18.7,
        'flipper_length_mm':    181.0,
        'body_mass_g':          3750.0,
        'sex':                  'Male'
    },
    {
        'island':               'Biscoe',
        'bill_length_mm':       46.1,
        'bill_depth_mm':        13.2,
        'flipper_length_mm':    211.0,
        'body_mass_g':          4500.0,
        'sex':                  'Female'
    }
]

for model_name in MODEL_NAMES:
    print(f"\n--- Endpoint: /predict/{model_name} ---")
    for i, penguin in enumerate(penguins, start=1):
        response = requests.post(f"{URL_BASE}/{model_name}", json=penguin)
        print(f"Petició {i} | Input: {json.dumps(penguin)}")
        print(f"Resposta {i} [HTTP {response.status_code}]:\n{json.dumps(response.json(), indent=2)}")