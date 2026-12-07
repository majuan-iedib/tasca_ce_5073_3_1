import pickle
import pandas as pd
from flask import Flask, jsonify, request
from config.cfg import Species, CATEGORICAL, NUMERICAL, MODELS_DIR, MODEL_NAMES

app = Flask('penguins-predict')

models = {}
for name in MODEL_NAMES:
    with open(f'{MODELS_DIR}/{name}_model.pck', 'rb') as f:
        models[name] = pickle.load(f)


def predict_penguin(penguin_data, model_tuple):
    sc, dv, model = model_tuple
    df_input = pd.DataFrame([penguin_data])
    df_input[NUMERICAL] = sc.transform(df_input[NUMERICAL])
    X = dv.transform(df_input[CATEGORICAL + NUMERICAL].to_dict(orient='records'))
    
    pred_class = int(model.predict(X)[0])
    pred_proba = float(model.predict_proba(X)[0][pred_class])
    
    return {
        'species_id':   pred_class,
        'species':      Species(pred_class).name,
        'probability':  round(pred_proba, 4)
    }


@app.route('/predict/<model_name>', methods=['POST'])
def predict(model_name):
    if model_name not in models:
        return jsonify({'error': 'Model not found'}), 404
    
    penguin = request.get_json()
    result = predict_penguin(penguin, models[model_name])
    return jsonify(result)


if __name__ == '__main__':
    app.run(debug=True, port=8000)