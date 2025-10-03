from fastapi import FastAPI
import pickle
import pandas as pd
from data_model import Water

app = FastAPI(
    title = 'Water Potability Prediction API',
    description = 'An API to predict water potability using a pre-trained machine learning model.',
    version = '1.0.0'
)

with open(r'D:\DK\Work_Life\Technical_Skills\Projects\Project_1\random_forest_model.pkl', 'rb') as f:
    model = pickle.load(f)

@app.get("/")
def index():
    return  "Welcome to the Water Potability Prediction API!"

@app.post("/predict")
def model_predict(water: Water):
    sample = pd.DataFrame({
        'ph': [water.ph],
        'Hardness': [water.Hardness],
        'Solids': [water.Solids],
        'Chloramines': [water.Chloramines],
        'Sulfate': [water.Sulfate],
        'Conductivity': [water.Conductivity],
        'Organic_carbon': [water.Organic_carbon],
        'Trihalomethanes': [water.Trihalomethanes],
        'Turbidity': [water.Turbidity]
    })
    predicted_value = model.predict(sample)

    if predicted_value == 1:
        return "Water is Consumable"
    else:
        return "Water is Not Consumable"

