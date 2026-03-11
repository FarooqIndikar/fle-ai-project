from fastapi import FastAPI
import pickle
import numpy as np

# create API instance
app = FastAPI()


# load trained model
model = pickle.load(open("models/productivity_model.pkl","rb"))


@app.get("/")
def home():
    return {"message":"FLE Productivity Prediction API Running"}


@app.post("/predict")
def predict(
    shift_hours:int,
    worker_experience:int,
    machine_utilization:float,
    idle_time:int,
    error_rate:float,
    efficiency_score:float
):

    data = np.array([[
        shift_hours,
        worker_experience,
        machine_utilization,
        idle_time,
        error_rate,
        efficiency_score
    ]])

    prediction = model.predict(data)

    return {
        "predicted_units_produced": float(prediction[0])
    }
