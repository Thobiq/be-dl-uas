from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import List
import datetime
import numpy as np
import tensorflow as tf
import os
import json
import paho.mqtt.client as mqtt
import joblib

from database import engine, SessionLocal, Base, SensorRecord, get_db

app = FastAPI(title="IoT Fish Pond Monitoring API")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Model
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model', 'model_lstm_kualitas_air.keras')
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# Load Scaler
SCALER_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'model', 'scaler_kualitas_air.pkl')
try:
    scaler = joblib.load(SCALER_PATH)
    print("Scaler loaded successfully.")
except Exception as e:
    print(f"Error loading scaler: {e}")
    scaler = None

# MQTT Setup
MQTT_BROKER = "broker.hivemq.com"
MQTT_PORT = 1883
MQTT_TOPIC = "goldglem/ras/sensor"

def on_connect(client, userdata, flags, rc):
    print(f"Connected to MQTT Broker with result code {rc}")
    client.subscribe(MQTT_TOPIC)

def on_message(client, userdata, msg):
    print(f"MQTT Message Received on {msg.topic}: {msg.payload.decode()}")
    try:
        # Pre-process payload for common ESP32 JSON formatting issues
        payload_str = msg.payload.decode().replace("'", '"')
        payload = json.loads(payload_str)
        
        # Make keys case-insensitive
        if isinstance(payload, dict):
            payload_lower = {k.lower(): v for k, v in payload.items()}
        else:
            payload_lower = {}
            
        db = SessionLocal()
        db_record = SensorRecord(
            suhu=float(payload_lower.get("suhu", 0.0)),
            ph=float(payload_lower.get("ph", 0.0)),
            amonia=float(payload_lower.get("amonia", 0.0))
        )
        db.add(db_record)
        db.commit()
        db.close()
    except Exception as e:
        print(f"Error processing MQTT message: {e}")

mqtt_client = mqtt.Client()
mqtt_client.on_connect = on_connect
mqtt_client.on_message = on_message

@app.on_event("startup")
def startup_event():
    try:
        mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
        mqtt_client.loop_start()
        print(f"Started MQTT client, connecting to {MQTT_BROKER}:{MQTT_PORT} on topic {MQTT_TOPIC}")
    except Exception as e:
        print(f"Error connecting to MQTT: {e}")

@app.on_event("shutdown")
def shutdown_event():
    mqtt_client.loop_stop()
    mqtt_client.disconnect()
    print("Stopped MQTT client")

# Pydantic Schemas
class SensorDataCreate(BaseModel):
    suhu: float
    ph: float
    amonia: float

class SensorDataResponse(SensorDataCreate):
    id: int
    timestamp: datetime.datetime

    class Config:
        orm_mode = True

class PredictionResponse(BaseModel):
    suhu: float
    ph: float
    amonia: float

@app.post("/api/sensor", response_model=SensorDataResponse)
def add_sensor_data(data: SensorDataCreate, db: Session = Depends(get_db)):
    db_record = SensorRecord(suhu=data.suhu, ph=data.ph, amonia=data.amonia)
    db.add(db_record)
    db.commit()
    db.refresh(db_record)
    return db_record

@app.get("/api/monitoring", response_model=List[SensorDataResponse])
def get_monitoring_data(limit: int = 100, db: Session = Depends(get_db)):
    # Get latest records, ordered by timestamp ascending for chart
    records = db.query(SensorRecord).order_by(SensorRecord.timestamp.desc()).limit(limit).all()
    return records[::-1]

@app.get("/api/predict", response_model=PredictionResponse)
def get_prediction(db: Session = Depends(get_db)):
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded")

    # The model expects 360 timesteps. We fetch the last 360 records.
    records = db.query(SensorRecord).order_by(SensorRecord.timestamp.desc()).limit(360).all()
    records = records[::-1] # Reverse to get chronological order
    
    if not records:
        raise HTTPException(status_code=400, detail="No data available for prediction")
    
    # Extract features
    features = [[r.suhu, r.ph, r.amonia] for r in records]
    
    # Pad if we have less than 360 records
    if len(features) < 360:
        padding_length = 360 - len(features)
        # Pad by repeating the first record
        padding = [features[0]] * padding_length
        features = padding + features
        
    # Scale features using the loaded scaler
    features_array = np.array(features)
    if scaler is not None:
        try:
            features_array = scaler.transform(features_array)
        except Exception as e:
            print(f"Warning: Failed to scale features: {e}")
            
    # Prepare input for model: shape (1, 360, 3)
    input_data = np.array([features_array], dtype=np.float32)
    
    # Predict
    try:
        prediction = model.predict(input_data)
        
        # Inverse scale prediction
        if scaler is not None:
            try:
                prediction = scaler.inverse_transform(prediction)
            except Exception as e:
                print(f"Warning: Failed to inverse scale prediction: {e}")
                
        # Assuming output is shape (1, 3) -> [suhu, ph, amonia]
        pred_suhu, pred_ph, pred_amonia = prediction[0]
        return PredictionResponse(
            suhu=float(pred_suhu),
            ph=float(pred_ph),
            amonia=float(pred_amonia)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

# Add some dummy data endpoint for quick testing if needed
@app.post("/api/seed")
def seed_dummy_data(db: Session = Depends(get_db)):
    import random
    for i in range(360):
        suhu = 28.0 + random.uniform(-2, 2)
        ph = 7.0 + random.uniform(-0.5, 0.5)
        amonia = 0.05 + random.uniform(-0.02, 0.05)
        record = SensorRecord(suhu=suhu, ph=ph, amonia=amonia, timestamp=datetime.datetime.utcnow() - datetime.timedelta(minutes=360-i))
        db.add(record)
    db.commit()
    return {"status": "seeded"}
