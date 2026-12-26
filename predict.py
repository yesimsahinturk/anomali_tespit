"""Kaydedilmiş modelle tahmin (eğitim yapılmaz).
Örnek: python predict.py '{"Temperature":50,"Vibration":0.8,"Pressure":3.5,"Motor_RPM":1400,"Current":10,"Working_Hours":8}'
"""
import json, sys
from pathlib import Path
import joblib, tensorflow as tf
from common import FEATURES, validate, recon_error

HERE = Path(__file__).resolve().parent
config = json.loads((HERE / "config.json").read_text())
scaler = joblib.load(HERE / "scaler.joblib")
model = tf.keras.models.load_model(HERE / "anomaly_model.keras")

def predict(record):
    """Yalnızca sensör alanlarını kullanır; diğer alanlar yok sayılır."""
    try:
        if not isinstance(record, dict):
            raise ValueError("Girdi bir JSON nesnesi olmalıdır")
        x = scaler.transform(validate(record).reshape(1, -1))
    except ValueError as e:
        return {"status": "HATA", "message": str(e)}
    err = float(recon_error(model, x)[0])
    return {"status": "ANOMALİ" if err > config["threshold"] else "NORMAL",
            "error": round(err, 6), "threshold": round(config["threshold"], 6)}

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    try:
        data = json.loads(sys.argv[1])
    except json.JSONDecodeError:
        sys.exit("HATA: geçersiz JSON")
    print(json.dumps(predict(data), ensure_ascii=False))
