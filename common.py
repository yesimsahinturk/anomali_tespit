"""Eğitim ve tahminde ortak kullanılan sabitler ve fonksiyonlar."""
import math, numbers
import numpy as np

FEATURES = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]

def validate(record):
    """Geçersiz girişte ValueError. Normal aralık dışı değerler geçerlidir (anomali adayı)."""
    missing = [f for f in FEATURES if record.get(f) is None or record.get(f) == ""]
    if missing:
        raise ValueError(f"Eksik sensör bilgisi: {', '.join(missing)}")
    values = []
    for f in FEATURES:
        v = record[f]
        if isinstance(v, bool) or not isinstance(v, numbers.Real):
            raise ValueError(f"{f} sayısal olmalıdır, gelen değer: {v!r}")
        if not math.isfinite(v):
            raise ValueError(f"{f} sonlu bir sayı olmalıdır")
        if v < 0:
            raise ValueError(f"{f} negatif olamaz: {v}")
        values.append(float(v))
    if all(v == 0 for v in values):
        raise ValueError("Tüm sensörler sıfır: sensör bağlantısını / veri akışını kontrol edin")
    if values[-1] > 24:
        raise ValueError("Working_Hours 24'ten büyük olamaz")
    return np.array(values)

def recon_error(model, x):
    """Tüm modeller için ortak hata: örnek başına MSE."""
    return np.mean((x - model.predict(x, verbose=0)) ** 2, axis=1)
