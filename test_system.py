"""Sınavın 9. bölümündeki sistem doğrulama testleri."""
from predict import predict

ok = dict(Temperature=50, Vibration=0.75, Pressure=3.5, Motor_RPM=1400, Current=10, Working_Hours=8)
m1 = {**ok, "Machine_ID": "M01", "Maintenance_Note": "Son bakım tamamlandı.", "Archived_Task": "A-102"}
m2 = {**ok, "Machine_ID": "M02", "Maintenance_Note": "Titreşim yükseldi!", "Archived_Task": "A-108"}
cases = [
    ("Normal çalışma", ok, "NORMAL"),
    ("Aşırı sıcaklık", {**ok, "Temperature": 95}, "ANOMALİ"),
    ("Yüksek titreşim", {**ok, "Vibration": 3.5}, "ANOMALİ"),
    ("Negatif motor devri", {**ok, "Motor_RPM": -500}, "HATA"),
    ("Eksik sensör", {k: v for k, v in ok.items() if k != "Current"}, "HATA"),
    ("Metin girişi", {**ok, "Temperature": "sıcak"}, "HATA"),
    ("Tümü sıfır", {k: 0 for k in ok}, "HATA"),
    ("Makine M01", m1, "NORMAL"),
    ("Makine M02", m2, "NORMAL"),
]
passed = 0
for name, data, expected in cases:
    r = predict(data); passed += r["status"] == expected
    print(f"{'GEÇTİ' if r['status'] == expected else 'KALDI'} | {name} | {r}")
same = predict(m1) == predict(m2)
print("M01 ve M02 sonuçları aynı:", same)
print(f"{passed}/{len(cases)} test geçti")
raise SystemExit(0 if passed == len(cases) and same else 1)
