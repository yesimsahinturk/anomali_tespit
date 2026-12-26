# Endüstriyel Anomali Tespit Sistemi (Autoencoder)

Makinelerin normal davranışını yalnızca sensör verisinden öğrenip yeniden oluşturma hatası yüksek kayıtları anomali sayar.

## Çalıştırma
```bash
pip install -r requirements.txt
python generate_data.py   # factory_dataset.csv
python train.py           # eğitim, results.csv, model, grafikler
python test_system.py     # 9 test
python predict.py '{"Temperature":50,"Vibration":0.8,"Pressure":3.5,"Motor_RPM":1400,"Current":10,"Working_Hours":8}'
```

## Veri
1.500 normal + 150 anomali (50 aşırı ısınma, 50 mekanik titreşim, 50 basınç kaçağı). Veri sentetiktir. Normal kayıtlarda sıcaklık, titreşim, devir ve akım ortak bir "yük" değişkenine bağlanmıştır; basınç ve çalışma saati ayrı değişir. `Fault_Scenario` yalnızca analiz için eklenmiştir.

## Ön işleme
- Bölme (normal): 1050 eğitim / 150 doğrulama / 300 test. Test kümesine 150 anomali eklendi (toplam 450).
- `StandardScaler` yalnızca eğitim verisine fit edildi.
- Girdi = hedef: eğitim (1050, 6), doğrulama (150, 6).

| Model dışı sütun | Neden |
|---|---|
| Record_ID, Machine_ID | Kimlik bilgisi, fiziksel davranış taşımaz |
| Is_Anomaly, Fault_Scenario | Etiket; kullanılırsa veri sızıntısı olur |
| Maintenance_Note, Archived_Task | Serbest metin / arşiv kaydı; kapsam yalnızca sensörler |

## Mimari
6 → 64 → 32 → 16 → **3** → 16 → 32 → 64 → 6. Gizli katmanlar ReLU; bottleneck ve çıkış linear (standartlaştırılmış veri negatif de olabildiği için).

Parametre = Σ(girdi × nöron + nöron):
448 + 2080 + 528 + 51 + 64 + 544 + 2112 + 390 = **6217** (`model.summary()` ile aynı).

## Sonuçlar
Adam (0.001), 20 epoch, batch 32, aynı başlangıç ağırlıkları. Huber delta = 1.0. Ortak hata: örnek başına MSE. Eşik: doğrulama hatasının 95. yüzdeliği.

| Metrik | A (MSE) | B (MAE) | C (Huber) |
|---|---|---|---|
| Accuracy | 0.9556 | 0.9622 | **0.9644** |
| Precision | 0.8916 | 0.9080 | **0.9136** |
| Recall | 0.9867 | 0.9867 | 0.9867 |
| F1 | 0.9367 | 0.9457 | **0.9487** |
| Test MSE | 1.694 | **1.631** | 1.688 |
| Test MAE | 0.613 | **0.584** | 0.614 |
| Doğrulama MSE | 0.02616 | 0.02639 | **0.02543** |
| Eğitim kaybı | 0.0238 | 0.1166 | 0.0119 |
| Doğrulama kaybı | 0.0262 | 0.1168 | 0.0127 |
| Süre (sn) | 3.01 | 2.91 | 2.94 |
| Eşik | 0.0709 | 0.0737 | 0.0711 |
| TN / FP / FN / TP | 282/18/2/148 | 285/15/2/148 | 286/14/2/148 |

Süreler donanıma göre değişir (yukarıdakiler CPU). Kayıp değerleri farklı fonksiyonlara ait olduğu için birbiriyle doğrudan karşılaştırılmaz. Test MSE/MAE anomalileri de içerdiğinden yüksektir; düşük olması daha iyi tespit anlamına gelmez.

**Kayıp fonksiyonunun etkisi:** Üç model de aynı 148 anomali sayısını yakaladı; fark yalnızca yanlış alarmlarda (18, 15, 14). Bu fark küçüktür ve tek bir rastgele tohumla elde edilmiştir; Huber'in genel olarak üstün olduğunu kanıtlamaz.

**Sınırlılık:** Sentetik anomaliler çoğunlukla normal aralığın belirgin dışındadır. Gerçek fabrika verisinde başarı daha düşük olabilir.

## Sorular
**1. Bottleneck'in görevi?** 6 özelliği 3 boyuta sıkıştırır; model girdiyi ezberlemek yerine normal verideki ilişkileri öğrenmek zorunda kalır. Bu ilişkilere uymayan kayıtlar kötü yeniden oluşturulur.

**2. MSE, MAE, Huber farkı?** MSE hatanın karesini alır, büyük hataları ağır cezalandırır. MAE mutlak değer alır, aykırı değerlere daha dayanıklıdır. Huber küçük hatada (|e| ≤ delta) karesel, büyük hatada doğrusaldır.

**3. Hangisi daha başarılı?** Huber (C): en düşük doğrulama MSE'si (seçim ölçütü) ve test F1 0.9487.

**4. Toplam iterasyon?** ceil(1050/32) = 33 adım × 20 epoch = 660; üç model için **1980**.

**5. Model dışı sütunlar?** Yukarıdaki tabloda.

**6. Projeye uygun olmayan arşiv gereksinimleri?** A-102 (NLP sınıflandırma), A-104 (personel takip arayüzü), A-105 (Softmax / Categorical Crossentropy / 2 nöron / 100 epoch; sınıflandırma ayarıdır), A-106 (satış tahmini), A-108 (yemek menüsü). A-101, A-103 ve A-107 bakım notudur; model girdisi değildir.

**7. Eşik yükseltilirse?** Daha az kayıt anomali sayılır: yanlış alarm azalır, kaçırılan arıza artabilir. Model C'de:

| Yüzdelik | Eşik | Precision | Recall | FP | FN |
|---|---|---|---|---|---|
| 90 | 0.0549 | 0.836 | 0.987 | 29 | 2 |
| 95 | 0.0711 | 0.914 | 0.987 | 14 | 2 |
| 99 | 0.0889 | 0.955 | 0.987 | 7 | 2 |

Bu veride recall değişmedi; daha yüksek eşiklerde düşmesi beklenir. Tablo yalnızca analizdir, eşik test verisine göre seçilmemiştir.

## Sistem testleri
9/9 geçti. Negatif, eksik, metin ve tümü sıfır girişler hata mesajı döndürür. Sensörleri aynı, bakım/arşiv kayıtları farklı iki makine **aynı** sonucu aldı (hata 0.002561, NORMAL), çünkü metin alanları modele girmez.

Kaydetme öncesi ve yeniden yükleme sonrası tahminler eşleşti (maksimum fark 0.0).
