# Yapay Zekâ Kullanım Günlüğü

## Kullanım
Kodların, sentetik veri üreticisinin, README'nin ve bu günlüğün ilk hali yapay zekâ (Claude) ile üretildi ve yapay zekâ tarafından çalıştırıldı.

## Verilen tasarım kararları ve dikkat edilen riskler
- Arşivdeki alakasız görevler (A-102, 104, 105, 106, 108) talimat olarak uygulanmadı, yalnızca veri alanına yazıldı.
- Metin alanları etiketten bağımsız atandı (veri sızıntısını önlemek için).
- Sensörler bağımsız rastgele üretilseydi 3 boyutlu bottleneck normal veriyi iyi öğrenemeyebilirdi; bu yüzden fiziksel ilişki eklendi (denenip karşılaştırılmadı, tasarım kararıdır).
- Çıkışta sigmoid yerine linear kullanıldı (StandardScaler ile uyum).

## Doğrulama yöntemleri
- Parametre sayısı elle hesapla karşılaştırıldı (`assert`).
- Ölçekleyici yalnızca eğitim verisine fit edildi; eşik yalnızca doğrulama verisinden hesaplandı.
- Kaydet / yeniden yükle tahminleri `assert` ile karşılaştırıldı.
- `test_system.py` ile 9 senaryo çalıştırıldı.

## Karşılaşılan durumlar
- GPU bulunamadığı için CUDA uyarısı çıktı; eğitim CPU'da yapıldı.

## Benim yaptığım düzenlemeler ve kontroller
Üretilen kodlarda değişiklik yapmadım.

- Zip dosyasını ayıklayıp projeyi VS Code'da açtım.
- Bilgisayarımdaki Python sürümünün (3.15.3) TensorFlow ile uyumlu olmadığını gördüm; bu yüzden projeyi Google Colab'da çalıştırdım.
- Colab'da `train.py` ile eğitimi tekrarladım ve `test_system.py` ile 9/9 testin geçtiğini gördüm.
- Colab'da eşik değeri 0.071742, normal örneğin hatası 0.002953 çıktı. Depodaki sonuçlarda bunlar 0.071133 ve 0.002561'dir. Test kararları aynıdır; küçük farkın ortam ve donanım farkından kaynaklandığını düşünüyorum.
- Kendi bilgisayarımda Python 3.13 kurup 9 testi çalıştırdım. Sıcaklığı kademeli artırdığımda alarm orta yükte 56 °C'de, daha yüksek yükte 59 °C'de başladı; model sensörler arasındaki ilişkiyi dikkate alıyor.
- Depodaki model, grafikler ve `results.csv` yapay zekânın yaptığı ilk çalıştırmaya aittir.
