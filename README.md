# CineMetrics: film beğenisi tahmini

FET445 Veri Madenciliği final projesi
Aslıhan Erarslan (23040101020), Rabia Korkmaz (23040101035)

**Sunum Videosu:** https://youtu.be/2ltRni5F4TM

**Araştırma sorusu:** Bir filmin TMDB ortalama puanının 7,0 ve üzerinde olup olmayacağı, izleyici oyu ve gişe bilgisi kullanılmadan ne ölçüde tahmin edilebilir? Filtre tabanlı (ANOVA F) ve gömülü (L1) öznitelik seçimi sonucu nasıl etkiler?

## Veri
- Kaynak: Kaggle, *Full TMDB Movies Dataset 2024 (1M Movies)*, `TMDB_movie_dataset_v11.csv`
  https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies
- Lisans: **ODC-By v1.0** · İndirme tarihi: **15.11.2026**
- Veri seti sürekli güncellendiği için aynı sonuçları almak adına depodaki `data/train_data.csv`, `data/train_meta.csv` ve `data/test_data.csv` dosyalarını kullanabilirsiniz (1. adımı atlayabilirsiniz).
- Ham dosya 100 MB'ı geçtiği için depoya eklenmedi. Colab'de zip dosyasını Drive ana dizinine `archive (1).zip` olarak, yerelde `data/raw/` içine koyun.

## Çalıştırma sırası
1. `RabiaKorkmaz_23040101035_CineMetrics_FET445_1.ipynb`: temizleme, bölme, veri sözlüğü, EDA
2. `AslihanErarslan_23040101020_CineMetrics_FET445_1.ipynb`: L1 yolu ve modeller
3. `RabiaKorkmaz_23040101035_CineMetrics_FET445_2.ipynb`: ANOVA F yolu ve modeller
4. `AslihanErarslan_23040101020_CineMetrics_FET445_2.ipynb`: ekip tablosu, hata analizi, ek deneyler

2 ve 3 birbirinden bağımsız, 4 için ikisinin de çıktısı lazım.

**Colab:** Klasörü Drive'a `MyDrive/CineMetrics` adıyla yükleyip notebook'ları oradan açın.
**Yerel:** `pip install -r requirements.txt` çalıştırıp bu klasörde `jupyter notebook` açın.

## Dosyalar
- `RabiaKorkmaz_23040101035_CineMetrics_FET445_ProjectReport.pdf`: proje raporu
- `ortak.py`: iki notebook'un ortak kullandığı ayarlar, ön işleme ve değerlendirme fonksiyonları
- `data/`: bölünmüş veri · `sonuclar/`: tablolar ve JSON çıktıları (`.joblib` dosyaları 25 MB sınırı nedeniyle eklenmedi) · `grafikler/`: çıktılar
