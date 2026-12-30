# CineMetrics: Film Beğenisi Tahmini

FET445 Veri Madenciliği final projesi  
Aslıhan Erarslan (23040101020), Rabia Korkmaz (23040101035)

- **GitHub Deposu:** https://github.com/rabia28k/CineMetrics
- **Sunum Videosu:** https://youtu.be/2ltRni5F4TM
- **Araştırma sorusu:** Bir filmin TMDB ortalama puanının 7,0 ve üzerinde olup olmayacağı, izleyici oyu ve gişe bilgisi kullanılmadan ne ölçüde tahmin edilebilir? Filtre tabanlı (ANOVA F) ve gömülü (L1) öznitelik seçimi sonucu nasıl etkiler?

## Veri
- **Kaynak:** Kaggle, *Full TMDB Movies Dataset 2024 (1M Movies)* (`TMDB_movie_dataset_v11.csv`) — https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies
- **Lisans:** ODC-By v1.0 · **İndirme tarihi:** 15.11.2026
- Veri seti sürekli güncellendiği için aynı sonuçları almak adına depodaki `data/train_data.csv`, `data/train_meta.csv` ve `data/test_data.csv` dosyalarını kullanabilirsiniz (1. adımı atlayabilirsiniz).
- Ham dosya (`archive (1).zip`, ~261,9 MB) 100 MB sınırını aştığı için GitHub'a eklenmedi. Ham veriden başlamak için Colab'de Drive ana dizinine `archive (1).zip` olarak, yerelde `data/raw/` içine koyun.

## Çalıştırma sırası
1. `RabiaKorkmaz_23040101035_CineMetrics_FET445_1.ipynb`: temizleme, bölme, veri sözlüğü, EDA
2. `AslihanErarslan_23040101020_CineMetrics_FET445_1.ipynb`: L1 yolu ve modeller
3. `RabiaKorkmaz_23040101035_CineMetrics_FET445_2.ipynb`: ANOVA F yolu ve modeller
4. `AslihanErarslan_23040101020_CineMetrics_FET445_2.ipynb`: ekip tablosu, hata analizi, ek deneyler

2 ve 3 birbirinden bağımsızdır; 4 için ikisinin de çıktısı gerekir.

- **Colab:** Klasörü Drive'a `MyDrive/CineMetrics` adıyla yükleyip notebook'ları oradan açın.
- **Yerel:** `pip install -r requirements.txt` çalıştırıp bu klasörde `jupyter notebook` açın.

## Dosyalar
- `RabiaKorkmaz_23040101035_CineMetrics_FET445_ProjectReport.pdf`: proje raporu
- `ortak.py`: notebook'ların ortak kullandığı ayarlar, ön işleme ve değerlendirme fonksiyonları
- `requirements.txt`: bağımlılık listesi
- `data/`: bölünmüş veri ve sözlük dosyaları
- `sonuclar/`: tablolar ve JSON çıktıları (`.joblib` model dosyaları 25 MB üzeri olduğu için depoya eklenmedi)
- `grafikler/`: rapor ve analiz görselleri

> Not: Sunum videosu (`.mp4`) ve ham veri arşivi GitHub yükleme boyutu sınırları nedeniyle depoda yer almamaktadır; sunuma yukarıdaki YouTube bağlantısından erişilebilir.
