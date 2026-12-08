# Spektral Veri Analizi ve Genelleştirilmiş Platform - Uygulama Planı ve Karar Haritası

Bu belge, **"Spektral Veri Formatı"** oturumlarında alınan tüm stratejik kararların, modüler Python mimarisine ve web arayüzüne nasıl aktarıldığını özetleyen resmi referans belgesidir.

---

## 1. Referans Profili ve Geriye Dönük Uyumluluk
- **Konum:** `profiles/zeytin_asd_varsayilan.json`, `main.py`, `src/scenarios.py`, `src/general_analysis.py` (`run_olive_profile_analysis`)
- **Özellikler:** 
  - Tam spektrumda **1733 geçerli bant** (atlanan atmosferik su buharı ve gürültü bantları hariç).
  - Klasik Zeytin Çalışması senaryoları: `S1=91` çift (çeşitler arası), `S2_D2=18` çift, `S2_D1=6` çift (mekânsal tutarlılık), `S3=6` çift (zamansal kayma).
  - ASD FieldSpec varsayılan cihaz profili ile tam uyumluluk ve geriye dönük çalışabilirlik.

## 2. Esnek Veri Girişi ve Birim/Ölçek Dönüşümü
- **Konum:** `src/flexible_io.py`, `data/ornek_vnir_5nm.csv`
- **Özellikler:** 
  - `.xlsx`, `.csv`, `.tsv`, `.txt` formatlarında esnek veri okuma.
  - Dalga boyu birim dönüşümü (`nm` / `µm`), yansıma ölçeği dönüşümü (`oran` [0-1] / `yuzde` [0-100]).
  - Ayarlanabilir dışlanan bant aralıkları ve örnek veri seti (`data/ornek_vnir_5nm.csv` ile `121` bant).
  - Anlık veri önizleme ve şema doğrulama mekanizmaları.

## 3. 3 Seviyeli Metaveri ve Örnekleme Tanısı
- **Konum:** `src/models.py`, `summarize_sampling_and_sessions`
- **Özellikler:** 
  - **Veri Modelleri:** `CihazProfili`, `OlcumOturumu`, `SpektrumKaydi`, `AnalizProfili`.
  - Bahçe / ağaç / tekrar (tekrar ölçüm) seviyelerinde hiyerarşik ayrım.
  - Oturum-çeşit karışması (confounding) tespiti ve otomatik uyarı mekanizmaları.

## 4. Seçilebilir Algoritmalar ve İki Bölgeli/Detektör Bazlı SAM
- **Konum:** `src/general_analysis.py`
- **Özellikler:** 
  - **Metrik Seçimi:** Başlangıçta yalnız **SAM** (Spectral Angle Mapper); ek olarak `MdAD`, `SID`, `SCM`.
  - **İki Bölgeli ve Detektör Bazlı SAM:** `350–1000 nm` (VNIR) ve `1001–2364 nm` (SWIR1/SWIR2) ayrı ayrı veya birleşik analizi.
  - Küçük bant koruması (`<2` bant durumunda güvenli atlama) ve yakınlaştırmadan bağımsız alt aralık hesabı.

## 5. Splice Tanı ve Kullanıcı Seçmeli 3'lü Düzeltme
- **Konum:** `src/preprocess.py`, `src/splice_diagnostics.py`
- **Özellikler:** 
  - **Düzeltme Modları:** `Düzeltmesiz` (varsayılan), `Toplamsal`, `Çarpımsal` + `deadband` eşiği.
  - `1800 nm` üzeri bölgeler için "Değerlendirilemedi" etiketi ve tekrar yön değişimi takibi.
  - `>=%10` aykırı sapma gösteren eğriler için `inceleme_adayi` bayrağı.
  - `800 nm %CV` (Varyasyon Katsayısı) hesaplama, negatif bant uyarıları ve 3'lü önizleme ekranı.

## 6. Uydu Bantlarında Önizleme
- **Konum:** `src/satellite.py`
- **Özellikler:** 
  - Desteklenen sistemler: `Sentinel-2 MSI`, `Landsat 8/9 OLI`, `PlanetScope 8B`, `EnMAP/PRISMA` ve Özel CSV tanımları.
  - Bölgesel uydu bant çakışma uyarıları.
  - Spektral grafiklerde **"Splice düzeltmesine duyarlı"** etiketi ile görsel uyarı.

## 7. Tarayıcı Arayüzü ve Dışa Aktarma
- **Konum:** `app.py`, `src/web_app.py`, `src/static/*`, `src/export_utils.py`
- **Özellikler:** 
  - **Görsel Çıktılar:** PNG, PDF (tam ve yakınlaştırılmış görünüm).
  - **Tablo ve Arşiv Çıktıları:** XLSX, CSV ve tüm raporları içeren ZIP arşivi.
  - Tamamen çevrimdışı çalışabilen, harici CDN bağımlılığı olmayan etkileşimli HTML raporları ve Python standart kütüphanesi (ThreadingHTTPServer) tabanlı yerel Web arayüzü.
