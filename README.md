# Zeytin Çeşitleri Spektral Benzerlik Analizi

ASD FieldSpec spektroradyometre verileri (`350–2500 nm`, 1 nm adım) üzerinde zeytin çeşitlerinin spektral benzerliğini, mekânsal tutarlılığını ve zamansal kaymasını analiz eden modüler ve tekrarlanabilir Python boru hattı.

## Temel Özellikler

- Atmosferik gürültü içeren `418` bant (`1350–1460`, `1790–1960` ve `2365–2500 nm`) hesaplamaların dışında kalır ve grafiklerde boşluk olarak gösterilir. Tam spektrumda `1733` geçerli bant kullanılır.
- **Koşullu Çarpımsal Splice Düzeltmesi:** ASD VNIR (`350–1000 nm`) → SWIR1 (`1001–1789 nm`) detektör sınırındaki sıçrama, SWIR1 eğimi referans alınarak düzeltilir. Gürültü tabanı içindeki eğrilere (`|Δ| < 0.002` deadband eşiği) dokunulmaz. İsteğe bağlı blok-bazlı Savitzky–Golay yumuşatması (`--savgol`) varsayılan olarak kapalıdır.
- **İzole Analiz Senaryoları:**
  - **`S1_Cesitler_Arasi`:** Aynı lokasyon (Bornova) ve dönemde (II. Dönem) 14 zeytin çeşidi arası karşılaştırma (`91` çift).
  - **`S2_Mekansal_D2` & `S2_Mekansal_D1`:** Aynı çeşidin farklı lokasyonlardaki mekânsal tutarlılığı (`18` ve `6` çift).
  - **`S3_Zamansal`:** Aynı lokasyon ve çeşitte I. ve II. dönem arasındaki zamansal kayma (`6` çift).
- **Fiziksel ana metrikler**
  - **SAM (Spectral Angle Mapper):** Parlaklık ölçeğinden bağımsız eğri şekli benzerliği (derece ve radyan); ayrıca tüm çiftlerde **Ham vs. Splice SAM** duyarlılık ve sıra değişimi tablosu (`Ham_vs_Splice_SAM`).
  - **Medyan Mutlak Yansıma Farkı (`Medyan |ΔR|`) & Fark Profili (`ΔR(λ)`):** Şekil olarak benzer eğriler arasındaki yansıma seviyesi farkını ve farkın yoğunlaştığı dalga boylarını ortaya koyar.
  - **Destekleyici Ölçüler:** **SID** (Spectral Information Divergence), **SCM** (Spectral Correlation Mapper) ve dalga boyu sırasını koruyan kümülatif enerji ayrışması (**CDF-KS**).
  - **Spektral Alt Bölgeler:** Tüm spektrumun yanında 5 alt bölge (`VIS: 400–700 nm`, `Red-Edge: 680–750 nm`, `NIR: 750–1349 nm`, `SWIR1: 1461–1789 nm`, `SWIR2: 1961–2364 nm`).
- **QGIS-Bağımsız Çekirdek:** `src/metrics.py` dosya yollarından, pandas DataFrame yapılarından ve çizim kütüphanelerinden tamamen bağımsız olarak tasarlanmıştır.
- **Keşifsel Wilcoxon** varsayılan olarak açıktır. `wilcoxon_stat`, `p_raw`, `p_fdr` ve `anlamli_fdr_005` sütunları eşleştirilmiş dalga boyu bantları üzerinden hesaplanır. BH-FDR düzeltmesi, S1 ve S3'te her spektral bölge içinde, S2'de her dönem, çeşit ve spektral bölge içinde uygulanır. S2 tablolarındaki `p_fdr_senaryo` ayrıca aynı dönem ve bölgedeki tüm mekânsal çiftleri kapsar. Ardışık bantlar bağımlıdır. Sonuçlar keşifsel olarak yorumlanır ve bağımsız ağaç veya parsel düzeyinde çeşit ayrımını doğrulamaz.
- **Friedman, K–S/CvM ve TOST** `--include-stat-tests` ile keşifsel olarak hesaplanır. Python API'siyle özel TOST eşiği verildiğinde `tost_alpha` sütunu kullanılan eşiği gösterir. Eski karar sütunu adları korunur.

---

## Proje Yapısı

```text
zeytin_spektral_analiz/
├── data/
│   └── Spektroradyometre_Verileri.xlsx   # 4 izole sekmeli ASD spektrum verisi
├── src/
│   ├── __init__.py
│   ├── io_utils.py                       # Excel/CSV okuma-yazma ve şema doğrulama
│   ├── preprocess.py                     # Koşullu splice düzeltmesi ve opsiyonel Savitzky–Golay
│   ├── metrics.py                        # Saf NumPy/SciPy metrik çekirdeği
│   ├── scenarios.py                      # S1, S2 (D1/D2), S3 ve Ham vs. Splice akışları
│   └── plotting.py                       # 300 DPI yayın kalitesinde grafik üretimi
├── tests/
│   └── test_metrics.py                   # Birim ve uçtan uca entegrasyon testleri
├── outputs/
│   ├── tables/                           # tum_senaryolar_ozet.xlsx (15 sekme) + 15 CSV
│   └── figures/                          # 9 adet 300 DPI PNG grafik
├── main.py                               # Ana komut satırı çalıştırıcısı
├── requirements.txt                      # Python bağımlılıkları
└── README.md
```

---

## Kurulum

Python `3.10+` (önerilen `3.12`) gerektirir.

```powershell
# 1. Depoyu klonlayın
git clone https://github.com/huseyineroglu-16/zeytin_spektral_analiz.git
cd zeytin_spektral_analiz

# 2. Sanal ortam oluşturun ve etkinleştirin
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Bağımlılıkları kurun
pip install -r requirements.txt
```

---

## Kullanım

```powershell
# Fiziksel metrikler ve keşifsel Wilcoxon (15 sekme, 15 CSV, 9 grafik)
python main.py

# Yalnızca fiziksel metrikler (14 sekme, 9 grafik)
python main.py --no-wilcoxon

# Wilcoxon'a ek olarak Friedman, K–S/CvM ve TOST (17 sekme, 11 grafik)
python main.py --include-stat-tests

# Diğer seçenekler
python main.py --input data/Spektroradyometre_Verileri.xlsx --output-dir outputs
python main.py --splice-deadband 0.002   # Koşullu splice eşiği (varsayılan: 0.002)
python main.py --savgol                  # Blok-bazlı Savitzky–Golay yumuşatmasını açar
python main.py --no-plots                # Tabloları üretir, mevcut grafik dosyalarını korur
```

### Birim Testlerini Çalıştırma

```powershell
pytest -v
```

---

## Özet Sonuçlar (`Spektroradyometre_Verileri.xlsx`)

- **Splice Doğrulama (4 sekme: `45` sütun / `31` benzersiz eğri, `40/45` uygulandı):** Maksimum detektör sıçraması `0.042236` → `0.001564` değerine indirildi.
- **Ham vs. Splice Etkisi (`S1`):** Ortalama SAM `3.391°` → `2.981°` (maksimum `|ΔSAM| = 2.458°`, `Erkence – Kilis Yağlık`).

| Senaryo | Çift Sayısı | Ortalama SAM (°) | Ort. Medyan \|ΔR\| | Ortalama SID | Ortalama SCM | Ortalama CDF-KS | Keşifsel Wilcoxon (`p_fdr < 0.05`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1_Cesitler_Arasi` | 91 | 2.981 (±1.523) | 0.0314 | 0.00850 | 0.99816 | 0.0248 | 91/91 |
| `S2_Mekansal_D2` | 18 | 4.424 (±3.164) | 0.0233 | 0.02272 | 0.99808 | 0.0330 | 17/18 |
| `S2_Mekansal_D1` | 6 | 2.059 (±0.671) | 0.0285 | 0.00348 | 0.99859 | 0.0130 | 6/6 |
| `S3_Zamansal` | 6 | 4.121 (±1.413) | 0.0166 | 0.01401 | 0.99725 | 0.0304 | 4/6 |

---

## Çıktı Tabloları ve Grafikler

- **Excel özeti** `outputs/tables/tum_senaryolar_ozet.xlsx` dosyasında `15` sekme ve her sekmenin karşılığı olan bir CSV bulunur. Wilcoxon sonuçları `S1_Ikili_Sonuclar`, iki `S2_Mekansal` sekmesi, `S3_Zamansal` ve `Alt_Bolge_Detay` içinde yer alır. `S1_Matris_p_fdr`, çeşitler arası tam spektrumun düzeltilmiş Wilcoxon p-değerlerini gösterir.
- **Grafikler (`outputs/figures/`, 300 DPI PNG):** `01`–`09` arası tüm senaryo, ısı haritası ve spektral fark grafikleri.

### Örnek Grafikler

![S1 Spektral Eğriler](outputs/figures/02_s1_spektral_egriler.png)
![S1 SAM Isı Haritası](outputs/figures/03_s1_isi_haritasi_sam.png)
![Spektral Fark Profili](outputs/figures/09_spektral_fark_grafigi.png)
