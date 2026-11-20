# Zeytin Çeşitleri Spektral Benzerlik Analizi

ASD FieldSpec spektroradyometre verileri (`350–2500 nm`, 1 nm adım) üzerinde zeytin çeşitlerinin spektral benzerliğini, mekânsal tutarlılığını ve zamansal kaymasını analiz eden modüler ve tekrarlanabilir Python boru hattı.

## Temel Özellikler

- **Su Buharı Bant Koruması:** Atmosferik gürültü içeren `418` bant (`1350–1460`, `1790–1960` ve `2365–2500 nm`) hiçbir aşamada enterpole edilmez; grafiklerde kırık bırakılır ve tüm hesaplamalar geçerli `1733` bant üzerinden yapılır.
- **Koşullu Çarpımsal Splice Düzeltmesi:** ASD VNIR (`350–1000 nm`) → SWIR1 (`1001–1789 nm`) detektör sınırındaki sıçrama, SWIR1 eğimi referans alınarak düzeltilir. Gürültü tabanı içindeki eğrilere (`|Δ| < 0.002` deadband eşiği) dokunulmaz. İsteğe bağlı blok-bazlı Savitzky–Golay yumuşatması (`--savgol`) varsayılan olarak kapalıdır.
- **İzole Analiz Senaryoları:**
  - **`S1_Cesitler_Arasi`:** Aynı lokasyon (Bornova) ve dönemde (II. Dönem) 14 zeytin çeşidi arası karşılaştırma (`91` çift).
  - **`S2_Mekansal_D2` & `S2_Mekansal_D1`:** Aynı çeşidin farklı lokasyonlardaki mekânsal tutarlılığı (`18` ve `6` çift).
  - **`S3_Zamansal`:** Aynı lokasyon ve çeşitte I. ve II. dönem arasındaki zamansal kayma (`6` çift).
- **Fiziksel / P-Değersiz Ana Metrikler (Varsayılan Mod):**
  - **SAM (Spectral Angle Mapper):** Parlaklık ölçeğinden bağımsız eğri şekli benzerliği (derece ve radyan); ayrıca tüm çiftlerde **Ham vs. Splice SAM** duyarlılık ve sıra değişimi tablosu (`Ham_vs_Splice_SAM`).
  - **Medyan Mutlak Yansıma Farkı (`Medyan |ΔR|`) & Fark Profili (`ΔR(λ)`):** Şekil olarak benzer eğriler arasındaki yansıma seviyesi farkını ve farkın yoğunlaştığı dalga boylarını ortaya koyar.
  - **Destekleyici Ölçüler:** **SID** (Spectral Information Divergence), **SCM** (Spectral Correlation Mapper) ve dalga boyu sırasını koruyan kümülatif enerji ayrışması (**CDF-KS**).
  - **Spektral Alt Bölgeler:** Tüm spektrumun yanında 5 alt bölge (`VIS: 400–700 nm`, `Red-Edge: 680–750 nm`, `NIR: 750–1349 nm`, `SWIR1: 1461–1789 nm`, `SWIR2: 1961–2364 nm`).
- **QGIS-Bağımsız Çekirdek:** `src/metrics.py` dosya yollarından, pandas DataFrame yapılarından ve çizim kütüphanelerinden tamamen bağımsız olarak tasarlanmıştır.
- **Opsiyonel Hipotez Testleri (`--include-stat-tests`):** Ortalama spektral eğrilerde ardışık dalga boyları yüksek otokorelasyonlu olduğundan ve çeşit başına bağımsız biyolojik tekrarlar tabloda yer almadığından, bant-bazlı hipotez testleri (`Wilcoxon + BH-FDR`, `Friedman + Kendall's W`, 2-örneklemli `K–S / CvM` ve `TOST`) varsayılan ana analizde kapalıdır; istendiğinde CLI bayrağıyla keşifsel amaçlı eklenebilir.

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
│   ├── tables/                           # tum_senaryolar_ozet.xlsx (14 sekme) + 14 CSV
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
# Varsayılan: Fiziksel / p-değersiz ana analiz (14 sekme, 14 CSV, 9 grafik)
python main.py

# Opsiyonel: Kodda kapalı tutulan hipotez testlerini de dahil et (17 sekme, 11 grafik)
python main.py --include-stat-tests

# Diğer seçenekler
python main.py --input data/Spektroradyometre_Verileri.xlsx --output-dir outputs
python main.py --splice-deadband 0.002   # Koşullu splice eşiği (varsayılan: 0.002)
python main.py --savgol                  # Blok-bazlı Savitzky–Golay yumuşatmasını açar
python main.py --no-plots                # Yalnızca Excel ve CSV tablolarını üretir
```

### Birim Testlerini Çalıştırma

```powershell
pytest -v
```

---

## Özet Sonuçlar (`Spektroradyometre_Verileri.xlsx`)

- **Splice Doğrulama (4 sekme: `45` sütun / `31` benzersiz eğri, `40/45` uygulandı):** Maksimum detektör sıçraması `0.042236` → `0.001564` değerine indirildi.
- **Ham vs. Splice Etkisi (`S1`):** Ortalama SAM `3.391°` → `2.981°` (maksimum `|ΔSAM| = 2.458°`, `Erkence – Kilis Yağlık`).

| Senaryo | Çift Sayısı | Ortalama SAM (°) | Ort. Medyan \|ΔR\| | Ortalama SID | Ortalama SCM | Ortalama CDF-KS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1_Cesitler_Arasi` | 91 | 2.981 (±1.523) | 0.0314 | 0.00850 | 0.99816 | 0.0248 |
| `S2_Mekansal_D2` | 18 | 4.424 (±3.164) | 0.0233 | 0.02272 | 0.99808 | 0.0330 |
| `S2_Mekansal_D1` | 6 | 2.059 (±0.671) | 0.0285 | 0.00348 | 0.99859 | 0.0130 |
| `S3_Zamansal` | 6 | 4.121 (±1.413) | 0.0166 | 0.01401 | 0.99725 | 0.0304 |

---

## Çıktı Tabloları ve Grafikler

- **Excel Özet Dosyası:** `outputs/tables/tum_senaryolar_ozet.xlsx` (`14` sekme) ve aynı isimlerle `14` ayrı CSV dosyası (`Splice_Dogrulama`, `Ham_vs_Splice_SAM`, `S1_Ikili_Sonuclar`, `S1_Matris_SAM_Deg`, `S1_Matris_Medyan_Fark`, `S1_Matris_SID`, `S1_Matris_SCM`, `S1_Matris_CDF_KS`, `S2_Mekansal_D2`, `S2_Mekansal_D1`, `S2_AltGrup_Ozet`, `S3_Zamansal`, `Alt_Bolge_Detay`, `Alt_Bolge_Ozet`).
- **Grafikler (`outputs/figures/`, 300 DPI PNG):** `01`–`09` arası tüm senaryo, ısı haritası ve spektral fark grafikleri.

### Örnek Grafikler

![S1 Spektral Eğriler](outputs/figures/02_s1_spektral_egriler.png)
![S1 SAM Isı Haritası](outputs/figures/03_s1_isi_haritasi_sam.png)
![Spektral Fark Profili](outputs/figures/09_spektral_fark_grafigi.png)
