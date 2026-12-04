# ✈️ Sezgen — Havalimanı Pistlerinde Yabancı Cisim (FOD) Tespiti

[![Lisans: AGPL-3.0](https://img.shields.io/badge/Lisans-AGPL--3.0-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![YOLO26](https://img.shields.io/badge/Ultralytics-YOLO26-0B23A9)
![Docker](https://img.shields.io/badge/Docker-CPU%20%7C%20GPU-2496ED?logo=docker&logoColor=white)

**Sezgen**, pist ve taksi yollarındaki yabancı cisimleri (*Foreign Object Debris*, FOD: cıvata, somun, metal parça, taş, kablo vb.) video, görsel veya canlı kamera akışından tespit eden web tabanlı bir operatör panelidir. Her tespite risk seviyesi atar, aynı cismi tek kayıtta toplar ve sonuçları CSV/PDF olarak raporlar.

> **In English:** Sezgen is a FastAPI + Ultralytics YOLO26 web app that detects foreign object debris on airport runways from video, images, or RTSP/USB cameras. The UI and docs are in Turkish.

> [!IMPORTANT]
> Sezgen çalışan bir prototiptir; sertifikalı bir havacılık emniyet sistemi değildir. Gerçek pist denetiminin yerine kullanılmamalıdır.

## Arayüz

| Aydınlık tema | Karanlık tema |
| :---: | :---: |
| ![Aydınlık tema: 31 sınıflı model bir pili tespit ediyor](assets/screenshots/light_theme.jpg) | ![Karanlık tema: tek sınıflı model bir metal parçayı tespit ediyor](assets/screenshots/dark_theme.jpg) |
| `best1.pt` (31 sınıf), FOD-A doğrulama görseli | `best2.pt` (tek sınıf), Roboflow test görseli |

## Özellikler

- **Üç giriş türü:** video (`.mp4 .avi .mov .mkv .webm .m4v`), görsel (`.jpg .png .bmp .webp`) ve canlı RTSP / USB kamera.
- **İki tarama modu**
  - *Canlı Akış:* tam kare çıkarımı. Çıkarım yetişemezse ara kareler atlanır, video yavaşlamaz.
  - *Derin Tarama:* tam kare ve %20 örtüşmeli karolar birlikte taranır; küçük cisimler için daha duyarlı, ama belirgin şekilde yavaştır. Görsellerde her zaman bu mod kullanılır.
- **Risk sınıflandırması:** 31 FOD-A sınıfı Türkçe etikete ve Yüksek / Orta / Düşük riske eşlenir.
- **Tekilleştirme:** art arda karelerde görülen aynı cisim tek kayıt olur ve en güvenli karesi saklanır. Listeden bir cisme tıklamak videoyu o kareye sarar.
- **Canlı ayar:** güven, çakışma (IoU) ve alarm eşikleri ile çözünürlük (320–1280 px) çalışırken değişir.
- **Model yönetimi:** `.pt` ve `.onnx` modeller arayüzden yüklenir ve seçilir.
- **Rapor ve grafik:** CSV/PDF tespit raporu; aktif modele ait gerçek eğitim eğrileri.

Uygulamada sahte veya simüle veri yoktur. Model yüklü değilse hiçbir kutu çizilmez.

## Hızlı başlangıç

### 1. Model ağırlığını ekleyin

Ağırlıklar depoda **yoktur**. Kendi eğittiğiniz YOLO modelini (`.pt` veya `.onnx`) `models/` klasörüne koyun ya da uygulama açıldıktan sonra **Model Ayarları** panelinden yükleyin. Başlangıçta `models/best.pt` aranır; bulunamazsa klasördeki ilk model yüklenir.

### 2. Çalıştırın

**Yerel**

```bash
git clone https://github.com/Mustafayildiiz/Sezgen.git
cd Sezgen
python -m venv .venv
.venv\Scripts\activate           # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

**Docker**

```bash
docker compose up --build -d sezgen-web                 # CPU
docker compose --profile gpu up --build -d sezgen-gpu   # NVIDIA GPU (CUDA)
```

Panel: **http://localhost:8000** · API belgesi: **http://localhost:8000/docs**

Denemek için `test/` klasöründeki örnek görselleri kullanabilirsiniz.

> [!WARNING]
> Uygulamada kimlik doğrulama yoktur ve varsayılan olarak tüm ağ arayüzlerini (`0.0.0.0`) dinler. Yalnızca güvendiğiniz ağda çalıştırın veya `SEZGEN_HOST=127.0.0.1` verin. `.pt` dosyaları yüklenirken kod çalıştırabilir; yalnızca güvendiğiniz modelleri yükleyin.

### Ortam değişkenleri

| Değişken | Varsayılan | Açıklama |
|---|---|---|
| `SEZGEN_HOST` / `SEZGEN_PORT` | `0.0.0.0` / `8000` | Dinlenen adres ve port |
| `SEZGEN_RELOAD` | `false` | Geliştirme için otomatik yeniden yükleme |
| `MODEL_PATH` | `models/best.pt` | Başlangıçta yüklenecek model |
| `RESULTS_CSV_PATH` | `models/results.csv` | Modele özel CSV yoksa kullanılan eğitim kaydı |
| `DEFAULT_CONF` / `DEFAULT_IOU` / `DEFAULT_ALARM_THRESH` | `0.44` / `0.65` / `0.85` | Başlangıç eşikleri |

## Modeller ve sonuçlar

Projede iki YOLO26m modeli eğitildi:

| | `best1.pt` | `best2.pt` |
|---|---|---|
| Veri seti | FOD-A v2.1 | Roboflow FOD Runway Dataset v2 |
| Sınıf | 31 (cismin türünü söyler) | 1 (`FOD`: cisim var / yok) |
| Çözünürlük | 640 px | 960 px |
| Eğitilen epoch | 150 | 132 (erken durdurma) |
| Precision / Recall (doğrulama) | 0,999 / 0,998 | 0,995 / 0,996 |
| mAP50 / mAP50-95 (doğrulama) | 0,994 / 0,936 | 0,995 / 0,743 |
| mAP50 / mAP50-95 (ayrı test bölümü) | ölçülmedi | 0,995 / 0,762 |

**Bu sayılar sahadaki başarıyı göstermez.** Her model, eğitildiği veri setinin kendi bölümlerinde ölçüldü ve bu setlerdeki görüntüler birbirine çok benzer. `best1`, farklı kaynaktan gelen `test/IMG_*` görsellerinde birçok cismi kaçırıyor veya yanlış sınıflandırıyor. Gerçek pist kamerasıyla çekilmiş, etiketli bağımsız bir test seti henüz yok.

### Hız

AMD Ryzen 7 6800HS (GPU yok), `scripts/benchmark.py`, ortalama:

| Model | Canlı Akış | Derin Tarama |
|---|---|---|
| `best1.pt` (640 px) | 266 ms (3,8 FPS) | 1,75 sn |
| `best1_640.onnx` | 315 ms (3,2 FPS) | 1,46 sn |
| `best2.pt` (960 px) | 437 ms (2,3 FPS) | 3,12 sn |

Derin Tarama süresi görüntü boyutuna göre değişir. CPU, projenin 20–30 FPS hedefine yetmez; gerçek zamanlı kullanım için GPU veya daha küçük bir model (`yolo26s` / `yolo26n`) gerekir.

## Geliştirme

| Amaç | Komut |
|---|---|
| Davranış doğrulaması (model gerektirir) | `python scripts/verify.py` |
| Doğruluk: mAP / P / R (etiketli veri) | `python scripts/evaluate.py --models models/best1.pt` |
| Hız ölçümü | `python scripts/benchmark.py` |
| ONNX dışa aktarma | `python scripts/export_onnx.py models/best1.pt --imgsz 640` |
| FOD-A (Pascal VOC) → YOLO dönüşümü | `python src/voc_to_yolo.py` |

Test verisi hazırlama: [docs/TEST_VERISI.md](docs/TEST_VERISI.md). Tek sınıflı modelin Colab eğitimi: [notebooks/FOD_YOLO_Training.ipynb](notebooks/FOD_YOLO_Training.ipynb).

```text
main.py                 Giriş noktası (uvicorn)
src/detector.py         Model yükleme, tam kare ve karolu çıkarım, NMS
src/web/app.py          FastAPI uçları, oynatma iş parçacığı, MJPEG yayını
src/web/static, templates   Operatör paneli (HTML, CSS, JavaScript)
src/risk.py             Sınıf → Türkçe etiket, risk, renk
src/exporter.py         CSV / PDF raporu
src/voc_to_yolo.py      Veri seti dönüştürücü
configs/data.yaml       31 FOD-A sınıfı
scripts/                Doğrulama, değerlendirme, hız ve ONNX araçları
models/                 Ağırlıklar (git dışı) ve eğitim kayıtları
test/                   Örnek görseller (etiketsiz; çoğu eğitim verisinden, doğruluk ölçümüne uygun değil)
```

## Bilinen sınırlar

- Aynı anda tek kaynak işlenir; çoklu kamera desteği yoktur.
- Tespit geçmişi bellekte tutulur ve yeniden başlatınca silinir; saklamak için CSV/PDF indirin.
- Pist sektörü bilgisi yalnızca cismin karedeki yatay konumundan türetilir, gerçek koordinat değildir.
- Tek sınıflı modelde cismin türü bilinmediği için risk her zaman "Orta" görünür.
- Gece, yağmur ve sis koşulları sınanmadı.

## Lisans

Kaynak kod [GNU Affero General Public License v3.0](LICENSE) ile lisanslıdır. Sezgen, kendisi de AGPL-3.0 olan [Ultralytics](https://github.com/ultralytics/ultralytics) kütüphanesini kullanır. Değiştirilmiş bir sürümü ağ üzerinden hizmet olarak sunarsanız kaynak kodunu da kullanıcılarınıza açmanız gerekir.

Veri setleri ve `test/` altındaki örnek görseller kendi lisanslarına tabidir:

| Kaynak | Lisans | Kullanım |
|---|---|---|
| [FOD-A](https://github.com/FOD-UNOmaha/FOD-data) (Munyer, Huang, Huang, Zhong, 2021, [arXiv:2110.03072](https://arxiv.org/abs/2110.03072)) | MIT | `best1` eğitimi, `test/` altındaki numaralı görseller |
| [FOD Runway Dataset v2](https://universe.roboflow.com/jimtesting/fod-runway-dataset) (jimtesting, Roboflow Universe) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | `best2` eğitimi, `test/IMG_*` görselleri |

`test/DSC05397.JPG` dosyasının kaynağı ve lisansı doğrulanamadı; bu iki veri setinin lisansı kapsamında saymayın.

Geliştirici: [Mustafa Yıldız](https://github.com/Mustafayildiiz)
