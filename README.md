<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo/sezgen-dark.svg">
    <img src="assets/logo/sezgen-light.svg" alt="Sezgen" height="72">
  </picture>
</p>

# Sezgen — Havalimanı Pistlerinde Yabancı Cisim (FOD) Tespiti

[![Lisans: MIT](https://img.shields.io/badge/Lisans-MIT-green.svg)](LICENSE)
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
| ![Aydınlık tema: model zemindeki bir pili tespit ediyor](assets/screenshots/light_theme.jpg) | ![Karanlık tema: model zemindeki bir rondelayı tespit ediyor](assets/screenshots/dark_theme.jpg) |

Görsellerdeki model `best2.pt`, örnekler modelin eğitimde görmediği FOD-A fotoğrafları. Grafikler doğrulama setine aittir; neden iyimser oldukları [aşağıda](#model-ve-sonuçlar) açıklanıyor.

## Özellikler

- **Üç giriş türü:** video (`.mp4 .avi .mov .mkv .webm .m4v`), görsel (`.jpg .png .bmp .webp`) ve canlı RTSP / USB kamera.
- **İki tarama modu**
  - *Canlı Akış:* tam kare çıkarımı. Çıkarım yetişemezse ara kareler atlanır, video yavaşlamaz.
  - *Derin Tarama:* tam kare ve %20 örtüşmeli karolar birlikte taranır; küçük cisimler için daha duyarlı, ama belirgin şekilde yavaştır. Görsellerde her zaman bu mod kullanılır.
- **Risk sınıflandırması:** 31 FOD-A sınıfıyla eğitilmiş bir model yüklendiğinde cisimler Türkçe etikete ve Yüksek / Orta / Düşük riske eşlenir. Tek sınıflı modelde risk her zaman "Orta" görünür.
- **Tekilleştirme:** art arda karelerde görülen aynı cisim tek kayıt olur ve en güvenli karesi saklanır. Listeden bir cisme tıklamak videoyu o kareye sarar.
- **Canlı ayar:** güven, çakışma (IoU) ve alarm eşikleri ile çözünürlük (320–1280 px) çalışırken değişir.
- **Model yönetimi:** `.pt` ve `.onnx` modeller arayüzden yüklenir ve seçilir.
- **Rapor ve grafik:** CSV/PDF tespit raporu; aktif modele ait gerçek eğitim eğrileri.

Uygulamada sahte veya simüle veri yoktur. Model yüklü değilse hiçbir kutu çizilmez.

## Hızlı başlangıç

### 1. Model ağırlığını ekleyin

Ağırlıklar depoda **yoktur**. Kendi eğittiğiniz YOLO modelini (`.pt` veya `.onnx`) `models/` klasörüne koyun ya da uygulama açıldıktan sonra **Model Ayarları** panelinden yükleyin. Başlangıçta sırasıyla `models/best.pt` ve `models/best2.pt` aranır; ikisi de yoksa klasördeki ilk model yüklenir.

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

## Model ve sonuçlar

Kullanılan model `best2.pt`: YOLO26m, 960 px, tek sınıf (`FOD`). Cismin türünü söylemez, yalnızca yabancı cisim olup olmadığını bulur. Roboflow FOD Runway Dataset v2 ile eğitildi; 150 epoch planlandı, 132'de erken durdu.

| Ölçüm | Görsel | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| **Bağımsız: ayıklanmış FOD-A** | 1500 | **0,767** | **0,681** | **0,688** | **0,281** |
| Kendi veri setinin test bölümü ⚠️ | 338 | 1,000 | 1,000 | 0,995 | 0,762 |
| Kendi veri setinin doğrulama bölümü ⚠️ | 641 | 0,995 | 0,996 | 0,995 | 0,743 |

**Gerçek başarı için ilk satıra bakın.** ⚠️ işaretli satırlar veri sızıntısı içerir: test bölümündeki 141 fotoğrafın tamamının döndürülmüş veya aynalanmış kopyası, 197 video karesinin de 126'sının neredeyse aynısı eğitim bölümünde bulunuyor. Model bu görüntüleri büyük ölçüde zaten görmüş.

Bağımsız ölçümde eğitim ve doğrulama görsellerine benzeyen FOD-A fotoğrafları ve aynı çekimin komşu kareleri çıkarıldı, kalan 5575 görselden 1500'ü rastgele seçildi. Ölçüm tam kare çıkarımıyla yapıldı (Derin Tarama ayrıca ölçülmedi). Uygulamanın varsayılan eşiğinde (0,44) precision 0,790, recall 0,657: **model cisimlerin yaklaşık üçte birini kaçırıyor.** Etiketleme tarzları farklı olduğu için kutu hassasiyetini ölçen mAP50-95 düşük kalıyor. FOD-A da yakın çekim fotoğraflardan oluşur; gerçek pist kamerasıyla ölçüm henüz yok.

Ölçümü tekrarlamak için: `python scripts/external_eval.py --help`.

### Hız

AMD Ryzen 7 6800HS (GPU yok), `scripts/benchmark.py`, ortalama:

| Model | Canlı Akış | Derin Tarama |
|---|---|---|
| `best2.pt` (960 px) | 437 ms (2,3 FPS) | 3,12 sn |

Derin Tarama süresi görüntü boyutuna göre değişir. CPU, projenin 20–30 FPS hedefine yetmez; gerçek zamanlı kullanım için GPU veya daha küçük bir model (`yolo26s` / `yolo26n`) gerekir.

## Geliştirme

| Amaç | Komut |
|---|---|
| Davranış doğrulaması (model gerektirir) | `python scripts/verify.py` |
| Doğruluk: mAP / P / R (etiketli veri) | `python scripts/evaluate.py --models models/best2.pt` |
| Bağımsız ölçüm: eğitim verisinden ayıklanmış FOD-A | `python scripts/external_eval.py --foda <yol> --reference <yol>` |
| Hız ölçümü | `python scripts/benchmark.py` |
| ONNX dışa aktarma | `python scripts/export_onnx.py models/best2.pt --imgsz 960` |
| FOD-A (Pascal VOC) → YOLO dönüşümü | `python src/voc_to_yolo.py` |

Test verisi hazırlama: [docs/TEST_VERISI.md](docs/TEST_VERISI.md). Colab eğitimi: [notebooks/FOD_YOLO_Training.ipynb](notebooks/FOD_YOLO_Training.ipynb).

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
- Model görmediği ortamlarda cisimlerin önemli bir kısmını kaçırabilir (bkz. [Model ve sonuçlar](#model-ve-sonuçlar)).
- Gece, yağmur ve sis koşulları sınanmadı.

## Lisans

Sezgen'in kaynak kodu [MIT Lisansı](LICENSE) ile sunulur.

Uygulama, AGPL-3.0 lisanslı [Ultralytics](https://github.com/ultralytics/ultralytics) kütüphanesine bağlıdır. MIT lisansı bunu değiştirmez: Sezgen'i Ultralytics ile birlikte dağıtıyor veya ağ üzerinden hizmet olarak sunuyorsanız AGPL-3.0 koşullarına da uymanız ya da Ultralytics'ten ticari lisans almanız gerekir.

Veri setleri ve `test/` altındaki örnek görseller kendi lisanslarına tabidir:

| Kaynak | Lisans | Kullanım |
|---|---|---|
| [FOD-A](https://github.com/FOD-UNOmaha/FOD-data) (Munyer, Huang, Huang, Zhong, 2021, [arXiv:2110.03072](https://arxiv.org/abs/2110.03072)) | MIT | Bağımsız ölçüm, 31 sınıf tanımı, `test/` altındaki numaralı görseller |
| [FOD Runway Dataset v2](https://universe.roboflow.com/jimtesting/fod-runway-dataset) (jimtesting, Roboflow Universe) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Model eğitimi, `test/IMG_*` görselleri |

Logodaki yazı, SIL Open Font License ile dağıtılan [Inter](https://github.com/rsms/inter) yazı tipinden çizildi.

Geliştirici: [Mustafa Yıldız](https://github.com/Mustafayildiiz)
