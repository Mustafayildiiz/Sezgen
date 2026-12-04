# Modeli Test Etme Rehberi

Bu rehber, eğittiğin modeli **doğruluk** (mAP/precision/recall) ve **hız** (ms/kare, FPS) açısından nasıl
ölçeceğini anlatır. Dört araç hazırdır:

| Amaç | Komut |
|---|---|
| Doğruluk (etiketli veriyle) | `python scripts/evaluate.py --models models/best1.pt` |
| Bağımsız doğruluk (tek sınıflı model) | `python scripts/external_eval.py --foda <yol> --reference <yol>` |
| Hız (standart / derin tarama) | `python scripts/benchmark.py` |
| CPU için ONNX dönüşümü | `python scripts/export_onnx.py models/best1.pt --imgsz 640` |

## 1. Hangi veri "test verisi" sayılır?

Doğruluk ölçümü için **etiketli** ve **modelin eğitimde görmediği** görüntüler gerekir.

- **FOD-A resmi test listesi.** `src/voc_to_yolo.py`, FOD-A `ImageSets/Main/test.txt` listesini `val` bölümüne yazar.
  FOD-A'yı indirip `dataset/FODPascalVOCFormat-V.2.1/` altına açtıktan sonra:
  ```
  python src/voc_to_yolo.py          # data/yolo/ üretir
  python scripts/evaluate.py --models models/best1.pt   # 31 sınıflı modeller için
  ```
  > Dikkat: Eğitim sırasında en iyi epoch'u (`best.pt`) bu `val` bölümüyle seçtiysen sonuç hafif iyimser olur.
  > Bu, modelleri **birbiriyle karşılaştırmak** için yeterlidir; "gerçek dünyada ne kadar doğru" sorusunu
  > yanıtlamak için aşağıdaki kendi verini kullan.
- **Kendi etiketli görsellerin (en güvenilir yol).** Gerçek kullanım ortamından (kendi pistin, kameran) birkaç yüz
  görüntü topla, etiketle ve şu yapıda koy:
  ```
  mytest/images/a.jpg  b.jpg ...
  mytest/labels/a.txt  b.txt ...     # YOLO formatı: <sınıf_id> <x_merkez> <y_merkez> <genişlik> <yükseklik> (0-1 arası)
  ```
  Sınıf sırası `configs/data.yaml` ile aynı olmalı. Sonra:
  ```
  python scripts/evaluate.py --models models/best1.pt --images mytest/images
  ```
  Etiketleme için LabelImg / CVAT / Roboflow kullanılabilir (YOLO formatında dışa aktar).
- **Elindeki `test/` klasörü.** Burada etiket yok. `IMG_*` dosyaları Roboflow FOD Runway Dataset v2'den; hepsinin döndürülmüş
  veya aynalanmış kopyası `best2`'nin eğitim bölümünde. Numaralı dosyalar FOD-A'dan: `best2` bunları görmedi, ama `000057`
  dışındakiler `best1`'in eğitim bölümünde. Klasör **doğruluk ölçümü için uygun değil**; yalnızca hız ölçümü (`benchmark.py`)
  ve uygulamada görsel kontrol için kullan.

### Veri sızıntısı: Roboflow test bölümüne güvenme

Roboflow setinde aynı fotoğrafın kopyaları (`_90`, `_180`, `_270`, `_lr`, `_tb`) farklı bölümlere dağılmış:

| Bölüm | Eğitimde neredeyse aynısı olan |
|---|---|
| Test, `IMG_*` fotoğrafları | 141 / 141 |
| Test, `frame_*` video kareleri | 126 / 197 |

Not defterindeki denetim bunu önlemedi: `EXCLUDE_LEAKS = False` olduğu için görseller yalnızca raporlandı. Ayrıca kaynak kimliği
döndürme ekini içeriyor ve dHash döndürülmüş kopyayı tanımıyor. `summary.json` içindeki `leakage_excluded: 0`, "sızıntı yok" değil
"hiçbir şey çıkarılmadı" demek. Yeniden eğitimde bölmeyi **kök fotoğrafa** (`IMG_5573`) ve **çekim dizisine** göre yap.

FOD-A da tam bağımsız değil: 8429 doğrulama görselinin 679'u Roboflow eğitim/doğrulama görsellerine benziyor.
`scripts/external_eval.py` bunları ve komşu kareleri çıkarıp kalanla ölçer:

```
python scripts/external_eval.py --foda <FOD-A YOLO kökü> --reference <Roboflow kökü> --model models/best2.pt
```

4 Aralık 2026 sonucu (`best2.pt`, 960 px, 1500 görsel, tohum 42): mAP50 **0,688**, mAP50-95 **0,281**, precision 0,767,
recall 0,681. Uygulamanın 0,44 eşiğinde precision 0,790, recall 0,657.

## 2. Etiketsiz video ile test (nitel)

Etiketin yoksa uygulamada videoyu oynat: yanlış alarm (olmayan yerde kutu) ve kaçırılan nesneleri (görüp
kutulanmayanları) say. `conf` eşiğini değiştirerek dengeyi bul. Bu ölçüm sayısal değildir ama saha davranışını gösterir.
Sayısal sonuç için videodan kareler çıkarıp etiketle (bölüm 1, "kendi etiketli görsellerin").

## 3. Hız: CPU'da gerçekçi beklentiler

AMD Ryzen 7 6800HS, GPU yok (torch CPU sürümü). `scripts/benchmark.py --runs 2` ortalamaları (4 Aralık 2026; `test/` klasöründen
6 görsel ve 8 video karesi):

| Model | Standart | Derin tarama |
|---|---|---|
| `best1.pt` (640 px) | 266 ms/kare (3,8 FPS) | 1753 ms |
| `best1_640.onnx` | 315 ms/kare (3,2 FPS) | 1464 ms |
| `best2.pt` (960 px) | 437 ms/kare (2,3 FPS) | 3122 ms |

Derin tarama süresi karo sayısına, yani görüntü boyutuna bağlıdır.

ONNX'in kazancı tutarlı değil: bu ölçümde derin taramada ~%16 hızlı, tam karede ~%18 yavaş çıktı; önceki bir ölçümde tam
karede ~%12 hızlıydı (231 ms ↔ 264 ms). Asıl darboğaz modelin boyutudur. Gerçek zamanlı akış için seçenekler:

1. **NVIDIA GPU + CUDA'lı torch** (en büyük kazanç, 10–30 kat). Docker için `docker compose --profile gpu up --build -d sezgen-gpu`.
2. **Daha küçük model** (`yolo26s` / `yolo26n`) ile yeniden eğitim — CPU'da 3–5 kat hızlıdır; doğruluğu
   `evaluate.py` ile karşılaştırarak karar ver.
3. **Intel CPU ise OpenVINO** dışa aktarımı (`YOLO(...).export(format="openvino")`) denenebilir.
4. Uygulama video gerçek zamanlı akarken çıkarım yetişemezse **ara kareleri atlar**; video yavaşlamaz, tespit
   daha seyrek karelerde yapılır. Derin Tarama videoda çok yavaştır, yalnızca durağan görsellerde kullan.

## 4. Sonuçları okuma

`evaluate.py` her çalıştırmada `reports/eval_<tarih>.json` yazar (sınıf bazlı P/R/mAP dahil) ve konsolda en zayıf 5 sınıfı
listeler. Zayıf sınıflar için o sınıftan daha çok / daha çeşitli örnek eklemek en etkili iyileştirmedir.
