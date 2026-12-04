"""Sezgen Gerçek YOLO (YOLO26 / Ultralytics) Yabancı Cisim (FOD) Tespit Motoru: tam kare + karolu derin tarama.

Bu modül hiçbir sahte/simülasyon verisi içermez. Yalnızca yüklenen gerçek YOLO (.pt / .onnx)
model ağırlıklarını kullanarak gerçek video ve görsel kareleri üzerinde çıkarım yapar.
"""
import base64
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.config import (
    DEFAULT_ALARM_THRESHOLD,
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    MODEL_PATH,
    MODELS_DIR,
    PREFERRED_MODELS,
)
from src.risk import (
    RISK_COLOR_BGR,
    RISK_YUKSEK,
    risk_of,
    runway_sector_of,
    tr_label_of,
)

_ASCII_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def _safe_cv_text(text: str) -> str:
    """OpenCV Hershey fontlarında bozuk karakter oluşmaması için güvenli etiket metni üretir."""
    return text.translate(_ASCII_MAP)


def encode_crop_base64(
    frame_bgr: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    out_size: Tuple[int, int] = (96, 96),
) -> str:
    """Tespit edilen nesneyi gerçek video karesinden hafif bağlam payıyla kırpar ve base64 JPEG üretir."""
    h, w = frame_bgr.shape[:2]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    pad_x = max(8, int(bw * 0.25))
    pad_y = max(8, int(bh * 0.25))

    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y2 + pad_y)

    crop = frame_bgr[cy1:cy2, cx1:cx2]
    if crop is None or crop.size == 0:
        return ""
    resized = cv2.resize(crop, out_size, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return ""
    return f"data:image/jpeg;base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"


def detect_compute_device() -> Tuple[str, str]:
    """Kullanılabilir hesaplama birimini (CUDA GPU veya CPU) gerçek zamanlı tespit eder."""
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            return "0", f"CUDA GPU ({gpu_name})"
    except Exception:
        pass
    return "cpu", "CPU"


_MODELS_CACHE: Dict[str, Any] = {"ts": 0.0, "items": []}


def list_available_models(force: bool = False) -> List[Dict[str, Any]]:
    """models/ klasöründeki tüm gerçek .pt ve .onnx ağırlık dosyalarını listeler.
    /api/state her yarım saniyede çağrıldığı için sonuç 1.5 sn boyunca önbellekte tutulur."""
    now = time.monotonic()
    if not force and now - _MODELS_CACHE["ts"] < 1.5:
        return _MODELS_CACHE["items"]
    items: List[Dict[str, Any]] = []
    if MODELS_DIR.exists():
        for p in sorted(MODELS_DIR.iterdir()):
            if p.is_file() and p.suffix.lower() in {".pt", ".onnx"}:
                size_mb = round(p.stat().st_size / (1024 * 1024), 2)
                items.append({
                    "name": p.name,
                    "path": str(p),
                    "size_mb": size_mb,
                    "format": p.suffix.lower().lstrip(".").upper(),
                })
    _MODELS_CACHE["ts"] = now
    _MODELS_CACHE["items"] = items
    return items


def pick_default_model(items: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Otomatik yüklenecek modeli seçer: önce PREFERRED_MODELS sırası, yoksa listedeki ilk model."""
    by_name = {m["name"]: m for m in items}
    for name in PREFERRED_MODELS:
        if name in by_name:
            return by_name[name]
    return items[0] if items else None


class FODDetector:
    """Gerçek YOLO (.pt / .onnx) ve karolu (derin tarama) FOD tespit motoru."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        self.model_path: Path = Path(model_path or MODEL_PATH)
        self.conf_threshold: float = DEFAULT_CONF_THRESHOLD
        self.iou_threshold: float = DEFAULT_IOU_THRESHOLD
        self.alarm_threshold: float = DEFAULT_ALARM_THRESHOLD
        self.imgsz: int = 640
        self.deep_scan: bool = False  # False: Canlı Akış, True: Derin Tarama (tam kare + örtüşmeli karolar)
        self.imgsz_locked: bool = False  # Sabit çözünürlüklü ONNX modellerde imgsz değiştirilemez
        # Ultralytics predictor iş parçacığı güvenli değildir: tüm çıkarımlar bu kilitle sıralanır
        self._infer_lock = threading.RLock()
        # Tekil görsel için ham tespit önbelleği: eşik kaydırıcıları yeniden çıkarım gerektirmez
        self._raw_cache_key: Optional[Tuple[Any, ...]] = None
        self._raw_cache: List[Tuple[int, int, int, int, float, int, str]] = []

        self.device_id, self.device_label = detect_compute_device()
        self.model = None
        self.model_loaded: bool = False
        self.model_error: str = ""
        self.class_names: Dict[int, str] = {}
        self.checkpoint_meta: Dict[str, Any] = {}
        self.embedded_train_results: Optional[Dict[str, List[float]]] = None

        # Başlangıçta MODEL_PATH varsa onu, yoksa models/ içindeki tercih edilen modeli yükle
        if self.model_path.exists():
            self.load_model(self.model_path)
        else:
            default = pick_default_model(list_available_models())
            if default:
                self.load_model(Path(default["path"]))

    def load_model(self, target_path: Path) -> Tuple[bool, str]:
        """Belirtilen .pt veya .onnx model dosyasını Ultralytics YOLO ile yükler ve ısıtır."""
        target_path = Path(target_path)

        if not target_path.exists():
            with self._infer_lock:
                self.model_path = target_path
                self.model = None
                self.model_loaded = False
                self.model_error = f"{target_path.name} bulunamadı"
            return False, f"Model dosyası bulunamadı: {target_path.name}"

        try:
            from ultralytics import YOLO

            # Ağır yükleme işlemi kilit DIŞINDA yapılır; çalışan çıkarım yüklemeyi beklemez.
            loaded_model = YOLO(str(target_path), task="detect")

            meta: Dict[str, Any] = {}
            train_results_clean: Optional[Dict[str, List[float]]] = None
            if target_path.suffix.lower() == ".pt":
                # Ultralytics checkpoint'i zaten belleğe okudu: tekrar torch.load yapma
                ckpt = getattr(loaded_model, "ckpt", None)
                meta, train_results_clean = self._inspect_pt_checkpoint(target_path, ckpt)

            raw_names = getattr(loaded_model, "names", None) or {}
            if isinstance(raw_names, list):
                class_names = {i: str(n) for i, n in enumerate(raw_names)}
            elif isinstance(raw_names, dict):
                class_names = {int(k): str(v) for k, v in raw_names.items()}
            else:
                class_names = {}

            new_imgsz = self.imgsz
            locked = False
            trained_imgsz = meta.get("trained_imgsz")
            if isinstance(trained_imgsz, int) and 160 <= trained_imgsz <= 1920:
                new_imgsz = trained_imgsz
            if target_path.suffix.lower() == ".onnx":
                # ONNX sabit çözünürlükte dışa aktarılır: dosya adındaki _<imgsz> ekinden oku (örn. best_640.onnx)
                m = re.search(r"_(\d{3,4})$", target_path.stem)
                new_imgsz = int(m.group(1)) if m else 640
                locked = True

            with self._infer_lock:
                self.model_path = target_path
                self.checkpoint_meta = meta
                self.embedded_train_results = train_results_clean
                self.model = loaded_model
                self.model_loaded = True
                self.model_error = ""
                self.class_names = class_names
                self.imgsz = new_imgsz
                self.imgsz_locked = locked
                self._raw_cache_key = None
                self._raw_cache = []
                self._warmup()

            msg = (
                f"Model yüklendi: {target_path.name} "
                f"({len(self.class_names)} sınıf, imgsz={self.imgsz}, {self.device_label})"
            )
            return True, msg
        except Exception as exc:
            with self._infer_lock:
                self.model_path = target_path
                self.model = None
                self.model_loaded = False
                self.model_error = str(exc)
            return False, f"Model yüklenemedi ({target_path.name}): {exc}"

    def _warmup(self) -> None:
        """İlk gerçek karenin gecikmesini gidermek için boş bir kare ile ısınma çıkarımı yapar."""
        try:
            dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
            self.model.predict(
                source=dummy, imgsz=self.imgsz, device=self.device_id, verbose=False
            )
        except Exception:
            pass

    def _inspect_pt_checkpoint(
        self, pt_path: Path, ckpt: Any = None
    ) -> Tuple[Dict[str, Any], Optional[Dict[str, List[float]]]]:
        """Ultralytics .pt ağırlık dosyasının içindeki gerçek eğitim geçmişini ve parametreleri çıkarır."""
        try:
            if not isinstance(ckpt, dict):
                import torch

                ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
            if not isinstance(ckpt, dict):
                return {}, None

            train_args = ckpt.get("train_args") or {}
            train_metrics = ckpt.get("train_metrics") or {}
            train_results = ckpt.get("train_results")

            raw_imgsz = train_args.get("imgsz")
            if isinstance(raw_imgsz, (list, tuple)) and raw_imgsz:
                raw_imgsz = raw_imgsz[0]

            meta = {
                "arch": str(train_args.get("model", pt_path.name)),
                "epochs": train_args.get("epochs"),
                "trained_imgsz": int(raw_imgsz) if isinstance(raw_imgsz, (int, float)) else None,
                "ultralytics_version": ckpt.get("version", ""),
                "date": ckpt.get("date", ""),
                "best_metrics": {
                    k: round(float(v), 4)
                    for k, v in train_metrics.items()
                    if isinstance(v, (int, float))
                },
            }

            cleaned: Dict[str, List[float]] = {}
            if isinstance(train_results, dict) and train_results:
                for k, vals in train_results.items():
                    if isinstance(vals, (list, tuple, np.ndarray)):
                        cleaned[str(k).strip()] = [float(x) for x in vals]
            return meta, (cleaned or None)
        except Exception:
            return {}, None

    def update_settings(
        self,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        alarm: Optional[float] = None,
        deep_scan: Optional[bool] = None,
        imgsz: Optional[int] = None,
    ) -> None:
        if conf is not None:
            self.conf_threshold = max(0.01, min(0.99, float(conf)))
        if iou is not None:
            self.iou_threshold = max(0.01, min(0.99, float(iou)))
        if alarm is not None:
            self.alarm_threshold = max(0.01, min(0.99, float(alarm)))
        if deep_scan is not None:
            self.deep_scan = bool(deep_scan)
        if imgsz is not None and not self.imgsz_locked and int(imgsz) in {320, 480, 640, 960, 1280}:
            self.imgsz = int(imgsz)

    def get_model_info(self) -> Dict[str, Any]:
        return {
            "loaded": self.model_loaded,
            "model_name": self.model_path.name if self.model_loaded else None,
            "model_path": str(self.model_path) if self.model_loaded else None,
            "error": self.model_error,
            "device": self.device_label,
            "num_classes": len(self.class_names),
            "class_names": list(self.class_names.values()),
            "imgsz": self.imgsz,
            "imgsz_locked": self.imgsz_locked,
            "meta": self.checkpoint_meta,
            "available_models": list_available_models(),
        }

    def detect_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int = 0,
        video_time_str: str = "00:00.0",
        source_name: str = "",
        cache_key: Optional[Any] = None,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]], float]:
        """Gerçek video/görsel karesi üzerinde YOLO / dilimli (derin tarama) tespiti çalıştırır.
        Model yüklü değilse sahte kutu ÜRETMEZ; orijinal kareyi ve boş tespit listesini döndürür.

        cache_key verilirse (tekil görsel analizi) ham tespitler düşük eşikle önbelleğe alınır;
        eşik kaydırıcıları yeniden çıkarım yapmadan anında uygulanır.
        """
        t0 = time.perf_counter()
        if not self.model_loaded or self.model is None:
            elapsed = max(1e-4, time.perf_counter() - t0)
            return frame_bgr, [], round(1.0 / elapsed, 1)

        h, w = frame_bgr.shape[:2]
        now_clock = datetime.now().strftime("%H:%M:%S")
        mode_label = "Derin Tarama" if self.deep_scan else "Canlı Akış"

        with self._infer_lock:
            if not self.model_loaded or self.model is None:
                return frame_bgr, [], 0.0
            raw_boxes = self._raw_boxes(frame_bgr, cache_key)

        # Tüm yöntemlerin ortak son adımı: eşik filtresi + sınıflar arası NMS + kapsama bastırma
        raw_boxes = self.postprocess_boxes(raw_boxes)

        detections: List[Dict[str, Any]] = []
        for x1, y1, x2, y2, conf, cls_id, cls_name in raw_boxes:
            x1, y1 = max(0, int(x1)), max(0, int(y1))
            x2, y2 = min(w, int(x2)), min(h, int(y2))
            if x2 <= x1 or y2 <= y1:
                continue

            tr_name = tr_label_of(cls_name)
            risk = risk_of(cls_name)
            norm_x = ((x1 + x2) / 2.0) / max(1, w)
            sector = runway_sector_of(norm_x)
            is_alarm = conf >= self.alarm_threshold

            detections.append({
                "id": f"{frame_idx}_{x1}_{y1}_{cls_id}",
                "timestamp": now_clock,
                "source_name": source_name,
                "frame_idx": frame_idx,
                "video_time": video_time_str,
                "class_id": cls_id,
                "class_name": cls_name,
                "tr_label": tr_name,
                "confidence": round(float(conf), 4),
                "risk": risk,
                "sector": sector,
                "bbox": [x1, y1, x2, y2],
                "mode": mode_label,
                "model_name": self.model_path.name,
                "is_alarm": is_alarm,
            })

        # Tespit kutularını kare üzerine çiz (tespit yoksa kare kopyalanmaz)
        annotated = frame_bgr.copy() if detections else frame_bgr
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            risk = det["risk"]
            color = RISK_COLOR_BGR.get(risk, (0, 165, 255))
            label_txt = _safe_cv_text(
                f"{det['tr_label']} %{det['confidence'] * 100:.1f} [{risk}]"
            )

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            (tw, th), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 1)
            # Etiket kare dışına taşmasın: sağ kenarda sola, üst kenarda aşağı kaydırılır
            lx = max(0, min(x1, w - tw - 10))
            ly = max(y1, th + 10)
            cv2.rectangle(annotated, (lx, ly - th - 10), (min(w, lx + tw + 10), ly), color, -1)
            cv2.putText(
                annotated,
                label_txt,
                (lx + 5, ly - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.54,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        elapsed = max(1e-4, time.perf_counter() - t0)
        fps = round(1.0 / elapsed, 1)
        return annotated, detections, fps

    def postprocess_boxes(
        self, boxes: List[Tuple[int, int, int, int, float, int, str]]
    ) -> List[Tuple[int, int, int, int, float, int, str]]:
        """Ham kutuları temizler: (1) Conf eşiği, (2) sınıflar arası (agnostic) NMS (IoU eşiği),
        (3) büyük bir kutunun içine gömülü düşük güvenli kutuları bastırma.
        Aynı fiziksel nesne için tek kutu kalmasını sağlar."""
        valid = [b for b in boxes if b[4] >= self.conf_threshold and b[2] > b[0] and b[3] > b[1]]
        if len(valid) <= 1:
            return valid

        order = sorted(range(len(valid)), key=lambda i: valid[i][4], reverse=True)
        kept: List[Tuple[int, int, int, int, float, int, str]] = []
        for i in order:
            x1, y1, x2, y2 = valid[i][:4]
            area = (x2 - x1) * (y2 - y1)
            suppressed = False
            for k in kept:
                kx1, ky1, kx2, ky2 = k[:4]
                iw = min(x2, kx2) - max(x1, kx1)
                ih = min(y2, ky2) - max(y1, ky1)
                if iw <= 0 or ih <= 0:
                    continue
                inter = iw * ih
                karea = (kx2 - kx1) * (ky2 - ky1)
                iou = inter / float(area + karea - inter)
                containment = inter / float(min(area, karea))
                if iou >= self.iou_threshold or containment >= 0.85:
                    suppressed = True
                    break
            if not suppressed:
                kept.append(valid[i])
        return kept

    # Ham tespit önbelleği için taban eşik (yalnızca tekil görsel analizinde kullanılır)
    CACHE_CONF_FLOOR = 0.05

    def _raw_boxes(
        self, frame_bgr: np.ndarray, cache_key: Optional[Any]
    ) -> List[Tuple[int, int, int, int, float, int, str]]:
        """Seçili moda göre ham kutuları üretir; cache_key varsa sonucu önbellekler (çağıran _infer_lock tutar)."""
        if cache_key is None:
            conf = self.conf_threshold
            return self._infer_tiles(frame_bgr, conf) if self.deep_scan else self._infer_standard(frame_bgr, conf)

        key = (cache_key, str(self.model_path), self.imgsz, self.deep_scan)
        if self._raw_cache_key is not None and self._raw_cache_key[0] == key:
            if self._raw_cache_key[1] <= self.conf_threshold:
                return self._raw_cache

        floor = min(self.CACHE_CONF_FLOOR, self.conf_threshold)
        boxes = self._infer_tiles(frame_bgr, floor) if self.deep_scan else self._infer_standard(frame_bgr, floor)
        self._raw_cache_key = (key, floor)
        self._raw_cache = boxes
        return boxes

    def _predict_batch(
        self, images: List[np.ndarray], conf: float
    ) -> List[List[Tuple[int, int, int, int, float, int, str]]]:
        """Görüntü listesini toplu (batch) çıkarımdan geçirir; her görüntü için ham kutu listesi döndürür."""
        # ONNX dışa aktarımları genellikle sabit batch=1'dir; .pt modellerde 8'li gruplar kullanılır
        chunk = 1 if self.model_path.suffix.lower() == ".onnx" else 8
        names_fallback = self.class_names
        out: List[List[Tuple[int, int, int, int, float, int, str]]] = []
        for i in range(0, len(images), chunk):
            results = self.model.predict(
                source=images[i:i + chunk],
                conf=conf,
                iou=self.iou_threshold,
                imgsz=self.imgsz,
                device=self.device_id,
                verbose=False,
            )
            for r in results:
                boxes_out: List[Tuple[int, int, int, int, float, int, str]] = []
                if r.boxes is not None and len(r.boxes) > 0:
                    names = r.names or names_fallback
                    xyxy = r.boxes.xyxy.cpu().numpy()
                    confs = r.boxes.conf.cpu().numpy()
                    clss = r.boxes.cls.cpu().numpy().astype(int)
                    for (x1, y1, x2, y2), cf, cid in zip(xyxy, confs, clss):
                        cid = int(cid)
                        cname = str(names.get(cid, cid)) if isinstance(names, dict) else str(names[cid])
                        boxes_out.append(
                            (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)), float(cf), cid, cname)
                        )
                out.append(boxes_out)
        return out

    def _infer_standard(
        self, frame_bgr: np.ndarray, conf: Optional[float] = None
    ) -> List[Tuple[int, int, int, int, float, int, str]]:
        """Standart tam kare YOLO çıkarımı."""
        c = self.conf_threshold if conf is None else conf
        return self._predict_batch([frame_bgr], c)[0]

    def _tile_origins(self, w: int, h: int) -> Tuple[int, int, List[Tuple[int, int]]]:
        """Kareyi %20 örtüşmeli karolara böler. Büyük karelerde karo boyutu çıkarım çözünürlüğüne (imgsz)
        eşittir: her karo yeniden ölçeklenmeden doğal çözünürlükte taranır. Küçük karelerde (<= 2*imgsz)
        karo, kısa kenarın yarısıdır (en az 320 px): karolar çıkarım boyutuna büyütülür, böylece küçük FOD'lar
        tam kare çıkarımında kaçsa bile yakalanır. Karo sayısı en fazla 48'dir."""
        tile = min(max(256, self.imgsz), max(320, min(w, h) // 2))
        while True:
            tw, th = min(tile, w), min(tile, h)
            step_x = max(1, int(tw * 0.8))
            step_y = max(1, int(th * 0.8))
            xs = list(range(0, max(1, w - tw + 1), step_x))
            ys = list(range(0, max(1, h - th + 1), step_y))
            if xs[-1] + tw < w:
                xs.append(w - tw)
            if ys[-1] + th < h:
                ys.append(h - th)
            if len(xs) * len(ys) <= 48 or tile >= 4096:
                return tw, th, [(x, y) for y in ys for x in xs]
            tile = int(tile * 1.25)

    def _infer_tiles(
        self, frame_bgr: np.ndarray, conf: Optional[float] = None
    ) -> List[Tuple[int, int, int, int, float, int, str]]:
        """Derin tarama: tam kare + örtüşmeli karolar tek toplu (batch) çıkarımla taranır.
        Ham aday kutular döndürülür; birleştirme/NMS postprocess_boxes içinde bir kez yapılır."""
        c = self.conf_threshold if conf is None else conf
        h, w = frame_bgr.shape[:2]
        tw, th, origins = self._tile_origins(w, h)

        images: List[np.ndarray] = [frame_bgr]
        offsets: List[Tuple[int, int]] = [(0, 0)]
        if tw < w or th < h:
            for x0, y0 in origins:
                images.append(frame_bgr[y0:y0 + th, x0:x0 + tw])
                offsets.append((x0, y0))

        candidates: List[Tuple[int, int, int, int, float, int, str]] = []
        for (x0, y0), boxes in zip(offsets, self._predict_batch(images, c)):
            for x1, y1, x2, y2, cf, cid, cname in boxes:
                candidates.append((x1 + x0, y1 + y0, x2 + x0, y2 + y0, cf, cid, cname))
        return candidates
