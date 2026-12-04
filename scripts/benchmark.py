"""Hız ölçümü: modelleri standart ve derin tarama modunda test görselleri/videosu üzerinde karşılaştırır.

Kullanım:
    python scripts/benchmark.py                          # models/ içindeki tüm modeller, test/ klasörü
    python scripts/benchmark.py --models models/best1.pt models/best1_640.onnx --runs 3

Çıktı: ms/kare (ortalama, p50, p95) ve FPS. Yalnızca HIZ ölçer; doğruluk için scripts/evaluate.py kullanın.
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR  # noqa: E402
from src.detector import FODDetector  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def load_samples(src: Path, max_images: int, video_frames: int):
    samples = []
    n_img = 0
    for p in sorted(src.iterdir()):
        if p.suffix.lower() in IMG_EXT and n_img < max_images:
            img = cv2.imread(str(p))
            if img is not None:
                samples.append(("img", p.name, img))
                n_img += 1
        elif p.suffix.lower() in VID_EXT:
            cap = cv2.VideoCapture(str(p))
            n = 0
            while n < video_frames:
                ok, fr = cap.read()
                if not ok:
                    break
                if n % 5 == 0:
                    samples.append(("vid", p.name, fr))
                n += 1
            cap.release()
    return samples


def pct(vals, q):
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(round(q * (len(vals) - 1))))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", help="Model yolları (varsayılan: models/ içindekilerin hepsi)")
    ap.add_argument("--source", default=str(ROOT / "test"), help="Görsel/video klasörü")
    ap.add_argument("--runs", type=int, default=2, help="Her örnek için tekrar sayısı")
    ap.add_argument("--max-images", type=int, default=6)
    ap.add_argument("--video-frames", type=int, default=40, help="Videodan okunacak kare sayısı (her 5. kare alınır)")
    args = ap.parse_args()

    models = [Path(m) for m in args.models] if args.models else sorted(
        list(MODELS_DIR.glob("*.pt")) + list(MODELS_DIR.glob("*.onnx"))
    )
    samples = load_samples(Path(args.source), args.max_images, args.video_frames)
    if not models or not samples:
        sys.exit("Model veya örnek bulunamadı.")

    det = FODDetector(model_path=models[0])
    print(f"{len(samples)} örnek, {len(models)} model, cihaz: {det.device_label}")
    print(f"{'model':24s} {'mod':8s} {'imgsz':>5s} {'ort ms':>8s} {'p50':>7s} {'p95':>7s} {'FPS':>6s}")
    for m in models:
        ok, msg = det.load_model(m)
        if not ok:
            print(f"{m.name:24s} yüklenemedi: {msg}")
            continue
        for deep in (False, True):
            det.update_settings(deep_scan=deep)
            times = []
            for _kind, _name, img in samples:
                for _ in range(args.runs):
                    t = time.perf_counter()
                    det.detect_frame(img)
                    times.append((time.perf_counter() - t) * 1000)
            avg = statistics.mean(times)
            print(
                f"{m.name:24s} {'derin' if deep else 'standart':8s} {det.imgsz:5d} "
                f"{avg:8.1f} {pct(times, .5):7.1f} {pct(times, .95):7.1f} {1000 / avg:6.2f}"
            )


if __name__ == "__main__":
    main()
