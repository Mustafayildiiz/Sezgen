"""Bağımsız ölçüm: tek sınıflı FOD modelini, eğitim verisinden ayıklanmış FOD-A görsellerinde ölçer.

Roboflow FOD Runway Dataset v2'nin test bölümü güvenilir değildir: aynı fotoğrafın döndürülmüş/aynalanmış
kopyaları ve ardışık video kareleri eğitim bölümünde de vardır. FOD-A'nın bir kısmı da bu sette geçer.
Bu betik FOD-A doğrulama görsellerinden şunları çıkarır:
  1. Eğitim/doğrulama görsellerinden birine benzerliği --sim eşiğini aşanlar (8 döndürme/aynalama denenir)
  2. Bunların dosya numarasına göre ±--gap komşuları (aynı çekim dizisi)
Kalandan sabit tohumla --limit görsel seçilir ve tüm sınıflar tek "FOD" sınıfına indirilir.

Kullanım:
    python scripts/external_eval.py --foda <FOD-A YOLO kökü> --reference <Roboflow kökü> --model models/best2.pt

    <FOD-A YOLO kökü>: src/voc_to_yolo.py çıktısı (images/val, labels/val)
    <Roboflow kökü>  : train/images ve valid/images klasörlerini içeren veri seti
"""
import argparse
import json
import random
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402  (ultralytics ile birlikte gelir)

from src.config import DEFAULT_CONF_THRESHOLD, REPORTS_DIR  # noqa: E402

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def feature(path: Path) -> np.ndarray:
    """Zemin dokusunu ve cismi koruyan, ışık farkını atan 64x64 yüksek geçiren öznitelik."""
    g = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    g = cv2.resize(g, (192, 192), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (0, 0), 1.5) - cv2.GaussianBlur(g, (0, 0), 8)
    return cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA)


def normalize(a: np.ndarray) -> np.ndarray:
    a = a.reshape(len(a), -1)
    a = a - a.mean(1, keepdims=True)
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)


def max_similarity(paths: list, ref: np.ndarray, batch: int = 1000) -> np.ndarray:
    """Her görselin referans kümesindeki en benzer görselle korelasyonu (8 döndürme/aynalama üzerinden)."""
    best = np.full(len(paths), -1.0)
    for i in range(0, len(paths), batch):
        a = np.stack([feature(p) for p in paths[i:i + batch]])
        for k in range(4):
            for flip in (False, True):
                b = np.rot90(a, k, (1, 2))
                b = b[:, :, ::-1] if flip else b
                best[i:i + batch] = np.maximum(best[i:i + batch], (normalize(b.copy()) @ ref.T).max(1))
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--foda", type=Path, required=True, help="FOD-A YOLO kökü (images/val, labels/val)")
    ap.add_argument("--reference", type=Path, required=True, help="Modelin eğitildiği veri seti (train/, valid/)")
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "best2.pt")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--sim", type=float, default=0.5)
    ap.add_argument("--gap", type=int, default=100)
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from ultralytics import YOLO

    from src.detector import detect_compute_device

    model = YOLO(str(args.model))
    if len(model.names) != 1:
        sys.exit(f"{args.model.name} {len(model.names)} sınıflı; bu betik tek sınıflı modeller içindir.")

    images = sorted(p for p in (args.foda / "images" / "val").iterdir() if p.suffix.lower() in IMG_EXT)
    ref_paths = [p for s in ("train", "valid") for p in sorted((args.reference / s / "images").iterdir())
                 if p.suffix.lower() in IMG_EXT]
    print(f"{len(images)} FOD-A görseli, {len(ref_paths)} referans görsel karşılaştırılıyor...")
    sim = max_similarity(images, normalize(np.stack([feature(p) for p in ref_paths])))

    ids = np.array([int(p.stem) for p in images])
    hit_ids = ids[sim > args.sim]
    near = np.array([bool(len(hit_ids)) and np.abs(hit_ids - i).min() <= args.gap for i in ids])
    clean = [p for p, n in zip(images, near) if not n]
    chosen = sorted(random.Random(args.seed).sample(clean, min(args.limit, len(clean))))
    print(f"Benzer: {len(hit_ids)} | komşularıyla çıkarılan: {int(near.sum())} | temiz: {len(clean)} | ölçülen: {len(chosen)}")

    tmp = REPORTS_DIR / "_external"
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "images").mkdir(parents=True)
    (tmp / "labels").mkdir()
    for p in chosen:
        shutil.copyfile(p, tmp / "images" / p.name)
        rows = (args.foda / "labels" / "val" / f"{p.stem}.txt").read_text().split("\n")
        (tmp / "labels" / f"{p.stem}.txt").write_text(
            "\n".join("0 " + r.split(maxsplit=1)[1] for r in rows if r.strip()))
    data = tmp / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(tmp), "train": "images", "val": "images",
                                    "names": {0: next(iter(model.names.values()))}}), encoding="utf-8")

    device, label = detect_compute_device()
    res = model.val(data=str(data), split="val", imgsz=args.imgsz, batch=args.batch, conf=0.001, device=device,
                    plots=False, verbose=False, project=str(REPORTS_DIR), name="_val_tmp", exist_ok=True)
    at = int(round(DEFAULT_CONF_THRESHOLD * (res.box.p_curve.shape[1] - 1)))  # eğriler 0-1 güven ekseninde
    out = {
        "model": args.model.name, "device": label, "imgsz": args.imgsz,
        "rule": {"sim": args.sim, "gap": args.gap, "limit": args.limit, "seed": args.seed},
        "counts": {"foda_val": len(images), "similar": int(len(hit_ids)), "excluded": int(near.sum()),
                   "clean": len(clean), "evaluated": len(chosen)},
        "map50": round(float(res.box.map50), 4), "map50_95": round(float(res.box.map), 4),
        "best_f1": {"precision": round(float(res.box.mp), 4), "recall": round(float(res.box.mr), 4)},
        f"conf_{DEFAULT_CONF_THRESHOLD}": {"precision": round(float(res.box.p_curve[0][at]), 4),
                                           "recall": round(float(res.box.r_curve[0][at]), 4)},
    }
    dst = REPORTS_DIR / f"external_{datetime.now():%Y%m%d_%H%M%S}.json"
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"\nRapor: {dst}")


if __name__ == "__main__":
    main()
