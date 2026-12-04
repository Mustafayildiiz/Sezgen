"""Doğruluk değerlendirmesi: etiketli bir veri kümesi üzerinde mAP / precision / recall ölçer.

Kullanım:
    # FOD-A (data/yolo, src/voc_to_yolo.py ile üretilir) val bölümü = resmi FOD-A test listesi
    python scripts/evaluate.py --models models/best1.pt models/best2.pt

    # Kendi etiketli görselleriniz (YOLO .txt etiketli):
    #   mytest/images/*.jpg  +  mytest/labels/*.txt   (dosya adları eşleşmeli, sınıf sırası configs/data.yaml ile aynı)
    python scripts/evaluate.py --models models/best1.pt --images mytest/images

Birden çok model verilirse sonunda karşılaştırma tablosu basılır. Sonuçlar reports/eval_*.json dosyasına yazılır.
Not: Ultralytics val için conf=0.001 kullanılır (mAP hesabı için standarttır); uygulamanın çalışma eşiği farklıdır.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402  (ultralytics ile birlikte gelir)

from src.config import CONFIGS_DIR, MODELS_DIR, REPORTS_DIR  # noqa: E402


def build_data_yaml(images_dir: Optional[Path], split: str) -> Path:
    """Ultralytics için mutlak yollu geçici veri yaml'ı üretir."""
    names = yaml.safe_load((CONFIGS_DIR / "data.yaml").read_text(encoding="utf-8"))["names"]
    if images_dir is not None:
        images_dir = images_dir.resolve()
        if not (images_dir.parent / "labels").exists():
            sys.exit(f"{images_dir.parent / 'labels'} bulunamadı: etiketler images/ ile kardeş labels/ klasöründe olmalı.")
        cfg = {"path": str(images_dir.parent), "train": images_dir.name, "val": images_dir.name,
               "test": images_dir.name, "names": names}
    else:
        root = ROOT / "data" / "yolo"
        if not (root / "images" / split).exists():
            sys.exit(
                f"{root / 'images' / split} yok. Önce FOD-A'yı indirip `python src/voc_to_yolo.py` çalıştırın "
                "(bkz. docs/TEST_VERISI.md) veya --images ile kendi görsellerinizi verin."
            )
        cfg = {"path": str(root), "train": "images/train", "val": f"images/{split}",
               "test": f"images/{split}", "names": names}
    out = REPORTS_DIR / "_eval_data.yaml"
    out.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", help="Model yolları (varsayılan: models/ içindeki tüm .pt)")
    ap.add_argument("--images", type=Path, help="Kendi etiketli görsel klasörünüz (yanında labels/ olmalı)")
    ap.add_argument("--split", default="val", help="data/yolo içindeki bölüm (varsayılan: val)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--conf", type=float, default=0.001)
    args = ap.parse_args()

    models = [Path(m) for m in args.models] if args.models else sorted(MODELS_DIR.glob("*.pt"))
    if not models:
        sys.exit("Model bulunamadı.")

    from ultralytics import YOLO

    from src.detector import detect_compute_device

    device, label = detect_compute_device()
    data_yaml = build_data_yaml(args.images, args.split)
    print(f"Cihaz: {label} | Veri: {data_yaml}")

    summary = []
    for m in models:
        print(f"\n=== {m.name} ===")
        res = YOLO(str(m)).val(
            data=str(data_yaml), split="test" if args.images else "val", imgsz=args.imgsz, batch=args.batch,
            conf=args.conf, device=device, plots=False, verbose=False,
            project=str(REPORTS_DIR), name="_val_tmp", exist_ok=True,
        )
        names = res.names
        per_class = {}
        for i, ci in enumerate(res.box.ap_class_index):
            per_class[names[int(ci)]] = {
                "precision": round(float(res.box.p[i]), 4),
                "recall": round(float(res.box.r[i]), 4),
                "map50": round(float(res.box.ap50[i]), 4),
                "map50_95": round(float(res.box.all_ap[i].mean()), 4),
            }
        row = {
            "model": m.name,
            "precision": round(float(res.box.mp), 4),
            "recall": round(float(res.box.mr), 4),
            "map50": round(float(res.box.map50), 4),
            "map50_95": round(float(res.box.map), 4),
            "speed_ms": {k: round(v, 2) for k, v in res.speed.items()},
            "per_class": per_class,
        }
        summary.append(row)
        weakest = sorted(per_class.items(), key=lambda kv: kv[1]["map50_95"])[:5]
        print(f"mAP50={row['map50']:.3f}  mAP50-95={row['map50_95']:.3f}  P={row['precision']:.3f}  R={row['recall']:.3f}")
        print("En zayıf 5 sınıf (mAP50-95): " + ", ".join(f"{k}={v['map50_95']:.2f}" for k, v in weakest))

    print("\n--- Karşılaştırma ---")
    print(f"{'model':20s} {'mAP50':>7s} {'mAP50-95':>9s} {'P':>6s} {'R':>6s} {'ms/görsel':>10s}")
    for r in summary:
        total = sum(r["speed_ms"].values())
        print(f"{r['model']:20s} {r['map50']:7.3f} {r['map50_95']:9.3f} {r['precision']:6.3f} {r['recall']:6.3f} {total:10.1f}")

    out = REPORTS_DIR / f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    data_label = str(args.images) if args.images else f"data/yolo/images/{args.split}"
    out.write_text(
        json.dumps({"data": data_label, "imgsz": args.imgsz, "results": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nRapor: {out}")


if __name__ == "__main__":
    main()
