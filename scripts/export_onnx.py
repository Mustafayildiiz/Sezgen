"""PyTorch (.pt) modelini CPU çıkarımı için ONNX biçimine dönüştürür.

Kullanım:
    python scripts/export_onnx.py                       # models/ içindeki ilk .pt
    python scripts/export_onnx.py models/best1.pt --imgsz 640

Çıktı dosyası "<model>_<imgsz>.onnx" adıyla models/ klasörüne yazılır (örn. best1_640.onnx).
Dosya adındaki _<imgsz> eki Sezgen tarafından okunur; ONNX modeller sabit çözünürlükte çalışır.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", help=".pt model yolu (varsayılan: models/ içindeki ilk .pt)")
    ap.add_argument("--imgsz", type=int, default=640, help="Sabit çıkarım çözünürlüğü (varsayılan 640)")
    args = ap.parse_args()

    if args.model:
        src = Path(args.model)
    else:
        pts = sorted(MODELS_DIR.glob("*.pt"))
        if not pts:
            sys.exit("models/ içinde .pt dosyası yok.")
        src = pts[0]
    if not src.exists():
        sys.exit(f"Model bulunamadı: {src}")

    from ultralytics import YOLO

    print(f"Dışa aktarılıyor: {src} (imgsz={args.imgsz}) ...")
    exported = Path(YOLO(str(src)).export(format="onnx", imgsz=args.imgsz, simplify=True, dynamic=False))
    dst = MODELS_DIR / f"{src.stem}_{args.imgsz}.onnx"
    if exported.resolve() != dst.resolve():
        dst.write_bytes(exported.read_bytes())
        exported.unlink(missing_ok=True)
    print(f"Hazır: {dst}  ({dst.stat().st_size / 1e6:.1f} MB)")
    print("Arayüzde Model Ayarları'ndan bu dosyayı seçin (CPU'daki hız farkını scripts/benchmark.py ile ölçün).")


if __name__ == "__main__":
    main()
