import shutil
import torch
from itertools import product
from pathlib import Path
from ultralytics import YOLO

assert torch.cuda.is_available(), "CUDA not available — GPU will not be used!"
print(f"Using GPU: {torch.cuda.get_device_name(0)}")

ROOT = Path(__file__).parent.parent

# ── Experiment grid ────────────────────────────────────────────────────────────
MODELS  = ['yolov8n', 'yolov8s', 'yolo11n', 'yolo11s']
EPOCHS  = [25, 50]
IMGSZ   = [640]
BATCH   = [8, 16]
LR0     = [0.001, 0.01] #doesn't matter much, but let's include it for completeness
# ──────────────────────────────────────────────────────────────────────────────


def run_name(model, epochs, imgsz, batch, lr0):
    lr_tag = f"lr{str(lr0).lstrip('0')}"          # 0.001 → lr.001
    return f"{model}_ep{epochs}_imgsz{imgsz}_bs{batch}_{lr_tag}"


experiments = list(product(MODELS, EPOCHS, IMGSZ, BATCH, LR0))
print(f"\nTotal experiments: {len(experiments)}\n")

summary = []

for idx, (model_name, epochs, imgsz, batch, lr0) in enumerate(experiments, 1):
    name    = run_name(model_name, epochs, imgsz, batch, lr0)
    out_dir = ROOT / 'runs' / 'detect' / name

    print(f"\n{'=' * 64}")
    print(f"[{idx}/{len(experiments)}]  {name}")
    print(f"{'=' * 64}")

    if out_dir.exists():
        shutil.rmtree(out_dir)

    weights_path = ROOT / f'{model_name}.pt'
    model = YOLO(str(weights_path))

    try:
        result = model.train(
            data=str(ROOT / 'data/raw/data.yaml'),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            lr0=lr0,
            device=0,
            project=str(ROOT / 'runs/detect'),
            name=name,
            exist_ok=True,
        )

        rd      = result.results_dict if hasattr(result, 'results_dict') else {}
        map50   = rd.get('metrics/mAP50(B)')
        map5095 = rd.get('metrics/mAP50-95(B)')

    except Exception as exc:
        print(f"  ERROR: {exc}")
        map50 = map5095 = None

    summary.append(dict(
        name=name, model=model_name, epochs=epochs,
        imgsz=imgsz, batch=batch, lr0=lr0,
        mAP50=map50, mAP50_95=map5095,
    ))

    m50_s   = f"{map50:.4f}"   if map50   is not None else "FAILED"
    m5095_s = f"{map5095:.4f}" if map5095 is not None else "FAILED"
    print(f"  mAP50={m50_s}  mAP50-95={m5095_s}")


# ── Summary table ──────────────────────────────────────────────────────────────
print(f"\n\n{'=' * 80}")
print("EXPERIMENT SUMMARY  (sorted by mAP50 desc)")
print(f"{'=' * 80}")
print(f"{'Run name':<52} {'mAP50':>8} {'mAP50-95':>10}")
print('-' * 72)

for r in sorted(summary, key=lambda x: x['mAP50'] or 0, reverse=True):
    print(f"{r['name']:<52} {r['mAP50'] or 'FAILED':>8} {r['mAP50_95'] or 'FAILED':>10}")
