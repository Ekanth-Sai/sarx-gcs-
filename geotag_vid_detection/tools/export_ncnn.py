"""Export YOLO weights (local .pt or Hugging Face repo) to NCNN format for Raspberry Pi 5."""

import argparse
import shutil
import urllib.request
from pathlib import Path
from typing import Optional
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DEFAULT_WEIGHTS = MODELS_DIR / "visdrone_yolo11n.pt"
DEFAULT_NAME = "visdrone_yolo11n_ncnn_model"


def download_hf_weights(repo_id: str, filename: str, dest_path: Path) -> Path:
    """Download weights from Hugging Face (uses huggingface_hub if installed, else HTTPS)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(repo_id=repo_id, filename=filename)
        shutil.copy2(cached, dest_path)
        print(f"Downloaded {repo_id}/{filename} via huggingface_hub -> {dest_path}")
        return dest_path
    except ImportError:
        url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
        print(f"Downloading {url} -> {dest_path} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "sarx-drone-exporter/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(dest_path, "wb") as out:
            shutil.copyfileobj(resp, out)
        print(f"Downloaded {dest_path.stat().st_size:,} bytes -> {dest_path}")
        return dest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLO .pt weights (local or HF) to NCNN.")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Square input size; positive multiple of 32 (640 for Pi FPS, 1280 for tiny nadir targets)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help="Path to local .pt weights (also used as download target when --hf-repo is set)",
    )
    parser.add_argument(
        "--name",
        type=str,
        default=DEFAULT_NAME,
        help="Output folder name inside geotag_vid_detection/models/",
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=None,
        help="Optional Hugging Face repo_id (e.g. dronefreak/visdrone-yolo11n)",
    )
    parser.add_argument(
        "--hf-filename",
        type=str,
        default="best.pt",
        help="Filename to fetch from --hf-repo (default: best.pt)",
    )
    parser.add_argument(
        "--half",
        action="store_true",
        help="Export FP16 weights (smaller model, faster on ARM NEON if supported)",
    )
    args = parser.parse_args()
    if args.imgsz <= 0 or args.imgsz % 32 != 0:
        parser.error("--imgsz must be a positive multiple of 32")
    return args


def resolve_weights(args: argparse.Namespace) -> Path:
    weights_path: Path = args.weights
    if args.hf_repo:
        if weights_path == DEFAULT_WEIGHTS:
            safe_slug = args.hf_repo.split("/")[-1].replace("-", "_")
            weights_path = MODELS_DIR / f"{safe_slug}.pt"
        if not weights_path.is_file():
            download_hf_weights(args.hf_repo, args.hf_filename, weights_path)
        else:
            print(f"Using already-downloaded weights: {weights_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")
    return weights_path


def main() -> None:
    args = parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = resolve_weights(args)

    model = YOLO(str(weights_path))
    names = getattr(model, "names", None)
    if names:
        print(f"Model classes ({len(names)}): {names}")

    exported_path = model.export(
        format="ncnn",
        imgsz=args.imgsz,
        half=args.half,
        project=str(MODELS_DIR),
        name=args.name,
        exist_ok=True,
    )
    raw_dir = Path(exported_path)
    if not raw_dir.is_absolute() and not raw_dir.is_dir():
        raw_dir = ROOT / raw_dir
    raw_dir = raw_dir.resolve()

    # Ultralytics often ignores project/name for NCNN and writes next to the .pt file
    target_dir = MODELS_DIR / args.name
    if raw_dir.resolve() != target_dir.resolve() and raw_dir.is_dir():
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.move(str(raw_dir), str(target_dir))
        output_dir = target_dir
    else:
        output_dir = raw_dir

    required_files = (output_dir / "model.ncnn.param", output_dir / "model.ncnn.bin")
    missing_files = [path for path in required_files if not path.is_file()]
    if missing_files:
        missing = ", ".join(str(path) for path in missing_files)
        raise FileNotFoundError(f"NCNN export is missing required file(s): {missing}")

    meta_path: Optional[Path] = output_dir / "metadata.yaml"
    print(f"NCNN model exported to: {output_dir} (imgsz={args.imgsz}, half={args.half})")
    for path in (*required_files, meta_path):
        if path is not None and path.is_file():
            print(f"Verified: {path} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
