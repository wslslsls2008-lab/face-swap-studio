"""下载 InsightFace 人脸分析与 INSwapper 换脸模型。"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

import requests

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = PROJECT_DIR / "models"
BUFFALO_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
SWAPPER_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/inswapper_128.onnx"
EXPECTED_FILES = {
    BUFFALO_URL: (288621354, "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"),
    SWAPPER_URL: (554253681, "e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af"),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_file(path: Path, url: str) -> bool:
    expected_size, expected_hash = EXPECTED_FILES[url]
    return path.exists() and path.stat().st_size == expected_size and _sha256(path) == expected_hash


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    if _valid_file(destination, url):
        print(f"已存在且校验通过，跳过：{destination}")
        return
    if destination.exists():
        destination.unlink()

    print(f"下载：{url}")
    with requests.get(url, stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        written = 0
        with temporary.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                written += len(chunk)
                if total:
                    percent = written * 100 // total
                    print(f"\r{percent:3d}%  {written / 1024 / 1024:.1f}/{total / 1024 / 1024:.1f} MB", end="", flush=True)
    temporary.replace(destination)
    print()
    if not _valid_file(destination, url):
        raise RuntimeError(f"模型文件校验失败：{destination}")


def ensure_models(model_dir: Path = DEFAULT_MODEL_DIR) -> Path:
    model_dir = model_dir.expanduser().resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    buffalo_dir = model_dir / "buffalo_l"
    swapper_file = model_dir / "inswapper_128.onnx"

    if not (buffalo_dir / "det_10g.onnx").exists():
        archive = model_dir / "buffalo_l.zip"
        _download(BUFFALO_URL, archive)
        extract_dir = model_dir / "_buffalo_extract"
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(extract_dir)
        candidates = list(extract_dir.rglob("det_10g.onnx"))
        if not candidates:
            raise RuntimeError("buffalo_l 模型包中未找到 det_10g.onnx")
        source_dir = candidates[0].parent
        buffalo_dir.mkdir(parents=True, exist_ok=True)
        for item in source_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, buffalo_dir / item.name)
        shutil.rmtree(extract_dir)

    _download(SWAPPER_URL, swapper_file)

    required = [buffalo_dir / "det_10g.onnx", buffalo_dir / "w600k_r50.onnx", swapper_file]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise RuntimeError("模型仍不完整：" + "、".join(missing))
    print(f"模型已就绪：{model_dir}")
    return model_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="下载换脸程序所需模型")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()
    try:
        ensure_models(args.model_dir)
    except Exception as exc:
        print(f"下载失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
