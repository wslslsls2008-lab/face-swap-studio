"""在 Windows 上按正确顺序安装换脸程序依赖。"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent


def run_pip(arguments: list[str], check: bool = True) -> None:
    command = [sys.executable, "-m", "pip", *arguments]
    print(" ".join(command))
    subprocess.run(command, check=check)


def main() -> int:
    parser = argparse.ArgumentParser(description="安装视频换脸程序依赖")
    parser.add_argument("--cpu", action="store_true", help="安装 CPU 版 ONNX Runtime")
    parser.add_argument("--with-models", action="store_true", help="安装完成后下载模型")
    parser.add_argument("--index-url", default="https://pypi.tuna.tsinghua.edu.cn/simple")
    args = parser.parse_args()

    run_pip(["uninstall", "-y", "onnxruntime", "onnxruntime-gpu"], check=False)
    runtime = "onnxruntime==1.22.0" if args.cpu else "onnxruntime-gpu==1.22.0"
    run_pip(["install", "--index-url", args.index_url, runtime])
    run_pip(["install", "--index-url", args.index_url, "--no-deps", "insightface==2.1"])
    run_pip(["install", "--index-url", args.index_url, "-r", str(PROJECT_DIR / "requirements.txt")])

    if args.with_models:
        if __package__:
            from .download_models import ensure_models
        else:
            sys.path.insert(0, str(PROJECT_DIR.parent))
            from face_swap_studio.download_models import ensure_models

        ensure_models(PROJECT_DIR / "models")
    print("安装完成。可运行：python run_face_swap.py web")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
