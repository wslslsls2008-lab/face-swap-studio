"""构建 Face Swap Studio 的 Windows 轻量发行包。"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from datetime import datetime
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = PROJECT_DIR.parent
RELEASE_DIR = WORKSPACE_DIR / "dist"
PACKAGE_FILES = [
    "__init__.py",
    "cli.py",
    "download_models.py",
    "engine.py",
    "identity.py",
    "install.py",
    "pipeline.py",
    "requirements.txt",
    "webapp.py",
]
ROOT_FILES = {
    "run_face_swap.py": WORKSPACE_DIR / "run_face_swap.py",
    "install_face_swap.bat": WORKSPACE_DIR / "install_face_swap.bat",
    "start_face_swap.bat": WORKSPACE_DIR / "start_face_swap.bat",
    "README.md": WORKSPACE_DIR / "README.md",
    "LICENSE": WORKSPACE_DIR / "LICENSE",
}
EXAMPLE_FILES = sorted((PROJECT_DIR / "examples").glob("*.json"))
MODEL_NOTICE = """模型文件未包含在轻量发行包中。

首次安装请运行 install_face_swap.bat，或执行：
python face_swap_studio\\install.py --with-models

程序会下载并校验 InsightFace buffalo_l 与 inswapper_128.onnx。
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_version() -> str:
    source = (PROJECT_DIR / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*"([^"]+)"', source)
    if not match:
        raise ValueError("无法读取版本号")
    return match.group(1)


def build() -> Path:
    version = package_version()
    release_name = f"FaceSwapStudio-v{version}-win64"
    archive_path = RELEASE_DIR / f"{release_name}.zip"
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)

    files: list[tuple[Path, str]] = []
    for name, path in ROOT_FILES.items():
        files.append((path, name))
    for name in PACKAGE_FILES:
        files.append((PROJECT_DIR / name, f"face_swap_studio/{name}"))
    for path in EXAMPLE_FILES:
        files.append((path, f"face_swap_studio/examples/{path.name}"))

    missing = [str(path) for path, _ in files if not path.exists()]
    if missing:
        raise FileNotFoundError("发行包缺少文件：" + "、".join(missing))

    manifest = {
        "name": "Face Swap Studio",
        "version": version,
        "platform": "Windows x64",
        "python": "3.11",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "models_included": False,
        "files": [
            {"path": archive_name, "size": path.stat().st_size, "sha256": sha256(path)}
            for path, archive_name in files
        ],
    }
    manifest_text = json.dumps(manifest, ensure_ascii=False, indent=2)

    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path, archive_name in files:
            archive.write(path, f"{release_name}/{archive_name}")
        archive.writestr(f"{release_name}/RELEASE_MANIFEST.json", manifest_text)
        archive.writestr(f"{release_name}/face_swap_studio/models/README.txt", MODEL_NOTICE)

    with zipfile.ZipFile(archive_path) as archive:
        broken = archive.testzip()
        if broken:
            raise RuntimeError(f"发行包损坏：{broken}")
        names = set(archive.namelist())
        for _, archive_name in files:
            if f"{release_name}/{archive_name}" not in names:
                raise RuntimeError(f"发行包缺少条目：{archive_name}")

    archive_hash = sha256(archive_path)
    archive_path.with_suffix(".zip.sha256").write_text(
        f"{archive_hash}  {archive_path.name}\n", encoding="utf-8"
    )
    print(f"发行包：{archive_path}")
    print(f"SHA256：{archive_hash}")
    print(f"文件数：{len(files) + 2}")
    return archive_path


if __name__ == "__main__":
    build()
