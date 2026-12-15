"""视频人物编号与指定人脸替换工具。"""

from __future__ import annotations

from typing import Any

__all__ = ["FaceSwapPipeline"]
__version__ = "1.0.0"


def __getattr__(name: str) -> Any:
    """按需加载流水线，避免仅使用命令行帮助时初始化模型依赖。"""

    if name == "FaceSwapPipeline":
        from .pipeline import FaceSwapPipeline

        return FaceSwapPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
