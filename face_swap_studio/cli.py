"""换脸程序命令行入口。"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from .download_models import DEFAULT_MODEL_DIR, ensure_models

if TYPE_CHECKING:
    from .pipeline import FaceSwapPipeline

CONSENT_TEXT = "请仅处理你本人或已获得明确授权的人物素材，不得用于冒充、欺诈或侵犯他人权益。"


def normalize_person_id(value: str) -> str:
    value = str(value).strip()
    match = re.search(r"\d+", value)
    if not match:
        raise ValueError(f"无法识别人物编号：{value}")
    return f"person_{int(match.group())}"


def load_mapping(path: str | Path) -> dict[str, str]:
    mapping_path = Path(path).expanduser().resolve()
    raw = json.loads(mapping_path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("映射 JSON 必须是对象，例如 {\"person_1\": \"D:/faces/a.jpg\"}")
    mapping: dict[str, str] = {}
    for key, value in raw.items():
        if value in (None, ""):
            continue
        image_path = Path(str(value)).expanduser()
        if not image_path.is_absolute():
            image_path = mapping_path.parent / image_path
        mapping[normalize_person_id(key)] = str(image_path.resolve())
    return mapping


def print_progress(stage: str, current: int, total: int, message: str) -> None:
    total = max(total, 1)
    percent = min(100, int(current * 100 / total))
    print(f"\r[{stage}] {percent:3d}% {message}", end="", flush=True)
    if current >= total:
        print()


def build_pipeline(args: argparse.Namespace) -> FaceSwapPipeline:
    from .pipeline import FaceSwapPipeline

    return FaceSwapPipeline(
        model_dir=args.model_dir,
        use_gpu=not args.cpu,
        match_threshold=args.match_threshold,
        merge_threshold=args.merge_threshold,
        swap_threshold=args.swap_threshold,
        enhance=not args.basic,
        temporal_weight=args.temporal_weight,
        max_swap_failures=args.max_swap_failures,
    )


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="InsightFace 模型目录")
    parser.add_argument("--cpu", action="store_true", help="强制使用 CPU")
    parser.add_argument("--match-threshold", type=float, default=0.38, help="分析阶段身份匹配阈值")
    parser.add_argument("--merge-threshold", type=float, default=0.44, help="同一人碎片合并阈值")
    parser.add_argument("--swap-threshold", type=float, default=0.34, help="换脸阶段身份匹配阈值")
    parser.add_argument("--basic", action="store_true", help="关闭自然度增强，使用原始换脸结果")
    parser.add_argument("--temporal-weight", type=float, default=0.18, help="跨帧防抖权重，0 为关闭")
    parser.add_argument("--max-swap-failures", type=int, default=3, help="连续换脸失败多少次后停用该人物")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="视频人物编号与指定人脸替换")
    parser.add_argument("--consent", action="store_true", help=CONSENT_TEXT)
    subparsers = parser.add_subparsers(dest="command", required=True)

    download_parser = subparsers.add_parser("download", help="下载所需模型")
    download_parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)

    analyze_parser = subparsers.add_parser("analyze", help="识别视频中的人物并编号")
    analyze_parser.add_argument("video", type=Path)
    analyze_parser.add_argument("-o", "--output-dir", type=Path, required=True)
    analyze_parser.add_argument("--stride", type=int, default=0, help="每隔多少帧分析一次；0 为自动")
    analyze_parser.add_argument("--max-samples", type=int, default=240)
    add_model_arguments(analyze_parser)

    preview_parser = subparsers.add_parser("preview", help="预览某一帧的换脸效果")
    preview_parser.add_argument("video", type=Path)
    preview_parser.add_argument("--analysis", type=Path, required=True)
    preview_parser.add_argument("--map", dest="mapping", type=Path, required=True)
    preview_parser.add_argument("--time", type=float, required=True, help="预览时间点，单位秒")
    preview_parser.add_argument("-o", "--output", type=Path, required=True)
    add_model_arguments(preview_parser)

    swap_parser = subparsers.add_parser("swap", help="替换整段视频中的指定人物")
    swap_parser.add_argument("video", type=Path)
    swap_parser.add_argument("--analysis", type=Path, required=True)
    swap_parser.add_argument("--map", dest="mapping", type=Path, required=True)
    swap_parser.add_argument("-o", "--output", type=Path, required=True)
    swap_parser.add_argument("--crf", type=int, default=18)
    swap_parser.add_argument("--preset", default="medium", choices=["ultrafast", "fast", "medium", "slow"])
    add_model_arguments(swap_parser)

    sheet_parser = subparsers.add_parser("sheet", help="输出识别人物与替换形象对照图")
    sheet_parser.add_argument("analysis", type=Path)
    sheet_parser.add_argument("--map", dest="mapping", type=Path, required=True)
    sheet_parser.add_argument("-o", "--output", type=Path, required=True)
    sheet_parser.add_argument("--columns", type=int, default=2)
    add_model_arguments(sheet_parser)

    batch_parser = subparsers.add_parser("batch", help="批量换脸，支持任务级断点续跑")
    batch_parser.add_argument("jobs", type=Path, help="批量任务 JSON 文件")
    batch_parser.add_argument("--report", type=Path, required=True, help="批量任务报告路径")
    batch_parser.add_argument("--no-resume", action="store_true", help="忽略已完成标记，强制重跑")
    add_model_arguments(batch_parser)

    web_parser = subparsers.add_parser("web", help="启动本地网页界面")
    web_parser.add_argument("--host", default="127.0.0.1")
    web_parser.add_argument("--port", type=int, default=7861)
    web_parser.add_argument("--share", action="store_true", help="创建 Gradio 公共链接")
    add_model_arguments(web_parser)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    print(CONSENT_TEXT)
    try:
        if args.command == "download":
            ensure_models(args.model_dir)
            return 0
        if args.command == "web":
            from .webapp import launch

            launch(
                host=args.host,
                port=args.port,
                share=args.share,
                model_dir=args.model_dir,
                use_gpu=not args.cpu,
                match_threshold=args.match_threshold,
                merge_threshold=args.merge_threshold,
                swap_threshold=args.swap_threshold,
                enhance=not args.basic,
                temporal_weight=args.temporal_weight,
                max_swap_failures=args.max_swap_failures,
            )
            return 0

        pipeline = build_pipeline(args)
        if args.command == "analyze":
            result = pipeline.analyze(
                args.video,
                args.output_dir,
                analysis_stride=args.stride,
                max_samples=args.max_samples,
                progress=print_progress,
            )
            print(f"\n人物分析结果：{result['identity_file']}")
            print(f"人物总览：{result['contact_sheet']}")
            for person in result["persons"]:
                print(f"  {person['id']}（{person['label']}）：{person['face_count']} 次，{person['first_seen']}s ~ {person['last_seen']}s")
            return 0

        if args.command == "sheet":
            mapping = load_mapping(args.mapping)
            result = pipeline.render_mapping_sheet(args.analysis, mapping, args.output, columns=args.columns)
            print(f"\n人物/替换形象对照图：{result['sheet']}")
            print(f"对照报告：{result['report']}")
            return 0

        if args.command == "batch":
            jobs = json.loads(args.jobs.read_text(encoding="utf-8-sig"))
            if not isinstance(jobs, list):
                raise ValueError("批量任务 JSON 必须是数组")
            report = pipeline.batch_swap(
                jobs,
                args.report,
                resume=not args.no_resume,
                progress=print_progress,
            )
            print(
                f"\n批量任务完成：{report['completed']} 成功，{report['skipped']} 跳过，"
                f"{report['failed']} 失败；报告：{args.report}"
            )
            return 0 if report["failed"] == 0 else 2

        mapping = load_mapping(args.mapping)
        if args.command == "preview":
            result = pipeline.preview(args.video, args.analysis, mapping, args.time, args.output)
            print(f"\n预览图：{result['output']}；实际替换：{result['swapped']}；失败回退：{result['failed']}；自然度增强：{result['enhanced']}")
            print(f"人物/替换形象对照图：{result['mapping_sheet']}")
            return 0

        if args.command == "swap":
            result = pipeline.swap_video(
                args.video,
                args.analysis,
                mapping,
                args.output,
                crf=args.crf,
                preset=args.preset,
                progress=print_progress,
            )
            print(f"\n成片：{result['output']}；耗时：{result['elapsed_seconds']} 秒；设备：{result['provider']}；自然度增强：{result['enhanced']}")
            print(f"跨帧防抖：{result['temporal_weight']}；失败换脸：{result['failed_swaps']}；回退帧：{result['fallback_frames']}")
            print(f"人物/替换形象对照图：{result['mapping_sheet']}")
            return 0
    except KeyboardInterrupt:
        print("\n已取消", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\n执行失败：{exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
