"""Gradio 本地网页界面。"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from .cli import CONSENT_TEXT
from .download_models import DEFAULT_MODEL_DIR
from .pipeline import FaceSwapPipeline

PROJECT_DIR = Path(__file__).resolve().parent
RUNS_DIR = PROJECT_DIR / "runs"
MAX_UI_PERSONS = 16


def upload_path(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return value.get("path") or value.get("name")
    return getattr(value, "name", None)


def create_demo(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    use_gpu: bool = True,
    match_threshold: float = 0.38,
    merge_threshold: float = 0.44,
    swap_threshold: float = 0.34,
    enhance: bool = True,
    temporal_weight: float = 0.18,
    max_swap_failures: int = 3,
) -> gr.Blocks:
    @lru_cache(maxsize=1)
    def get_pipeline() -> FaceSwapPipeline:
        return FaceSwapPipeline(
            model_dir=model_dir,
            use_gpu=use_gpu,
            match_threshold=match_threshold,
            merge_threshold=merge_threshold,
            swap_threshold=swap_threshold,
            enhance=enhance,
            temporal_weight=temporal_weight,
            max_swap_failures=max_swap_failures,
        )

    def new_run_dir() -> Path:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        return RUNS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    def materialize_mapping(metadata: dict, run_dir: str, image_values: list[Any]) -> dict[str, str]:
        if not metadata or not metadata.get("persons"):
            raise gr.Error("请先分析视频并识别出人物")
        source_dir = Path(run_dir) / "sources"
        source_dir.mkdir(parents=True, exist_ok=True)
        mapping: dict[str, str] = {}
        for person, value in zip(metadata["persons"][:MAX_UI_PERSONS], image_values):
            source = upload_path(value)
            if not source:
                continue
            source_path = Path(source)
            if not source_path.exists():
                raise gr.Error(f"替换脸图片不存在：{source_path}")
            target = source_dir / f"{person['id']}{source_path.suffix.lower() or '.jpg'}"
            if source_path.resolve() != target.resolve():
                shutil.copy2(source_path, target)
            mapping[person["id"]] = str(target.resolve())
        if not mapping:
            raise gr.Error("请至少为一个人物上传替换脸图片")
        mapping_file = Path(run_dir) / "mapping.json"
        mapping_file.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
        return mapping

    with gr.Blocks(title="视频人物编号换脸工作台", analytics_enabled=False) as demo:
        gr.Markdown(
            """
# 视频人物编号换脸工作台

1. 上传视频，自动识别人物并稳定编号为人物 1、人物 2……
2. 在对应编号后上传替换脸照片，支持多人分别替换。
3. 先预览单帧，再导出整段视频；导出时尽量保留原声。

**默认开启自然度增强**：自动匹配目标画面的肤色与光照，并柔化脸部边缘。参考脸越清晰、越接近真实照片，效果越自然。

**跨帧防抖默认开启**：减少快速运动时的脸部闪烁；换脸失败会自动保留原画面，并输出“识别人物 / 替换形象”对照图。

**请仅处理已获授权的素材。** 建议使用正面、清晰、无严重遮挡的人脸照片。
            """
        )
        consent = gr.Checkbox(label=CONSENT_TEXT, value=False)
        state_metadata = gr.State(None)
        state_run_dir = gr.State(None)

        with gr.Row():
            with gr.Column(scale=2):
                video_input = gr.Video(label="输入视频", sources=["upload"])
                stride = gr.Number(label="分析间隔（0=自动；数值越大越快）", value=0, precision=0)
                analyze_button = gr.Button("第一步：识别人物并编号", variant="primary")
            with gr.Column(scale=3):
                analysis_status = gr.Markdown("等待分析视频……")
                contact_sheet = gr.Image(label="人物编号总览", type="filepath", height=360)

        person_gallery = gr.Gallery(label="识别到的人物（按编号）", columns=4, height="auto")
        identity_rows: list[gr.Row] = []
        identity_labels: list[gr.Markdown] = []
        identity_images: list[gr.Image] = []
        with gr.Accordion("第二步：为对应人物上传替换脸", open=False):
            gr.Markdown("编号与上方人物总览一致。未上传照片的人物会保持原样。")
            for _ in range(MAX_UI_PERSONS):
                with gr.Row(visible=False) as row:
                    with gr.Column(scale=1):
                        label = gr.Markdown("")
                    with gr.Column(scale=3):
                        image = gr.Image(label="替换脸照片", type="filepath", sources=["upload"], height=150)
                identity_rows.append(row)
                identity_labels.append(label)
                identity_images.append(image)

        with gr.Row():
            preview_time = gr.Number(label="预览时间点（秒）", value=0.0, precision=2)
            enhance_face = gr.Checkbox(label="自然度增强（肤色/光照匹配、柔化边缘）", value=enhance)
            temporal_enabled = gr.Checkbox(label="跨帧防抖（减少闪烁）", value=temporal_weight > 0)
            preview_button = gr.Button("第三步：预览单帧", variant="secondary")
        preview_status = gr.Markdown("")
        preview_image = gr.Image(label="换脸预览", type="filepath")
        mapping_sheet_image = gr.Image(label="识别人物 / 替换形象对照", type="filepath")

        with gr.Row():
            preset = gr.Dropdown(["fast", "medium", "slow"], value="medium", label="导出速度/质量")
            swap_button = gr.Button("第四步：导出完整视频", variant="primary")
        swap_status = gr.Markdown("")
        output_video = gr.Video(label="换脸成片")

        def analyze_video(video: Any, analysis_stride: float, agreed: bool, progress: gr.Progress = gr.Progress()):
            if not agreed:
                raise gr.Error("请先确认素材使用授权")
            source = upload_path(video)
            if not source:
                raise gr.Error("请先上传视频")
            run_dir = new_run_dir()
            try:
                progress(0.0, desc="正在加载人脸模型……")
                result = get_pipeline().analyze(
                    source,
                    run_dir,
                    analysis_stride=int(analysis_stride or 0),
                    progress=lambda stage, current, total, message: progress(current / max(total, 1), desc=message),
                )
            except Exception as exc:
                raise gr.Error(str(exc)) from exc
            gallery = [(person["thumbnail"], f"{person['label']} / {person['id']}") for person in result["persons"]]
            summary = [
                f"识别完成：共 **{len(result['persons'])}** 个人物，设备：**{get_pipeline().engine.provider_name}**。",
                f"分析结果：`{result['identity_file']}`",
            ]
            if len(result["persons"]) > MAX_UI_PERSONS:
                summary.append(f"当前界面支持配置前 {MAX_UI_PERSONS} 人，更多人物请使用命令行。")
            updates: list[Any] = []
            for index in range(MAX_UI_PERSONS):
                visible = index < len(result["persons"])
                label = result["persons"][index]["label"] if visible else ""
                updates.extend([gr.update(visible=visible), gr.update(value=f"### {label}"), gr.update(value=None)])
            return result, str(run_dir), result["contact_sheet"], gallery, "\n\n".join(summary), *updates

        analyze_button.click(
            analyze_video,
            inputs=[video_input, stride, consent],
            outputs=[state_metadata, state_run_dir, contact_sheet, person_gallery, analysis_status]
            + [component for index in range(MAX_UI_PERSONS) for component in (identity_rows[index], identity_labels[index], identity_images[index])],
        )

        def preview_frame(timestamp: float, enhanced: bool, temporal: bool, metadata: dict | None, run_dir: str | None, *image_values: Any, progress: gr.Progress = gr.Progress()):
            if not metadata or not run_dir:
                raise gr.Error("请先完成人物分析")
            mapping = materialize_mapping(metadata, run_dir, list(image_values))
            output = Path(run_dir) / "preview.jpg"
            try:
                get_pipeline().enhance = bool(enhanced)
                get_pipeline().temporal_weight = (temporal_weight if temporal_weight > 0 else 0.18) if temporal else 0.0
                result = get_pipeline().preview(metadata["video"], run_dir, mapping, float(timestamp), output)
            except Exception as exc:
                raise gr.Error(str(exc)) from exc
            swapped = "、".join(result["swapped"]) if result["swapped"] else "无（该帧可能没有匹配到已配置人物）"
            failed = "、".join(result["failed"]) if result["failed"] else "无"
            return result["output"], result["mapping_sheet"], f"预览时间：{timestamp:.2f}s；实际替换：{swapped}；失败回退：{failed}\n\n映射文件：`{Path(run_dir) / 'mapping.json'}`"

        preview_button.click(
            preview_frame,
            inputs=[preview_time, enhance_face, temporal_enabled, state_metadata, state_run_dir] + identity_images,
            outputs=[preview_image, mapping_sheet_image, preview_status],
        )

        def swap_full_video(metadata: dict | None, run_dir: str | None, selected_preset: str, enhanced: bool, temporal: bool, *image_values: Any, progress: gr.Progress = gr.Progress()):
            if not metadata or not run_dir:
                raise gr.Error("请先完成人物分析")
            mapping = materialize_mapping(metadata, run_dir, list(image_values))
            output = Path(run_dir) / "swapped.mp4"
            try:
                get_pipeline().enhance = bool(enhanced)
                get_pipeline().temporal_weight = (temporal_weight if temporal_weight > 0 else 0.18) if temporal else 0.0
                result = get_pipeline().swap_video(
                    metadata["video"], run_dir, mapping, output,
                    preset=selected_preset,
                    progress=lambda stage, current, total, message: progress(current / max(total, 1), desc=message),
                )
            except Exception as exc:
                raise gr.Error(str(exc)) from exc
            disabled = "、".join(result["disabled_person_ids"]) if result["disabled_person_ids"] else "无"
            return result["output"], result["mapping_sheet"], f"导出完成：{result['frames']} 帧，耗时 {result['elapsed_seconds']} 秒，设备 {result['provider']}，自然度增强：{result['enhanced']}，跨帧防抖：{result['temporal_weight']}\n\n失败换脸：{result['failed_swaps']}；回退帧：{result['fallback_frames']}；检测异常：{result['detection_errors']}；停用人物：{disabled}\n\n成片：`{result['output']}`"

        swap_button.click(
            swap_full_video,
            inputs=[state_metadata, state_run_dir, preset, enhance_face, temporal_enabled] + identity_images,
            outputs=[output_video, mapping_sheet_image, swap_status],
        )
    return demo


def launch(
    host: str = "127.0.0.1",
    port: int = 7861,
    share: bool = False,
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    use_gpu: bool = True,
    match_threshold: float = 0.38,
    merge_threshold: float = 0.44,
    swap_threshold: float = 0.34,
    enhance: bool = True,
    temporal_weight: float = 0.18,
    max_swap_failures: int = 3,
) -> None:
    demo = create_demo(
        model_dir,
        use_gpu,
        match_threshold,
        merge_threshold,
        swap_threshold,
        enhance,
        temporal_weight,
        max_swap_failures,
    )
    demo.queue().launch(server_name=host, server_port=port, share=share, inbrowser=False, theme=gr.themes.Soft())
