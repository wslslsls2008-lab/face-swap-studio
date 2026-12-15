"""视频人物分析、单帧预览与全视频换脸流水线。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .engine import FaceEngine
from .identity import FaceObservation, IdentityBook, _label_font, bbox_iou, cosine_similarity, crop_face, draw_identity_labels

ProgressCallback = Callable[[str, int, int, str], None]


def imread_unicode(path: str | Path) -> np.ndarray | None:
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_unicode(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    suffix = path.suffix or ".jpg"
    success, encoded = cv2.imencode(suffix, image)
    if not success:
        raise OSError(f"无法编码图片：{path}")
    path.write_bytes(encoded.tobytes())


@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: float
    total_frames: int
    duration: float


@dataclass
class SwapRuntimeState:
    previous_crops: dict[str, tuple[np.ndarray, tuple[float, float, float, float]]] = field(default_factory=dict)
    failure_counts: dict[str, int] = field(default_factory=dict)
    disabled_persons: set[str] = field(default_factory=set)
    failed_swaps: int = 0
    fallback_frames: int = 0
    detection_errors: int = 0


def probe_video(path: str | Path) -> VideoInfo:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"视频不存在：{path}")
    with tempfile.TemporaryDirectory(prefix="probe_") as temporary_dir:
        capture_path = _ascii_video_path(path, Path(temporary_dir))
        capture = cv2.VideoCapture(str(capture_path))
        try:
            if not capture.isOpened():
                raise ValueError(f"无法打开视频：{path}")
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            capture.release()
    if width <= 0 or height <= 0:
        raise ValueError("无法读取视频分辨率")
    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0
    if total_frames <= 0:
        total_frames = max(1, int(round(fps * 60)))
    return VideoInfo(path, width, height, fps, total_frames, total_frames / fps)


def _ascii_video_path(path: Path, work_dir: Path) -> Path:
    if path.name.isascii() and all(character.isascii() for character in str(path)):
        return path
    work_dir.mkdir(parents=True, exist_ok=True)
    linked = work_dir / "input_video.mp4"
    if linked.exists():
        linked.unlink()
    try:
        os.link(path, linked)
    except OSError:
        shutil.copy2(path, linked)
    return linked


def _file_signature(path: str | Path) -> dict:
    resolved = Path(path).expanduser().resolve()
    stat = resolved.stat()
    return {"path": str(resolved), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def read_frame_at(path: str | Path, timestamp: float) -> np.ndarray:
    info = probe_video(path)
    with tempfile.TemporaryDirectory(prefix="preview_") as temporary_dir:
        ascii_path = _ascii_video_path(info.path, Path(temporary_dir))
        capture = cv2.VideoCapture(str(ascii_path))
        try:
            frame_index = min(info.total_frames - 1, max(0, int(timestamp * info.fps)))
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            success, frame = capture.read()
        finally:
            capture.release()
    if not success or frame is None:
        raise ValueError("无法读取预览帧")
    return frame


class IdentityMatcher:
    def __init__(self, embeddings: dict[str, np.ndarray], threshold: float = 0.34) -> None:
        self.embeddings = {key: np.asarray(value, dtype=np.float32) for key, value in embeddings.items()}
        self.threshold = threshold
        self.previous: list[tuple[str, np.ndarray, tuple[float, float, float, float]]] = []

    def match(self, face: object) -> tuple[str | None, float]:
        embedding = np.asarray(face.embedding, dtype=np.float32)
        bbox = tuple(float(value) for value in face.bbox[:4])
        scored = [
            (cosine_similarity(embedding, prototype), person_id)
            for person_id, prototype in self.embeddings.items()
        ]
        if scored:
            similarity, person_id = max(scored)
            if similarity >= self.threshold:
                return person_id, similarity

        best_previous: tuple[float, str] | None = None
        for person_id, previous_embedding, previous_bbox in self.previous:
            overlap = bbox_iou(bbox, previous_bbox)
            if overlap < 0.08:
                continue
            similarity = cosine_similarity(embedding, previous_embedding)
            if similarity >= 0.48 and (best_previous is None or similarity > best_previous[0]):
                best_previous = (similarity, person_id)
        if best_previous is not None:
            return best_previous[1], best_previous[0]
        return None, max(scored)[0] if scored else -1.0

    def begin_frame(self) -> None:
        self.previous = []

    def remember(self, person_id: str | None, face: object) -> None:
        if person_id is not None:
            self.previous.append(
                (
                    person_id,
                    np.asarray(face.embedding, dtype=np.float32).copy(),
                    tuple(float(value) for value in face.bbox[:4]),
                )
            )


class FaceSwapPipeline:
    def __init__(
        self,
        model_dir: str | Path,
        use_gpu: bool = True,
        det_size: tuple[int, int] = (640, 640),
        match_threshold: float = 0.38,
        merge_threshold: float = 0.44,
        swap_threshold: float = 0.34,
        enhance: bool = True,
        temporal_weight: float = 0.18,
        max_swap_failures: int = 3,
    ) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.use_gpu = use_gpu
        self.det_size = det_size
        self.match_threshold = match_threshold
        self.merge_threshold = merge_threshold
        self.swap_threshold = swap_threshold
        self.enhance = enhance
        if not 0.0 <= temporal_weight < 1.0:
            raise ValueError("temporal_weight 必须在 0 到 1 之间")
        if max_swap_failures < 1:
            raise ValueError("max_swap_failures 不能小于 1")
        self.temporal_weight = float(temporal_weight)
        self.max_swap_failures = int(max_swap_failures)
        self._engine: FaceEngine | None = None

    @property
    def engine(self) -> FaceEngine:
        if self._engine is None:
            self._engine = FaceEngine(self.model_dir, self.use_gpu, self.det_size)
        return self._engine

    def analyze(
        self,
        video_path: str | Path,
        output_dir: str | Path,
        analysis_stride: int = 0,
        max_samples: int = 240,
        progress: ProgressCallback | None = None,
    ) -> dict:
        output_dir = Path(output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        info = probe_video(video_path)
        if max_samples < 10:
            raise ValueError("max_samples 不能小于 10")
        stride = int(analysis_stride) if analysis_stride and analysis_stride > 0 else max(1, math.ceil(info.total_frames / max_samples))
        expected_samples = max(1, math.ceil(info.total_frames / stride))
        use_seek = info.total_frames > 10000
        book = IdentityBook(self.match_threshold, self.merge_threshold)
        sampled_frames: list[tuple[int, np.ndarray, list[tuple[PersonIdentity, tuple[float, float, float, float]]]]] = []

        temp_parent = output_dir if output_dir.drive.lower() == info.path.drive.lower() else info.path.parent
        with tempfile.TemporaryDirectory(prefix="analysis_", dir=temp_parent) as temporary_dir:
            temporary_path = Path(temporary_dir)
            ascii_path = _ascii_video_path(info.path, temporary_path)
            capture = cv2.VideoCapture(str(ascii_path))
            if not capture.isOpened():
                raise ValueError("人物分析阶段无法打开视频")
            frame_index = 0
            sample_number = 0
            try:
                while frame_index < info.total_frames:
                    if frame_index % stride == 0:
                        if use_seek:
                            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                        success, frame = capture.read()
                        if not success or frame is None:
                            break
                        sample_number += 1
                        assignments: list[tuple[PersonIdentity, tuple[float, float, float, float]]] = []
                        for face in sorted(self.engine.detect(frame), key=lambda item: float(item.bbox[0])):
                            bbox = tuple(float(value) for value in face.bbox[:4])
                            observation = FaceObservation(
                                embedding=np.asarray(face.embedding, dtype=np.float32).copy(),
                                bbox=bbox,
                                score=float(face.det_score),
                                timestamp=frame_index / info.fps,
                                frame_index=frame_index,
                                crop=crop_face(frame, FaceObservation(
                                    embedding=np.asarray(face.embedding, dtype=np.float32),
                                    bbox=bbox,
                                    score=float(face.det_score),
                                    timestamp=frame_index / info.fps,
                                    frame_index=frame_index,
                                )),
                            )
                            identity = book.assign(observation)
                            assignments.append((identity, bbox))
                        raw_path = temporary_path / f"frame_{frame_index:08d}.jpg"
                        imwrite_unicode(raw_path, frame)
                        sampled_frames.append((frame_index, raw_path, assignments))
                        if progress:
                            progress("analyze", sample_number, expected_samples, f"正在识别人物：{frame_index / info.fps:.1f}s")
                    else:
                        if not use_seek and not capture.grab():
                            break
                    frame_index += 1
            finally:
                capture.release()

            if not book.identities:
                raise ValueError("没有在视频中检测到人脸，请换用正面清晰、人脸占比更大的视频")
            book.consolidate()
            result = self._save_analysis(output_dir, info, book, sampled_frames, stride)

        if progress:
            progress("analyze", expected_samples, expected_samples, f"识别完成，共 {len(book.identities)} 个人物")
        return result

    def _save_analysis(
        self,
        output_dir: Path,
        info: VideoInfo,
        book: IdentityBook,
        sampled_frames: list[tuple[int, Path, list]],
        stride: int,
    ) -> dict:
        persons_dir = output_dir / "persons"
        samples_dir = output_dir / "samples"
        persons_dir.mkdir(parents=True, exist_ok=True)
        samples_dir.mkdir(parents=True, exist_ok=True)
        np.savez(output_dir / "identity_embeddings.npz", **book.embeddings())

        persons: list[dict] = []
        for identity in book.identities:
            representative = identity.representative
            thumbnail = persons_dir / f"{identity.person_id}.jpg"
            if representative.crop is not None:
                imwrite_unicode(thumbnail, representative.crop)
            sample_paths: list[str] = []
            ordered = sorted(identity.observations, key=lambda item: item.timestamp)
            if ordered:
                indices = np.linspace(0, len(ordered) - 1, min(5, len(ordered)), dtype=int)
                for sample_index, observation_index in enumerate(indices, start=1):
                    crop = ordered[observation_index].crop
                    if crop is None:
                        continue
                    sample_path = samples_dir / f"{identity.person_id}_{sample_index:02d}.jpg"
                    imwrite_unicode(sample_path, crop)
                    sample_paths.append(str(sample_path))
            persons.append(
                {
                    "id": identity.person_id,
                    "label": identity.label,
                    "face_count": identity.face_count,
                    "first_seen": round(identity.first_seen, 3),
                    "last_seen": round(identity.last_seen, 3),
                    "thumbnail": str(thumbnail),
                    "samples": sample_paths,
                }
            )

        contact_sheet = self._build_contact_sheet(output_dir, sampled_frames)
        metadata = {
            "video": str(info.path),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "width": info.width,
            "height": info.height,
            "fps": round(info.fps, 6),
            "total_frames": info.total_frames,
            "duration": round(info.duration, 3),
            "analysis_stride": stride,
            "match_threshold": self.match_threshold,
            "merge_threshold": self.merge_threshold,
            "persons": persons,
            "contact_sheet": str(contact_sheet),
            "embedding_file": str(output_dir / "identity_embeddings.npz"),
        }
        metadata_path = output_dir / "identities.json"
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        metadata["identity_file"] = str(metadata_path)
        return metadata

    def _build_contact_sheet(self, output_dir: Path, sampled_frames: list[tuple[int, Path, list]]) -> Path:
        if not sampled_frames:
            raise ValueError("没有可用于生成人物总览的帧")
        count = min(12, len(sampled_frames))
        indices = np.linspace(0, len(sampled_frames) - 1, count, dtype=int)
        cell_width = 480
        cell_height = 300
        columns = 3
        rows = math.ceil(count / columns)
        sheet = np.full((rows * cell_height, columns * cell_width, 3), 245, dtype=np.uint8)
        for cell_index, sample_index in enumerate(indices):
            frame_index, frame_path, raw_assignments = sampled_frames[sample_index]
            frame = imread_unicode(frame_path)
            if frame is None:
                continue
            assignments = [(identity.person_id, bbox) for identity, bbox in raw_assignments]
            frame = draw_identity_labels(frame, assignments)
            frame = cv2.resize(frame, (cell_width, cell_height - 28), interpolation=cv2.INTER_AREA)
            row = cell_index // columns
            column = cell_index % columns
            y = row * cell_height
            x = column * cell_width
            sheet[y:y + frame.shape[0], x:x + frame.shape[1]] = frame
            cv2.putText(sheet, f"frame {frame_index}", (x + 8, y + cell_height - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
        contact_path = output_dir / "contact_sheet.jpg"
        imwrite_unicode(contact_path, sheet)
        return contact_path

    def load_identity_index(self, analysis_dir: str | Path) -> tuple[dict, dict[str, np.ndarray]]:
        analysis_dir = Path(analysis_dir).expanduser().resolve()
        identity_file = analysis_dir / "identities.json"
        embedding_file = analysis_dir / "identity_embeddings.npz"
        if not identity_file.exists() or not embedding_file.exists():
            raise FileNotFoundError("人物分析结果不完整，请重新执行分析")
        metadata = json.loads(identity_file.read_text(encoding="utf-8"))
        with np.load(embedding_file, allow_pickle=False) as archive:
            embeddings = {key: archive[key].copy() for key in archive.files}
        return metadata, embeddings

    def _load_sources(self, mapping: dict[str, str]) -> dict[str, object]:
        if not mapping:
            raise ValueError("至少为一个人物指定替换脸图片")
        sources: dict[str, object] = {}
        for person_id, image_path in mapping.items():
            if not image_path:
                continue
            _, source_face = self.engine.source_face(image_path)
            sources[person_id] = source_face
        if not sources:
            raise ValueError("没有有效的人物换脸映射")
        return sources

    def render_mapping_sheet(
        self,
        analysis_dir: str | Path,
        mapping: dict[str, str],
        output_path: str | Path,
        columns: int = 2,
    ) -> dict:
        metadata, _ = self.load_identity_index(analysis_dir)
        persons = metadata.get("persons", [])
        if not persons:
            raise ValueError("分析结果中没有人物")
        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        columns = max(1, min(int(columns), 4))
        padding = 16
        header_height = 82
        card_width = 640
        card_height = 250
        rows = math.ceil(len(persons) / columns)
        sheet_width = columns * card_width + (columns + 1) * padding
        sheet_height = header_height + rows * (card_height + padding) + padding
        sheet = Image.new("RGB", (sheet_width, sheet_height), (238, 241, 245))
        draw = ImageDraw.Draw(sheet)
        title_font = _label_font(30)
        label_font = _label_font(22)
        small_font = _label_font(17)
        draw.text((padding, 18), "视频识别人物 / 替换形象对照", font=title_font, fill=(25, 32, 43))
        draw.text(
            (padding, 56),
            "左侧为视频中识别到的人物，右侧为配置的替换形象；未配置的人物保持原样。",
            font=small_font,
            fill=(80, 88, 100),
        )

        def paste_fit(canvas: Image.Image, image: Image.Image, box: tuple[int, int, int, int]) -> None:
            fitted = ImageOps.contain(image, (box[2] - box[0], box[3] - box[1]), Image.Resampling.LANCZOS)
            x = box[0] + (box[2] - box[0] - fitted.width) // 2
            y = box[1] + (box[3] - box[1] - fitted.height) // 2
            canvas.paste(fitted, (x, y))

        def placeholder(text: str, size: tuple[int, int]) -> Image.Image:
            image = Image.new("RGB", size, (225, 229, 235))
            placeholder_draw = ImageDraw.Draw(image)
            bbox = placeholder_draw.textbbox((0, 0), text, font=label_font)
            x = (size[0] - (bbox[2] - bbox[0])) // 2
            y = (size[1] - (bbox[3] - bbox[1])) // 2
            placeholder_draw.text((x, y), text, font=label_font, fill=(110, 118, 130))
            return image

        entries: list[dict] = []
        for index, person in enumerate(persons):
            row = index // columns
            column = index % columns
            x = padding + column * (card_width + padding)
            y = header_height + row * (card_height + padding)
            draw.rounded_rectangle(
                (x, y, x + card_width, y + card_height),
                radius=14,
                fill=(255, 255, 255),
                outline=(214, 220, 228),
                width=1,
            )
            draw.text((x + 16, y + 12), f"{person['label']}  /  {person['id']}", font=label_font, fill=(25, 32, 43))
            draw.text(
                (x + 16, y + 42),
                f"出现 {person['face_count']} 次 · {person['first_seen']:.1f}s ~ {person['last_seen']:.1f}s",
                font=small_font,
                fill=(95, 103, 115),
            )
            detected_box = (x + 16, y + 72, x + 276, y + 232)
            replacement_box = (x + 364, y + 72, x + 624, y + 232)
            draw.text((x + 16, y + 52), "视频人像", font=small_font, fill=(70, 78, 90))
            draw.text((x + 364, y + 52), "替换形象", font=small_font, fill=(70, 78, 90))
            try:
                detected_image = Image.open(person["thumbnail"]).convert("RGB")
            except Exception:
                detected_image = placeholder("无人像", (260, 160))
            paste_fit(sheet, detected_image, detected_box)
            replacement_path = mapping.get(person["id"])
            if replacement_path:
                try:
                    replacement_image = Image.open(replacement_path).convert("RGB")
                    status = "mapped"
                except Exception:
                    replacement_image = placeholder("无法读取", (260, 160))
                    status = "invalid"
            else:
                replacement_image = placeholder("保持原样", (260, 160))
                status = "unchanged"
            paste_fit(sheet, replacement_image, replacement_box)
            draw.text((x + 296, y + 132), "→", font=title_font, fill=(80, 88, 100))
            entries.append(
                {
                    "person_id": person["id"],
                    "label": person["label"],
                    "face_count": person["face_count"],
                    "first_seen": person["first_seen"],
                    "last_seen": person["last_seen"],
                    "detected_portrait": person["thumbnail"],
                    "replacement_image": str(Path(replacement_path).expanduser().resolve()) if replacement_path else None,
                    "status": status,
                }
            )
        sheet.save(output_path, quality=92, subsampling=1)
        report_path = output_path.with_suffix(".json")
        report_path.write_text(
            json.dumps(
                {
                    "analysis": str(Path(analysis_dir).expanduser().resolve()),
                    "sheet": str(output_path),
                    "mapped_count": sum(entry["status"] == "mapped" for entry in entries),
                    "unchanged_count": sum(entry["status"] == "unchanged" for entry in entries),
                    "persons": entries,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return {"sheet": str(output_path), "report": str(report_path), "persons": entries}

    def _swap_frame(
        self,
        frame: np.ndarray,
        matcher: IdentityMatcher,
        sources: dict[str, object],
        state: SwapRuntimeState | None = None,
    ) -> tuple[np.ndarray, list[str], list[str]]:
        state = state or SwapRuntimeState()
        result = frame.copy()
        swapped: list[str] = []
        failed: list[str] = []
        try:
            faces = sorted(self.engine.detect(frame), key=lambda item: float(item.bbox[0]))
        except Exception:
            state.detection_errors += 1
            state.fallback_frames += 1
            return result, swapped, failed
        matcher.begin_frame()
        frame_failed = False
        for face in faces:
            person_id, _ = matcher.match(face)
            matcher.remember(person_id, face)
            if person_id not in sources or person_id in state.disabled_persons:
                continue
            bbox = tuple(float(value) for value in face.bbox[:4])
            previous = state.previous_crops.get(person_id)
            previous_crop = None
            if previous is not None:
                previous_crop, previous_bbox = previous
                overlap = bbox_iou(bbox, previous_bbox)
                previous_area = max(1.0, (previous_bbox[2] - previous_bbox[0]) * (previous_bbox[3] - previous_bbox[1]))
                current_area = max(1.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                area_ratio = current_area / previous_area
                if overlap < 0.25 or not 0.65 <= area_ratio <= 1.55:
                    previous_crop = None
            try:
                result, current_crop = self.engine.swap_face_with_state(
                    result,
                    face,
                    sources[person_id],
                    enhance=self.enhance,
                    previous_crop=previous_crop,
                    temporal_weight=self.temporal_weight if previous_crop is not None else 0.0,
                )
                state.failure_counts[person_id] = 0
                if current_crop is not None:
                    state.previous_crops[person_id] = (current_crop.copy(), bbox)
                swapped.append(person_id)
            except Exception:
                state.failed_swaps += 1
                state.failure_counts[person_id] = state.failure_counts.get(person_id, 0) + 1
                state.previous_crops.pop(person_id, None)
                failed.append(person_id)
                frame_failed = True
                if state.failure_counts[person_id] >= self.max_swap_failures:
                    state.disabled_persons.add(person_id)
        if frame_failed:
            state.fallback_frames += 1
        return result, swapped, failed

    def preview(
        self,
        video_path: str | Path,
        analysis_dir: str | Path,
        mapping: dict[str, str],
        timestamp: float,
        output_path: str | Path,
    ) -> dict:
        metadata, embeddings = self.load_identity_index(analysis_dir)
        known_ids = {person["id"] for person in metadata["persons"]}
        unknown = set(mapping) - known_ids
        if unknown:
            raise ValueError("映射中包含不存在的人物编号：" + "、".join(sorted(unknown)))
        sources = self._load_sources({key: value for key, value in mapping.items() if value})
        frame = read_frame_at(video_path, timestamp)
        matcher = IdentityMatcher(embeddings, self.swap_threshold)
        result, swapped, failed = self._swap_frame(frame, matcher, sources)
        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        imwrite_unicode(output_path, result)
        sheet = self.render_mapping_sheet(
            analysis_dir,
            {key: value for key, value in mapping.items() if value},
            output_path.with_name(f"{output_path.stem}_mapping_sheet.jpg"),
        )
        return {
            "output": str(output_path),
            "timestamp": timestamp,
            "swapped": swapped,
            "failed": failed,
            "enhanced": self.enhance,
            "mapping_sheet": sheet["sheet"],
            "mapping_report": sheet["report"],
        }

    def _resolve_batch_mapping(self, job: dict) -> dict[str, str]:
        if job.get("mapping") is not None:
            raw = job["mapping"]
            base_dir = Path.cwd()
        elif job.get("map") is not None:
            mapping_path = Path(job["map"]).expanduser().resolve()
            raw = json.loads(mapping_path.read_text(encoding="utf-8-sig"))
            base_dir = mapping_path.parent
        else:
            raise ValueError("批量任务必须提供 mapping 或 map 字段")
        if not isinstance(raw, dict):
            raise ValueError("批量任务的 mapping 必须是对象")
        mapping: dict[str, str] = {}
        for person_id, image_path in raw.items():
            if image_path in (None, ""):
                continue
            path = Path(str(image_path)).expanduser()
            if not path.is_absolute():
                path = base_dir / path
            mapping[str(person_id)] = str(path.resolve())
        if not mapping:
            raise ValueError("批量任务没有有效的人物换脸映射")
        return mapping

    def _batch_signature(self, job: dict, mapping: dict[str, str], output_path: Path) -> str:
        analysis_dir = Path(job["analysis"]).expanduser().resolve()
        payload = {
            "video": _file_signature(job["video"]),
            "analysis": _file_signature(analysis_dir / "identities.json"),
            "embeddings": _file_signature(analysis_dir / "identity_embeddings.npz"),
            "mapping": {key: _file_signature(value) for key, value in sorted(mapping.items())},
            "output": str(output_path),
            "crf": int(job.get("crf", 18)),
            "preset": str(job.get("preset", "medium")),
            "enhance": bool(job.get("enhance", self.enhance)),
            "temporal_weight": float(job.get("temporal_weight", self.temporal_weight)),
            "max_swap_failures": int(job.get("max_swap_failures", self.max_swap_failures)),
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def batch_swap(
        self,
        jobs: list[dict],
        report_path: str | Path,
        resume: bool = True,
        progress: ProgressCallback | None = None,
    ) -> dict:
        if not jobs:
            raise ValueError("批量任务列表为空")
        report_path = Path(report_path).expanduser().resolve()
        report_path.parent.mkdir(parents=True, exist_ok=True)
        results: list[dict] = []
        for index, job in enumerate(jobs, start=1):
            output_path = Path(job["output"]).expanduser().resolve()
            if output_path.suffix.lower() != ".mp4":
                output_path = output_path.with_suffix(".mp4")
            done_path = output_path.with_suffix(output_path.suffix + ".done.json")
            error_path = output_path.with_suffix(output_path.suffix + ".error.json")
            if progress:
                progress("batch", index, len(jobs), f"准备任务 {index}/{len(jobs)}：{output_path.name}")
            try:
                mapping = self._resolve_batch_mapping(job)
                signature = self._batch_signature(job, mapping, output_path)
                if (
                    resume
                    and output_path.exists()
                    and output_path.stat().st_size > 0
                    and done_path.exists()
                ):
                    done = json.loads(done_path.read_text(encoding="utf-8"))
                    if done.get("signature") == signature:
                        results.append({"status": "skipped", "output": str(output_path), "signature": signature})
                        report = {
                            "total": len(jobs),
                            "completed": sum(item["status"] == "completed" for item in results),
                            "skipped": sum(item["status"] == "skipped" for item in results),
                            "failed": sum(item["status"] == "failed" for item in results),
                            "processed": len(results),
                            "results": results,
                        }
                        report_path.write_text(
                            json.dumps(report, ensure_ascii=False, indent=2),
                            encoding="utf-8",
                        )
                        if progress:
                            progress("batch", index, len(jobs), f"跳过已完成任务：{output_path.name}")
                        continue
                original_settings = (self.enhance, self.temporal_weight, self.max_swap_failures)
                self.enhance = bool(job.get("enhance", self.enhance))
                self.temporal_weight = float(job.get("temporal_weight", self.temporal_weight))
                self.max_swap_failures = int(job.get("max_swap_failures", self.max_swap_failures))
                try:
                    result = self.swap_video(
                        job["video"],
                        job["analysis"],
                        mapping,
                        output_path,
                        crf=int(job.get("crf", 18)),
                        preset=str(job.get("preset", "medium")),
                        progress=progress,
                    )
                finally:
                    self.enhance, self.temporal_weight, self.max_swap_failures = original_settings
                done_path.write_text(
                    json.dumps({"signature": signature, "result": result}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                error_path.unlink(missing_ok=True)
                results.append({"status": "completed", "output": str(output_path), "signature": signature, "result": result})
            except Exception as exc:
                error_path.write_text(
                    json.dumps({"error": str(exc), "job": job}, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8",
                )
                results.append({"status": "failed", "output": str(output_path), "error": str(exc)})
            report = {
                "total": len(jobs),
                "completed": sum(item["status"] == "completed" for item in results),
                "skipped": sum(item["status"] == "skipped" for item in results),
                "failed": sum(item["status"] == "failed" for item in results),
                "processed": len(results),
                "results": results,
            }
            report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    def swap_video(
        self,
        video_path: str | Path,
        analysis_dir: str | Path,
        mapping: dict[str, str],
        output_path: str | Path,
        crf: int = 18,
        preset: str = "medium",
        progress: ProgressCallback | None = None,
    ) -> dict:
        metadata, embeddings = self.load_identity_index(analysis_dir)
        info = probe_video(video_path)
        known_ids = {person["id"] for person in metadata["persons"]}
        unknown = set(mapping) - known_ids
        if unknown:
            raise ValueError("映射中包含不存在的人物编号：" + "、".join(sorted(unknown)))
        sources = self._load_sources({key: value for key, value in mapping.items() if value})
        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if output_path.suffix.lower() != ".mp4":
            output_path = output_path.with_suffix(".mp4")
        matcher = IdentityMatcher(embeddings, self.swap_threshold)
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

        temp_parent = output_path.parent if output_path.parent.drive.lower() == info.path.drive.lower() else info.path.parent
        with tempfile.TemporaryDirectory(prefix="swap_", dir=temp_parent) as temporary_dir:
            temporary_path = Path(temporary_dir)
            ascii_path = _ascii_video_path(info.path, temporary_path)
            error_log = temporary_path / "ffmpeg_error.log"
            command = [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{info.width}x{info.height}", "-r", f"{info.fps:.6f}", "-i", "pipe:0",
                "-i", str(ascii_path),
                "-map", "0:v:0", "-map", "1:a:0?",
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", "-shortest", str(output_path),
            ]
            capture = cv2.VideoCapture(str(ascii_path))
            if not capture.isOpened():
                raise ValueError("换脸阶段无法打开视频")
            process: subprocess.Popen | None = None
            started = time.monotonic()
            last_report = 0.0
            swapped_person_ids: set[str] = set()
            state = SwapRuntimeState()
            try:
                with error_log.open("wb") as log_handle:
                    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log_handle)
                    frame_index = 0
                    while frame_index < info.total_frames:
                        success, frame = capture.read()
                        if not success or frame is None:
                            break
                        result, frame_swapped, _ = self._swap_frame(frame, matcher, sources, state)
                        swapped_person_ids.update(frame_swapped)
                        if process.stdin is None:
                            raise RuntimeError("FFmpeg 输入管道不可用")
                        process.stdin.write(result.tobytes())
                        frame_index += 1
                        now = time.monotonic()
                        if progress and (now - last_report >= 0.25 or frame_index == info.total_frames):
                            elapsed = max(0.001, now - started)
                            speed = frame_index / elapsed
                            remaining = max(0, info.total_frames - frame_index) / max(speed, 0.01)
                            progress("swap", frame_index, info.total_frames, f"{speed:.1f} 帧/秒，预计剩余 {remaining:.0f} 秒")
                            last_report = now
                    if process.stdin:
                        process.stdin.close()
                    return_code = process.wait()
                if return_code != 0:
                    details = error_log.read_text(encoding="utf-8", errors="replace")[-2000:]
                    raise RuntimeError(f"FFmpeg 导出失败：{details}")
            except BrokenPipeError as exc:
                if process:
                    process.wait()
                details = error_log.read_text(encoding="utf-8", errors="replace")[-2000:]
                raise RuntimeError(f"FFmpeg 管道中断：{details}") from exc
            finally:
                capture.release()
                if process and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()

        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError("视频导出失败，输出文件为空")
        elapsed = time.monotonic() - started
        sheet = self.render_mapping_sheet(
            analysis_dir,
            {key: value for key, value in mapping.items() if value},
            output_path.with_name(f"{output_path.stem}_mapping_sheet.jpg"),
        )
        if progress:
            progress("swap", info.total_frames, info.total_frames, f"导出完成：{output_path}")
        return {
            "output": str(output_path),
            "frames": frame_index,
            "elapsed_seconds": round(elapsed, 2),
            "provider": self.engine.provider_name,
            "swapped_person_ids": sorted(swapped_person_ids),
            "enhanced": self.enhance,
            "temporal_weight": self.temporal_weight,
            "failed_swaps": state.failed_swaps,
            "fallback_frames": state.fallback_frames,
            "detection_errors": state.detection_errors,
            "disabled_person_ids": sorted(state.disabled_persons),
            "mapping_sheet": sheet["sheet"],
            "mapping_report": sheet["report"],
        }
