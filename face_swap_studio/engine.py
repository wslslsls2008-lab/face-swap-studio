"""InsightFace 模型封装。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis
from insightface.model_zoo.inswapper import INSwapper
from insightface.utils import face_align


def _central_face_mask(size: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    center = (size // 2, int(size * 0.52))
    axes = (int(size * 0.43), int(size * 0.48))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    return mask


def _match_face_color(fake: np.ndarray, target: np.ndarray) -> np.ndarray:
    fake_lab = cv2.cvtColor(fake, cv2.COLOR_BGR2LAB).astype(np.float32)
    target_lab = cv2.cvtColor(target, cv2.COLOR_BGR2LAB).astype(np.float32)
    mask = _central_face_mask(fake.shape[0]) > 0
    strengths = (0.35, 0.65, 0.65)
    for channel, strength in enumerate(strengths):
        source_values = fake_lab[:, :, channel][mask]
        target_values = target_lab[:, :, channel][mask]
        source_mean = float(source_values.mean())
        target_mean = float(target_values.mean())
        source_std = float(source_values.std()) + 1e-6
        target_std = float(target_values.std()) + 1e-6
        transferred = (fake_lab[:, :, channel] - source_mean) * (target_std / source_std) + target_mean
        fake_lab[:, :, channel] = fake_lab[:, :, channel] * (1.0 - strength) + transferred * strength
    return cv2.cvtColor(np.clip(fake_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _enhance_face_crop(fake: np.ndarray, target: np.ndarray) -> np.ndarray:
    smooth = cv2.bilateralFilter(fake, d=5, sigmaColor=12, sigmaSpace=3)
    blurred = cv2.GaussianBlur(smooth, (0, 0), 1.1)
    enhanced = cv2.addWeighted(smooth, 1.28, blurred, -0.28, 0)
    enhanced = _match_face_color(enhanced, target)
    return enhanced


def _paste_enhanced_face(frame: np.ndarray, fake: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    height, width = frame.shape[:2]
    inverse = cv2.invertAffineTransform(matrix)
    size = fake.shape[0]
    corners = np.float32([[[0, 0], [size - 1, 0], [0, size - 1], [size - 1, size - 1]]])
    transformed = cv2.transform(corners, inverse)[0]
    x, y, roi_width, roi_height = cv2.boundingRect(transformed)
    x = max(0, x - 4)
    y = max(0, y - 4)
    right = min(width, x + roi_width + 8)
    bottom = min(height, y + roi_height + 8)
    roi_width = right - x
    roi_height = bottom - y
    if roi_width <= 0 or roi_height <= 0:
        return frame
    roi_inverse = inverse.copy()
    roi_inverse[:, 2] -= np.float32([x, y])
    warped = cv2.warpAffine(
        fake, roi_inverse, (roi_width, roi_height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    mask = _central_face_mask(size)
    mask = cv2.GaussianBlur(mask, (0, 0), 5.0)
    warped_mask = cv2.warpAffine(
        mask, roi_inverse, (roi_width, roi_height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    ).astype(np.float32) / 255.0
    alpha = warped_mask[:, :, None]
    roi = frame[y:bottom, x:right]
    blended = roi.astype(np.float32) * (1.0 - alpha) + warped.astype(np.float32) * alpha
    result = frame.copy()
    result[y:bottom, x:right] = np.clip(blended, 0, 255).astype(np.uint8)
    return result


class FaceEngine:
    def __init__(
        self,
        model_dir: str | Path,
        use_gpu: bool = True,
        det_size: tuple[int, int] = (640, 640),
    ) -> None:
        model_dir = Path(model_dir).expanduser().resolve()
        buffalo_dir = model_dir / "buffalo_l"
        swapper_file = model_dir / "inswapper_128.onnx"
        required = [buffalo_dir / "det_10g.onnx", buffalo_dir / "w600k_r50.onnx", swapper_file]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError("缺少模型文件，请先运行 download_models.py：" + "、".join(missing))

        available = ort.get_available_providers()
        self.use_gpu = bool(use_gpu and "CUDAExecutionProvider" in available)
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self.use_gpu
            else ["CPUExecutionProvider"]
        )
        self.app = FaceAnalysis(
            name=str(buffalo_dir),
            root=str(model_dir),
            providers=providers,
            allowed_modules=["detection", "recognition"],
        )
        self.app.prepare(ctx_id=0 if self.use_gpu else -1, det_size=det_size)
        session = ort.InferenceSession(str(swapper_file), providers=providers)
        self.swapper = INSwapper(model_file=str(swapper_file), session=session)

    @property
    def provider_name(self) -> str:
        return "CUDA" if self.use_gpu else "CPU"

    def detect(self, frame: np.ndarray) -> list:
        if frame is None or frame.size == 0:
            return []
        return list(self.app.get(frame))

    def source_face(self, image_path: str | Path) -> tuple[np.ndarray, object]:
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"替换脸图片不存在：{image_path}")
        image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法读取图片：{image_path}")
        faces = self.detect(image)
        if not faces:
            raise ValueError(f"图片中未检测到清晰人脸：{image_path}")
        faces.sort(key=lambda face: float((face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])), reverse=True)
        return image, faces[0]

    def swap_face(
        self,
        frame: np.ndarray,
        target_face: object,
        source_face: object,
        enhance: bool = True,
    ) -> np.ndarray:
        result, _ = self.swap_face_with_state(
            frame, target_face, source_face, enhance=enhance
        )
        return result

    def swap_face_with_state(
        self,
        frame: np.ndarray,
        target_face: object,
        source_face: object,
        enhance: bool = True,
        previous_crop: np.ndarray | None = None,
        temporal_weight: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if not enhance:
            return self.swapper.get(frame, target_face, source_face, paste_back=True), None
        fake, matrix = self.swapper.get(frame, target_face, source_face, paste_back=False)
        target_crop, _ = face_align.norm_crop2(frame, target_face.kps, self.swapper.input_size[0])
        if (
            previous_crop is not None
            and previous_crop.shape == fake.shape
            and 0.0 < temporal_weight < 1.0
        ):
            fake = cv2.addWeighted(
                fake.astype(np.float32),
                1.0 - temporal_weight,
                previous_crop.astype(np.float32),
                temporal_weight,
                0.0,
            )
            fake = np.clip(fake, 0, 255).astype(np.uint8)
        enhanced = _enhance_face_crop(fake, target_crop)
        return _paste_enhanced_face(frame, enhanced, matrix), fake
