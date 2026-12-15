"""视频人物身份聚类与编号。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 1e-12:
        return -1.0
    return float(np.dot(left, right) / denominator)


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(embedding))
    return embedding / max(norm, 1e-12)


def bbox_iou(first: Iterable[float], second: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union if union > 0 else 0.0


@dataclass
class FaceObservation:
    embedding: np.ndarray
    bbox: tuple[float, float, float, float]
    score: float
    timestamp: float
    frame_index: int
    crop: np.ndarray | None = None


@dataclass
class PersonIdentity:
    person_id: str
    observations: list[FaceObservation] = field(default_factory=list)
    _recent_embeddings: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=64))

    def __post_init__(self) -> None:
        if not self.person_id.startswith("person_"):
            raise ValueError("person_id 必须采用 person_1 形式")

    @property
    def label(self) -> str:
        return f"人物{self.person_id.rsplit('_', 1)[-1]}"

    @property
    def prototype(self) -> np.ndarray:
        if not self._recent_embeddings:
            return np.zeros(512, dtype=np.float32)
        prototype = np.mean(np.stack(self._recent_embeddings), axis=0)
        return normalize_embedding(prototype)

    @property
    def face_count(self) -> int:
        return len(self.observations)

    @property
    def first_seen(self) -> float:
        return min(item.timestamp for item in self.observations)

    @property
    def last_seen(self) -> float:
        return max(item.timestamp for item in self.observations)

    @property
    def representative(self) -> FaceObservation:
        return max(
            self.observations,
            key=lambda item: item.score
            * max(1.0, (item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1])),
        )

    def add(self, observation: FaceObservation) -> None:
        self.observations.append(observation)
        self._recent_embeddings.append(normalize_embedding(observation.embedding))

    def merge(self, other: "PersonIdentity") -> None:
        self.observations.extend(other.observations)
        for embedding in other._recent_embeddings:
            self._recent_embeddings.append(embedding)


class IdentityBook:
    """按人脸特征向量聚类，编号按首次出现顺序稳定分配。"""

    def __init__(self, match_threshold: float = 0.38, merge_threshold: float = 0.44) -> None:
        if not 0.0 < match_threshold < 1.0 or not 0.0 < merge_threshold < 1.0:
            raise ValueError("身份相似度阈值必须在 0 到 1 之间")
        self.match_threshold = match_threshold
        self.merge_threshold = merge_threshold
        self.identities: list[PersonIdentity] = []

    def assign(self, observation: FaceObservation) -> PersonIdentity:
        best_identity: PersonIdentity | None = None
        best_similarity = -1.0
        for identity in self.identities:
            similarity = cosine_similarity(observation.embedding, identity.prototype)
            if similarity > best_similarity:
                best_identity = identity
                best_similarity = similarity

        if best_identity is None or best_similarity < self.match_threshold:
            best_identity = PersonIdentity(person_id=f"person_{len(self.identities) + 1}")
            self.identities.append(best_identity)
        best_identity.add(observation)
        return best_identity

    def consolidate(self) -> None:
        """合并因侧脸、遮挡产生的同一人碎片，同时保留首次出现顺序。"""
        merged = True
        while merged:
            merged = False
            for left_index in range(len(self.identities)):
                if merged:
                    break
                for right_index in range(left_index + 1, len(self.identities)):
                    left = self.identities[left_index]
                    right = self.identities[right_index]
                    similarity = cosine_similarity(left.prototype, right.prototype)
                    if similarity >= self.merge_threshold:
                        left.merge(right)
                        del self.identities[right_index]
                        merged = True
                        break
        self._renumber()

    def _renumber(self) -> None:
        self.identities.sort(key=lambda item: (item.first_seen, item.representative.frame_index))
        for index, identity in enumerate(self.identities, start=1):
            identity.person_id = f"person_{index}"

    def classify(self, embedding: np.ndarray, threshold: float | None = None) -> tuple[str | None, float]:
        if not self.identities:
            return None, -1.0
        threshold = self.match_threshold if threshold is None else threshold
        scored = [
            (cosine_similarity(embedding, identity.prototype), identity.person_id)
            for identity in self.identities
        ]
        similarity, person_id = max(scored)
        return (person_id if similarity >= threshold else None), similarity

    def embeddings(self) -> dict[str, np.ndarray]:
        return {identity.person_id: identity.prototype for identity in self.identities}


def crop_face(frame: np.ndarray, observation: FaceObservation, padding: float = 0.28) -> np.ndarray:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = observation.bbox
    face_width = x2 - x1
    face_height = y2 - y1
    x1 = max(0, int(x1 - padding * face_width))
    y1 = max(0, int(y1 - padding * face_height))
    x2 = min(width, int(x2 + padding * face_width))
    y2 = min(height, int(y2 + padding * face_height))
    if x2 <= x1 or y2 <= y1:
        return frame.copy()
    crop = frame[y1:y2, x1:x2].copy()
    if max(crop.shape[:2]) > 320:
        scale = 320 / max(crop.shape[:2])
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))))
    return crop


def _label_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def draw_identity_labels(frame: np.ndarray, assignments: list[tuple[str, tuple[float, float, float, float]]]) -> np.ndarray:
    if not assignments:
        return frame.copy()
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    font = _label_font(max(16, int(frame.shape[0] * 0.035)))
    for person_id, bbox in assignments:
        x1, y1, x2, y2 = [int(value) for value in bbox]
        number = int(person_id.rsplit("_", 1)[-1])
        color = (0, 200, 255) if number % 2 else (255, 170, 0)
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        text = f"人物{number}"
        text_box = draw.textbbox((0, 0), text, font=font)
        text_height = text_box[3] - text_box[1]
        draw.rectangle((x1, max(0, y1 - text_height - 8), x1 + text_box[2] + 12, y1), fill=color)
        draw.text((x1 + 6, max(0, y1 - text_height - 6)), text, font=font, fill=(20, 20, 20))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
