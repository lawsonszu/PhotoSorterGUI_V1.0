from __future__ import annotations

import argparse
import csv
import io
import math
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

try:
    import cv2
except ImportError:  # pragma: no cover - runtime dependency
    cv2 = None

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover - runtime dependency
    mp = None

try:
    import rawpy
except ImportError:  # pragma: no cover - runtime dependency
    rawpy = None


STANDARD_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RAW_IMAGE_EXTENSIONS = {
    ".rw2",  # Panasonic
    ".arw",  # Sony
    ".cr2",  # Canon
    ".cr3",  # Canon
    ".nef",  # Nikon
    ".orf",  # Olympus
    ".raf",  # Fuji
    ".dng",  # DNG
}
IMAGE_EXTENSIONS = STANDARD_IMAGE_EXTENSIONS | RAW_IMAGE_EXTENSIONS
CLASS_NAMES = ("no_face", "face_no_eye", "closed_eye", "normal_face")
LEFT_EYE_INDEXES = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_INDEXES = (362, 385, 387, 263, 373, 380)
DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "face_landmarker.task"
DEFAULT_INPUT_PATH = Path(__file__).resolve().parent.parent / "training_data" / "data4"
DEFAULT_YUNET_MODEL_URL = (
    "https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
DEFAULT_YUNET_MODEL_PATH = (
    Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"
)
DEFAULT_FACE_CASCADE_PATH = (
    Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if cv2 is not None
    else Path("haarcascade_frontalface_default.xml")
)
DEFAULT_PROFILE_FACE_CASCADE_PATH = (
    Path(cv2.data.haarcascades) / "haarcascade_profileface.xml"
    if cv2 is not None
    else Path("haarcascade_profileface.xml")
)
PRIMARY_FACE_AREA_TOLERANCE = 0.85
YUNET_GROUP_MIN_FACE_COUNT = 3
YUNET_GROUP_MIN_FACE_RATIO = 0.0005
YUNET_PAIR_MIN_FACE_COUNT = 2
YUNET_PAIR_MIN_FACE_RATIO = 0.004
YUNET_VALIDATED_PERSON_MIN_FACE_RATIO = 0.001
YUNET_VALIDATED_PERSON_MIN_FACE_PIXELS = 40
YUNET_UNVALIDATED_PERSON_MIN_FACE_RATIO = 0.006
YUNET_UNVALIDATED_PERSON_MIN_FACE_PIXELS = 90
HAAR_VALIDATED_PERSON_MIN_FACE_RATIO = 0.008
HAAR_VALIDATED_PERSON_MIN_FACE_PIXELS = 120
HAAR_VALIDATED_PERSON_MAX_CENTER_DISTANCE = 0.55
CLOSED_EYE_PERIPHERAL_CENTER_DISTANCE = 0.6
CLOSED_EYE_SIMILAR_FACE_RATIO = 0.85
CENTER_PRIORITY_FACE_COUNT = 3
YUNET_PRIORITY_FACE_COUNT = 2
LANDMARK_BRIGHTEN_FACTOR = 1.35
YUNET_VALIDATED_PERSON_MIN_SCORE = 0.72
YUNET_UNVALIDATED_PERSON_MIN_SCORE = 0.72
HAAR_EYE_MIN_AREA_RATIO = 0.005
HAAR_EYE_MIN_FACE_PIXELS = 90
ROTATED_YUNET_SCORE_THRESHOLD = 0.7
ROTATED_YUNET_MIN_AREA_RATIO = 0.01
ROTATED_YUNET_MAX_ASPECT_RATIO = 1.8


@dataclass
class FaceResult:
    face_id: int
    ear: float | None
    left_ear: float | None
    right_ear: float | None
    is_closed: bool
    bbox: tuple[int, int, int, int]
    area_ratio: float
    center_distance_ratio: float
    source: str
    score: float | None
    is_validated: bool
    is_primary: bool = False
    is_center_priority: bool = False


@dataclass
class ImageResult:
    image_path: Path
    face_count: int
    closed_face_count: int
    min_ear: float | None
    status: str
    faces: list[FaceResult]
    primary_face_id: int | None
    primary_face_ear: float | None


@dataclass
class FaceCandidate:
    bbox: tuple[int, int, int, int]
    area_ratio: float
    center_distance_ratio: float
    score: float | None
    source: str


class FaceLandmarkDetector:
    def detect(self, rgb_image: np.ndarray):
        raise NotImplementedError

    def close(self) -> None:
        return None


class LegacyFaceMeshDetector(FaceLandmarkDetector):
    def __init__(self, max_faces: int) -> None:
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=max_faces,
            refine_landmarks=True,
            min_detection_confidence=0.3,
        )

    def detect(self, rgb_image: np.ndarray):
        result = self._face_mesh.process(rgb_image)
        return [face_landmarks.landmark for face_landmarks in (result.multi_face_landmarks or [])]

    def close(self) -> None:
        self._face_mesh.close()


class TaskFaceLandmarkerDetector(FaceLandmarkDetector):
    def __init__(self, model_path: Path, max_faces: int) -> None:
        base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=max_faces,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def detect(self, rgb_image: np.ndarray):
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        result = self._landmarker.detect(mp_image)
        return result.face_landmarks or []

    def close(self) -> None:
        self._landmarker.close()


class OpenCvFaceCandidateDetector:
    def __init__(
        self,
        yunet_model_path: Path,
        cascade_path: Path,
        profile_cascade_path: Path,
        yunet_score_threshold: float,
        yunet_nms_threshold: float,
        yunet_top_k: int,
        scale_factor: float,
        min_neighbors: int,
        min_face_pixels: int,
        max_candidates: int,
    ) -> None:
        self._yunet = cv2.FaceDetectorYN.create(
            str(yunet_model_path).replace("\\", "/"),
            "",
            (320, 320),
            yunet_score_threshold,
            yunet_nms_threshold,
            yunet_top_k,
        )
        self._cascade = cv2.CascadeClassifier(str(cascade_path))
        if self._cascade.empty():
            raise SystemExit(f"Failed to load OpenCV face cascade: {cascade_path}")
        self._profile_cascade = cv2.CascadeClassifier(str(profile_cascade_path))
        if self._profile_cascade.empty():
            raise SystemExit(
                f"Failed to load OpenCV profile face cascade: {profile_cascade_path}"
            )

        self.yunet_score_threshold = yunet_score_threshold
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_face_pixels = min_face_pixels
        self.max_candidates = max_candidates

    def detect(self, rgb_image: np.ndarray) -> list[FaceCandidate]:
        yunet_candidates = self._detect_yunet(rgb_image)
        if not yunet_candidates:
            yunet_candidates = self._detect_rotated_yunet(rgb_image)

        fallback_candidates = self._detect_haar_fallback(rgb_image)
        if not yunet_candidates:
            return fallback_candidates
        if not fallback_candidates:
            return yunet_candidates

        # Combine YuNet and Haar results to improve recall on small/occluded faces.
        return non_max_suppression(
            yunet_candidates + fallback_candidates,
            max_candidates=self.max_candidates,
            iou_threshold=0.35,
        )

    def _detect_rotated_yunet(self, rgb_image: np.ndarray) -> list[FaceCandidate]:
        height, width = rgb_image.shape[:2]
        rotated_modes = (
            ("rot90_ccw", cv2.ROTATE_90_COUNTERCLOCKWISE),
            ("rot90_cw", cv2.ROTATE_90_CLOCKWISE),
        )
        rotated_candidates: list[FaceCandidate] = []
        for rotation_name, rotation_code in rotated_modes:
            rotated_image = cv2.rotate(rgb_image, rotation_code)
            candidates = self._detect_yunet(rotated_image)
            for candidate in candidates:
                if candidate.score is None or candidate.score < ROTATED_YUNET_SCORE_THRESHOLD:
                    continue
                mapped_bbox = map_bbox_from_rotated_to_original_image(
                    bbox=candidate.bbox,
                    rotation_name=rotation_name,
                    image_width=width,
                    image_height=height,
                )
                mapped_candidate = create_face_candidate(
                    bbox=mapped_bbox,
                    image_width=width,
                    image_height=height,
                    score=candidate.score,
                    source=f"yunet_{rotation_name}",
                )
                if mapped_candidate.area_ratio < ROTATED_YUNET_MIN_AREA_RATIO:
                    continue
                mapped_width = mapped_bbox[2] - mapped_bbox[0]
                mapped_height = mapped_bbox[3] - mapped_bbox[1]
                min_dimension = max(1, min(mapped_width, mapped_height))
                max_dimension = max(mapped_width, mapped_height)
                aspect_ratio = max_dimension / min_dimension
                if aspect_ratio > ROTATED_YUNET_MAX_ASPECT_RATIO:
                    continue
                rotated_candidates.append(mapped_candidate)

        if not rotated_candidates:
            return []
        return non_max_suppression(
            rotated_candidates,
            max_candidates=self.max_candidates,
            iou_threshold=0.35,
        )

    def _detect_yunet(self, rgb_image: np.ndarray) -> list[FaceCandidate]:
        height, width = rgb_image.shape[:2]
        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        self._yunet.setInputSize((width, height))
        _, detections = self._yunet.detect(bgr_image)
        if detections is None:
            return []

        candidates = [
            create_face_candidate(
                bbox=(
                    int(x),
                    int(y),
                    int(x + box_width),
                    int(y + box_height),
                ),
                image_width=width,
                image_height=height,
                score=float(score),
                source="yunet",
            )
            for x, y, box_width, box_height, *_, score in detections
            if box_width >= self.min_face_pixels
            and box_height >= self.min_face_pixels
            and score >= self.yunet_score_threshold
        ]
        return non_max_suppression(
            candidates,
            max_candidates=self.max_candidates,
            iou_threshold=0.35,
        )

    def _detect_haar_fallback(self, rgb_image: np.ndarray) -> list[FaceCandidate]:
        height, width = rgb_image.shape[:2]
        gray_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)

        frontal_boxes = self._cascade.detectMultiScale(
            gray_image,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(self.min_face_pixels, self.min_face_pixels),
        )
        profile_left_boxes = self._profile_cascade.detectMultiScale(
            gray_image,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(self.min_face_pixels, self.min_face_pixels),
        )
        flipped_gray = cv2.flip(gray_image, 1)
        profile_right_boxes = self._profile_cascade.detectMultiScale(
            flipped_gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(self.min_face_pixels, self.min_face_pixels),
        )

        candidates: list[FaceCandidate] = []
        for x, y, box_width, box_height in frontal_boxes:
            candidates.append(
                create_face_candidate(
                    bbox=(int(x), int(y), int(x + box_width), int(y + box_height)),
                    image_width=width,
                    image_height=height,
                    score=None,
                    source="haar_frontal",
                )
            )
        for x, y, box_width, box_height in profile_left_boxes:
            candidates.append(
                create_face_candidate(
                    bbox=(int(x), int(y), int(x + box_width), int(y + box_height)),
                    image_width=width,
                    image_height=height,
                    score=None,
                    source="haar_profile_left",
                )
            )
        for x, y, box_width, box_height in profile_right_boxes:
            mirrored_x1 = width - int(x + box_width)
            mirrored_x2 = width - int(x)
            candidates.append(
                create_face_candidate(
                    bbox=(mirrored_x1, int(y), mirrored_x2, int(y + box_height)),
                    image_width=width,
                    image_height=height,
                    score=None,
                    source="haar_profile_right",
                )
            )

        filtered_candidates = non_max_suppression(
            candidates,
            max_candidates=self.max_candidates,
            iou_threshold=0.35,
        )
        if is_plausible_fallback_detection(filtered_candidates):
            return filtered_candidates
        return []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect suspected closed eyes in portrait image and RAW files."
    )
    parser.add_argument(
        "input_path",
        type=Path,
        nargs="?",
        default=DEFAULT_INPUT_PATH,
        help=(
            "Path to an image file or a folder containing supported image/RAW files. "
            f"Defaults to: {DEFAULT_INPUT_PATH}"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("eye_review_output"),
        help="Directory for annotated images and CSV output.",
    )
    parser.add_argument(
        "--ear-threshold",
        type=float,
        default=0.18,
        help="EAR threshold below which a face is marked as closed-eye.",
    )
    parser.add_argument(
        "--min-face-size",
        type=float,
        default=0.0025,
        help="Only allow closed-eye decisions for faces above this image-area ratio.",
    )
    parser.add_argument(
        "--max-faces",
        type=int,
        default=12,
        help="Maximum number of validated faces to keep per image.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the MediaPipe face landmarker .task model file.",
    )
    parser.add_argument(
        "--save-annotated",
        action="store_true",
        help="Also save annotated JPG previews under _annotated/",
    )
    parser.add_argument(
        "--yunet-model-path",
        type=Path,
        default=DEFAULT_YUNET_MODEL_PATH,
        help="Path to the YuNet ONNX face detection model.",
    )
    parser.add_argument(
        "--yunet-score-threshold",
        type=float,
        default=0.6,
        help="Minimum score for YuNet face detections.",
    )
    parser.add_argument(
        "--yunet-nms-threshold",
        type=float,
        default=0.3,
        help="NMS threshold for YuNet face detections.",
    )
    parser.add_argument(
        "--yunet-top-k",
        type=int,
        default=5000,
        help="Top-K candidate limit for YuNet before NMS.",
    )
    parser.add_argument(
        "--cascade-scale-factor",
        type=float,
        default=1.05,
        help="Scale factor for OpenCV face candidate search.",
    )
    parser.add_argument(
        "--cascade-min-neighbors",
        type=int,
        default=3,
        help="Minimum neighbors for OpenCV face candidate search.",
    )
    parser.add_argument(
        "--cascade-min-size",
        type=int,
        default=20,
        help="Minimum candidate face size in pixels for OpenCV search.",
    )
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=20,
        help="Maximum number of face candidates to validate per image.",
    )
    parser.add_argument(
        "--crop-scale",
        type=float,
        default=2.5,
        help="How much to expand a detected face before landmark validation.",
    )
    parser.add_argument(
        "--landmark-min-crop-size",
        type=int,
        default=256,
        help="Upscale small face crops to at least this size before landmarks.",
    )
    return parser.parse_args()


def ensure_dependencies() -> None:
    if mp is None:
        raise SystemExit(
            "Missing dependency: mediapipe\n"
            "Install it first:\n"
            "  python -m pip install mediapipe pillow numpy rawpy"
        )
    if cv2 is None:
        raise SystemExit(
            "Missing dependency: opencv-python\n"
            "Install it first:\n"
            "  python -m pip install opencv-python"
        )
    if not has_legacy_mediapipe_api() and not has_task_mediapipe_api():
        raise SystemExit(
            "Unsupported mediapipe installation. Expected either legacy "
            "mp.solutions or the newer mp.tasks API."
        )


def has_legacy_mediapipe_api() -> bool:
    return hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")


def has_task_mediapipe_api() -> bool:
    return hasattr(mp, "tasks") and hasattr(mp.tasks, "vision")


def iter_images(input_path: Path, exclude_dirs: list[Path] | None = None) -> list[Path]:
    exclude_dirs = [path.resolve() for path in (exclude_dirs or [])]
    if input_path.is_file():
        return [input_path]
    return sorted(
        path
        for path in input_path.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        and not is_path_in_directories(path.resolve(), exclude_dirs)
    )


def is_path_in_directories(path: Path, directories: list[Path]) -> bool:
    for directory in directories:
        if path == directory or directory in path.parents:
            return True
    return False


def ensure_raw_support(image_paths: list[Path]) -> None:
    requires_rawpy = any(path.suffix.lower() in RAW_IMAGE_EXTENSIONS for path in image_paths)
    if requires_rawpy and rawpy is None:
        raise SystemExit(
            "RAW image support requires rawpy.\n"
            "Install it first:\n"
            "  python -m pip install rawpy"
        )


def ensure_task_model(model_path: Path) -> Path:
    model_path = model_path.expanduser().resolve()
    if model_path.exists():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading face landmarker model to: {model_path}")
    try:
        urllib.request.urlretrieve(DEFAULT_MODEL_URL, model_path)
    except Exception as exc:  # pragma: no cover - network dependent
        raise SystemExit(
            "Failed to download MediaPipe face landmarker model.\n"
            f"Download it manually from:\n  {DEFAULT_MODEL_URL}\n"
            f"And place it at:\n  {model_path}\n"
            f"Original error: {exc}"
        ) from exc
    return model_path


def ensure_yunet_model(model_path: Path) -> Path:
    model_path = model_path.expanduser().resolve()
    if model_path.exists():
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading YuNet face detector model to: {model_path}")
    try:
        urllib.request.urlretrieve(DEFAULT_YUNET_MODEL_URL, model_path)
    except Exception as exc:  # pragma: no cover - network dependent
        raise SystemExit(
            "Failed to download YuNet face detector model.\n"
            f"Download it manually from:\n  {DEFAULT_YUNET_MODEL_URL}\n"
            f"And place it at:\n  {model_path}\n"
            f"Original error: {exc}"
        ) from exc
    return model_path


def ensure_face_cascade(cascade_path: Path) -> Path:
    cascade_path = cascade_path.expanduser().resolve()
    if not cascade_path.exists():
        raise SystemExit(f"OpenCV face cascade not found: {cascade_path}")
    return cascade_path


def create_detector(max_faces: int, model_path: Path) -> FaceLandmarkDetector:
    if has_legacy_mediapipe_api():
        return LegacyFaceMeshDetector(max_faces=max_faces)

    if has_task_mediapipe_api():
        resolved_model_path = ensure_task_model(model_path)
        return TaskFaceLandmarkerDetector(
            model_path=resolved_model_path,
            max_faces=max_faces,
        )

    raise RuntimeError("No supported MediaPipe face landmark detector available.")


def create_face_candidate_detector(args: argparse.Namespace) -> OpenCvFaceCandidateDetector:
    yunet_model_path = ensure_yunet_model(args.yunet_model_path)
    cascade_path = ensure_face_cascade(DEFAULT_FACE_CASCADE_PATH)
    profile_cascade_path = ensure_face_cascade(DEFAULT_PROFILE_FACE_CASCADE_PATH)
    return OpenCvFaceCandidateDetector(
        yunet_model_path=yunet_model_path,
        cascade_path=cascade_path,
        profile_cascade_path=profile_cascade_path,
        yunet_score_threshold=args.yunet_score_threshold,
        yunet_nms_threshold=args.yunet_nms_threshold,
        yunet_top_k=args.yunet_top_k,
        scale_factor=args.cascade_scale_factor,
        min_neighbors=args.cascade_min_neighbors,
        min_face_pixels=args.cascade_min_size,
        max_candidates=args.max_candidates,
    )


def load_standard_image(image_path: Path) -> Image.Image:
    with Image.open(image_path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def load_raw_preview_image(image_path: Path) -> Image.Image:
    assert rawpy is not None

    with rawpy.imread(str(image_path)) as raw:
        try:
            thumb = raw.extract_thumb()
            if thumb.format == rawpy.ThumbFormat.JPEG:
                with Image.open(io.BytesIO(thumb.data)) as thumb_image:
                    return ImageOps.exif_transpose(thumb_image).convert("RGB")
            if thumb.format == rawpy.ThumbFormat.BITMAP:
                return Image.fromarray(thumb.data).convert("RGB")
        except rawpy.LibRawError:
            pass

        rgb = raw.postprocess(
            use_camera_wb=True,
            half_size=True,
            no_auto_bright=False,
            output_bps=8,
        )
        return Image.fromarray(rgb).convert("RGB")


def load_review_image(image_path: Path) -> Image.Image:
    if image_path.suffix.lower() in RAW_IMAGE_EXTENSIONS:
        return load_raw_preview_image(image_path)
    return load_standard_image(image_path)


def load_rgb_image(image_path: Path) -> np.ndarray:
    return np.array(load_review_image(image_path))


def landmark_to_xy(landmark, width: int, height: int) -> tuple[float, float]:
    return landmark.x * width, landmark.y * height


def distance(point_a: tuple[float, float], point_b: tuple[float, float]) -> float:
    return math.dist(point_a, point_b)


def compute_ear(
    landmarks, indexes: tuple[int, int, int, int, int, int], width: int, height: int
) -> float:
    points = [landmark_to_xy(landmarks[index], width, height) for index in indexes]
    horizontal = distance(points[0], points[3])
    if horizontal == 0:
        return 0.0
    vertical_a = distance(points[1], points[5])
    vertical_b = distance(points[2], points[4])
    return (vertical_a + vertical_b) / (2.0 * horizontal)


def compute_bbox(landmarks, width: int, height: int) -> tuple[int, int, int, int]:
    xs = [landmark.x * width for landmark in landmarks]
    ys = [landmark.y * height for landmark in landmarks]
    x1 = max(0, int(min(xs)))
    y1 = max(0, int(min(ys)))
    x2 = min(width - 1, int(max(xs)))
    y2 = min(height - 1, int(max(ys)))
    return x1, y1, x2, y2


def compute_area_ratio(
    bbox: tuple[int, int, int, int], image_width: int, image_height: int
) -> float:
    x1, y1, x2, y2 = bbox
    bbox_area = max(0, x2 - x1) * max(0, y2 - y1)
    image_area = image_width * image_height
    if image_area == 0:
        return 0.0
    return bbox_area / image_area


def compute_center_distance_ratio(
    bbox: tuple[int, int, int, int], image_width: int, image_height: int
) -> float:
    x1, y1, x2, y2 = bbox
    face_center_x = (x1 + x2) / 2.0
    face_center_y = (y1 + y2) / 2.0
    image_center_x = image_width / 2.0
    image_center_y = image_height / 2.0
    max_distance = math.dist((0.0, 0.0), (image_center_x, image_center_y))
    if max_distance == 0:
        return 0.0
    return math.dist((face_center_x, face_center_y), (image_center_x, image_center_y)) / max_distance


def create_face_candidate(
    bbox: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
    score: float | None,
    source: str,
) -> FaceCandidate:
    return FaceCandidate(
        bbox=bbox,
        area_ratio=compute_area_ratio(bbox, image_width, image_height),
        center_distance_ratio=compute_center_distance_ratio(
            bbox, image_width, image_height
        ),
        score=score,
        source=source,
    )


def create_face_result_from_candidate(
    candidate: FaceCandidate,
    face_id: int,
) -> FaceResult:
    return FaceResult(
        face_id=face_id,
        ear=None,
        left_ear=None,
        right_ear=None,
        is_closed=False,
        bbox=candidate.bbox,
        area_ratio=candidate.area_ratio,
        center_distance_ratio=candidate.center_distance_ratio,
        source=candidate.source,
        score=candidate.score,
        is_validated=False,
    )


def create_face_result_from_landmarks(
    landmarks,
    face_id: int,
    image_width: int,
    image_height: int,
    ear_threshold: float,
    source: str,
    score: float | None = None,
) -> FaceResult:
    bbox = compute_bbox(landmarks, image_width, image_height)
    left_ear = compute_ear(landmarks, LEFT_EYE_INDEXES, image_width, image_height)
    right_ear = compute_ear(landmarks, RIGHT_EYE_INDEXES, image_width, image_height)
    avg_ear = (left_ear + right_ear) / 2.0
    return FaceResult(
        face_id=face_id,
        ear=avg_ear,
        left_ear=left_ear,
        right_ear=right_ear,
        is_closed=avg_ear < ear_threshold,
        bbox=bbox,
        area_ratio=compute_area_ratio(bbox, image_width, image_height),
        center_distance_ratio=compute_center_distance_ratio(
            bbox, image_width, image_height
        ),
        source=source,
        score=score,
        is_validated=True,
    )


def should_try_full_image_landmarks(candidate: FaceCandidate) -> bool:
    box_width = candidate.bbox[2] - candidate.bbox[0]
    box_height = candidate.bbox[3] - candidate.bbox[1]
    return candidate.area_ratio >= 0.04 or min(box_width, box_height) >= 280


def is_plausible_fallback_detection(candidates: list[FaceCandidate]) -> bool:
    if not candidates:
        return False
    if len(candidates) >= 2:
        return True
    candidate = candidates[0]
    box_width = candidate.bbox[2] - candidate.bbox[0]
    box_height = candidate.bbox[3] - candidate.bbox[1]
    return max(box_width, box_height) >= 60


def compute_iou(
    bbox_a: tuple[int, int, int, int], bbox_b: tuple[int, int, int, int]
) -> float:
    ax1, ay1, ax2, ay2 = bbox_a
    bx1, by1, bx2, by2 = bbox_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union_area = area_a + area_b - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def non_max_suppression(
    candidates: list[FaceCandidate],
    max_candidates: int,
    iou_threshold: float,
) -> list[FaceCandidate]:
    sorted_candidates = sorted(
        candidates,
        key=lambda candidate: (
            candidate.score is not None,
            candidate.score if candidate.score is not None else -1.0,
            candidate.area_ratio,
            -candidate.center_distance_ratio,
        ),
        reverse=True,
    )
    kept_candidates: list[FaceCandidate] = []
    for candidate in sorted_candidates:
        if any(
            compute_iou(candidate.bbox, kept_candidate.bbox) >= iou_threshold
            for kept_candidate in kept_candidates
        ):
            continue
        kept_candidates.append(candidate)
        if len(kept_candidates) >= max_candidates:
            break
    return kept_candidates


def expand_bbox(
    bbox: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
    scale: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    box_width = x2 - x1
    box_height = y2 - y1
    center_x = x1 + (box_width / 2.0)
    center_y = y1 + (box_height / 2.0)
    expanded_width = box_width * scale
    expanded_height = box_height * scale
    crop_x1 = max(0, int(round(center_x - (expanded_width / 2.0))))
    crop_y1 = max(0, int(round(center_y - (expanded_height / 2.0))))
    crop_x2 = min(image_width, int(round(center_x + (expanded_width / 2.0))))
    crop_y2 = min(image_height, int(round(center_y + (expanded_height / 2.0))))
    return crop_x1, crop_y1, crop_x2, crop_y2


def prepare_landmark_crop(
    rgb_image: np.ndarray,
    crop_bbox: tuple[int, int, int, int],
    landmark_min_crop_size: int,
) -> tuple[np.ndarray, float]:
    crop_x1, crop_y1, crop_x2, crop_y2 = crop_bbox
    crop_image = rgb_image[crop_y1:crop_y2, crop_x1:crop_x2]
    crop_height, crop_width = crop_image.shape[:2]
    if crop_height == 0 or crop_width == 0:
        return crop_image, 1.0

    scale = max(1.0, landmark_min_crop_size / min(crop_width, crop_height))
    if scale <= 1.0:
        return crop_image, 1.0

    resized_crop = cv2.resize(
        crop_image,
        (int(round(crop_width * scale)), int(round(crop_height * scale))),
        interpolation=cv2.INTER_CUBIC,
    )
    return resized_crop, scale


def generate_landmark_variants(crop_image: np.ndarray) -> list[np.ndarray]:
    variants = [crop_image]

    brightened = np.clip(
        crop_image.astype(np.float32) * LANDMARK_BRIGHTEN_FACTOR,
        0,
        255,
    ).astype(np.uint8)
    variants.append(brightened)

    yuv_image = cv2.cvtColor(crop_image, cv2.COLOR_RGB2YUV)
    yuv_image[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
        yuv_image[:, :, 0]
    )
    clahe_enhanced = cv2.cvtColor(yuv_image, cv2.COLOR_YUV2RGB)
    variants.append(clahe_enhanced)
    return variants


def map_bbox_to_original_image(
    bbox: tuple[int, int, int, int],
    crop_bbox: tuple[int, int, int, int],
    resize_scale: float,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    crop_x1, crop_y1, _, _ = crop_bbox
    mapped_x1 = crop_x1 + int(round(bbox[0] / resize_scale))
    mapped_y1 = crop_y1 + int(round(bbox[1] / resize_scale))
    mapped_x2 = crop_x1 + int(round(bbox[2] / resize_scale))
    mapped_y2 = crop_y1 + int(round(bbox[3] / resize_scale))
    return (
        max(0, mapped_x1),
        max(0, mapped_y1),
        min(image_width - 1, mapped_x2),
        min(image_height - 1, mapped_y2),
    )


def map_point_from_rotated_to_original_image(
    x: int,
    y: int,
    rotation_name: str,
    image_width: int,
    image_height: int,
) -> tuple[int, int]:
    if rotation_name == "rot90_ccw":
        mapped_x = image_width - 1 - y
        mapped_y = x
    elif rotation_name == "rot90_cw":
        mapped_x = y
        mapped_y = image_height - 1 - x
    else:
        raise ValueError(f"Unsupported rotation: {rotation_name}")
    return mapped_x, mapped_y


def map_bbox_from_rotated_to_original_image(
    bbox: tuple[int, int, int, int],
    rotation_name: str,
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    corners = (
        (x1, y1),
        (x2, y1),
        (x1, y2),
        (x2, y2),
    )
    mapped_corners = [
        map_point_from_rotated_to_original_image(
            x=x,
            y=y,
            rotation_name=rotation_name,
            image_width=image_width,
            image_height=image_height,
        )
        for x, y in corners
    ]
    xs = [x for x, _ in mapped_corners]
    ys = [y for _, y in mapped_corners]
    return (
        max(0, min(xs)),
        max(0, min(ys)),
        min(image_width - 1, max(xs)),
        min(image_height - 1, max(ys)),
    )


def select_best_landmarks(
    landmarks_list,
    image_width: int,
    image_height: int,
):
    if not landmarks_list:
        return None
    return max(
        landmarks_list,
        key=lambda landmarks: compute_area_ratio(
            compute_bbox(landmarks, image_width, image_height),
            image_width,
            image_height,
        ),
    )


def select_best_landmarks_for_candidate(
    landmarks_list,
    candidate_bbox: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
):
    if not landmarks_list:
        return None
    return max(
        landmarks_list,
        key=lambda landmarks: compute_iou(
            compute_bbox(landmarks, image_width, image_height),
            candidate_bbox,
        ),
    )


def select_primary_face(faces: list[FaceResult]) -> FaceResult:
    max_area_ratio = max(face.area_ratio for face in faces)
    comparable_faces = [
        face
        for face in faces
        if face.area_ratio >= (max_area_ratio * PRIMARY_FACE_AREA_TOLERANCE)
    ]
    primary_face = min(
        comparable_faces,
        key=lambda face: (face.center_distance_ratio, -face.area_ratio),
    )
    for face in faces:
        face.is_primary = face.face_id == primary_face.face_id
    return primary_face


def select_center_priority_faces(
    faces: list[FaceResult],
    limit: int = CENTER_PRIORITY_FACE_COUNT,
) -> list[FaceResult]:
    return sorted(
        faces,
        key=lambda face: (face.center_distance_ratio, -face.area_ratio),
    )[:limit]


def reindex_faces(faces: list[FaceResult]) -> list[FaceResult]:
    reindexed_faces = sorted(faces, key=lambda face: face.face_id)
    for index, face in enumerate(reindexed_faces, start=1):
        face.face_id = index
    return reindexed_faces


def select_yunet_priority_faces(
    faces: list[FaceResult],
    limit: int = YUNET_PRIORITY_FACE_COUNT,
) -> list[FaceResult]:
    yunet_faces = [
        face
        for face in faces
        if face.source.startswith("yunet")
        and is_plausible_yunet_face(face)
    ]
    return sorted(
        yunet_faces,
        key=lambda face: (-face.area_ratio, face.center_distance_ratio),
    )[:limit]


def has_reliable_eye_measurement(face: FaceResult, min_face_size: float) -> bool:
    if face.ear is None or face.left_ear is None or face.right_ear is None:
        return False

    if not face.is_validated:
        return False

    if face.area_ratio < min_face_size:
        return False

    box_width = face.bbox[2] - face.bbox[0]
    box_height = face.bbox[3] - face.bbox[1]
    if min(box_width, box_height) < 55:
        return False

    return True


def has_reliable_open_eye_face(
    faces: list[FaceResult],
    ear_threshold: float,
    min_face_size: float,
) -> bool:
    for face in faces:
        if not face.is_validated:
            continue
        if face.ear is None:
            continue
        if face.ear >= ear_threshold:
            return True
    return False


def is_plausible_yunet_face(face: FaceResult) -> bool:
    box_width = face.bbox[2] - face.bbox[0]
    box_height = face.bbox[3] - face.bbox[1]
    min_dimension = max(1, min(box_width, box_height))
    max_dimension = max(box_width, box_height)
    aspect_ratio = max_dimension / min_dimension
    if aspect_ratio > ROTATED_YUNET_MAX_ASPECT_RATIO:
        return False

    if face.score is None:
        return True

    min_score = (
        YUNET_VALIDATED_PERSON_MIN_SCORE
        if face.is_validated
        else YUNET_UNVALIDATED_PERSON_MIN_SCORE
    )
    return face.score >= min_score


def should_classify_closed_eye_from_center_faces(
    faces: list[FaceResult],
    ear_threshold: float,
    min_face_size: float,
) -> bool:
    center_faces = select_center_priority_faces(faces, limit=CENTER_PRIORITY_FACE_COUNT)
    for face in center_faces:
        if not has_reliable_eye_measurement(face, min_face_size):
            continue
        if abs(face.left_ear - face.right_ear) > 0.12:
            continue
        if face.ear < ear_threshold:
            return True
    return False


def should_classify_closed_eye(
    primary_face: FaceResult,
    faces: list[FaceResult],
    ear_threshold: float,
    min_face_size: float,
) -> bool:
    if len(faces) > 3:
        return False

    if not has_reliable_eye_measurement(primary_face, min_face_size):
        return False

    is_large_single_face = len(faces) == 1 and primary_face.area_ratio >= 0.05
    if (
        is_large_single_face
        and min(primary_face.left_ear, primary_face.right_ear) < 0.09
        and primary_face.ear < 0.16
    ):
        return True

    if abs(primary_face.left_ear - primary_face.right_ear) > 0.12:
        return False

    sorted_area_ratios = sorted((face.area_ratio for face in faces), reverse=True)
    second_face_area_ratio = sorted_area_ratios[1] if len(sorted_area_ratios) > 1 else 0.0
    if (
        len(faces) >= 2
        and primary_face.center_distance_ratio > CLOSED_EYE_PERIPHERAL_CENTER_DISTANCE
        and second_face_area_ratio >= (CLOSED_EYE_SIMILAR_FACE_RATIO * primary_face.area_ratio)
    ):
        return False

    is_dominant_face = (
        len(faces) == 1
        or primary_face.area_ratio >= 0.01
        or (
            second_face_area_ratio > 0
            and primary_face.area_ratio >= (1.8 * second_face_area_ratio)
        )
        or primary_face.center_distance_ratio <= 0.35
    )
    if not is_dominant_face:
        return False

    return primary_face.ear < ear_threshold


def should_classify_as_person(primary_face: FaceResult, faces: list[FaceResult]) -> bool:
    box_width = primary_face.bbox[2] - primary_face.bbox[0]
    box_height = primary_face.bbox[3] - primary_face.bbox[1]
    min_dimension = min(box_width, box_height)
    yunet_faces = [
        face
        for face in faces
        if face.source.startswith("yunet")
        and is_plausible_yunet_face(face)
    ]
    max_yunet_face_ratio = max((face.area_ratio for face in yunet_faces), default=0.0)

    if (
        len(yunet_faces) >= YUNET_GROUP_MIN_FACE_COUNT
        and max_yunet_face_ratio >= YUNET_GROUP_MIN_FACE_RATIO
    ):
        return True

    if (
        len(yunet_faces) >= YUNET_PAIR_MIN_FACE_COUNT
        and max_yunet_face_ratio >= YUNET_PAIR_MIN_FACE_RATIO
    ):
        return True

    if primary_face.source.startswith("yunet"):
        if not is_plausible_yunet_face(primary_face):
            return False
        if primary_face.is_validated:
            return (
                primary_face.area_ratio >= YUNET_VALIDATED_PERSON_MIN_FACE_RATIO
                or min_dimension >= YUNET_VALIDATED_PERSON_MIN_FACE_PIXELS
            )
        return (
            primary_face.area_ratio >= YUNET_UNVALIDATED_PERSON_MIN_FACE_RATIO
            or min_dimension >= YUNET_UNVALIDATED_PERSON_MIN_FACE_PIXELS
        )

    if not primary_face.is_validated:
        return False

    if primary_face.center_distance_ratio > HAAR_VALIDATED_PERSON_MAX_CENTER_DISTANCE:
        return False

    return (
        primary_face.area_ratio >= HAAR_VALIDATED_PERSON_MIN_FACE_RATIO
        or min_dimension >= HAAR_VALIDATED_PERSON_MIN_FACE_PIXELS
    )


def validate_face_candidate(
    rgb_image: np.ndarray,
    candidate: FaceCandidate,
    detector: FaceLandmarkDetector,
    ear_threshold: float,
    landmark_min_crop_size: int,
    crop_scale: float,
) -> FaceResult | None:
    image_height, image_width = rgb_image.shape[:2]
    crop_bbox = expand_bbox(
        bbox=candidate.bbox,
        image_width=image_width,
        image_height=image_height,
        scale=crop_scale,
    )
    crop_image, resize_scale = prepare_landmark_crop(
        rgb_image=rgb_image,
        crop_bbox=crop_bbox,
        landmark_min_crop_size=landmark_min_crop_size,
    )
    if crop_image.size == 0:
        return None

    crop_height, crop_width = crop_image.shape[:2]
    best_landmarks = None
    for variant in generate_landmark_variants(crop_image):
        variant_height, variant_width = variant.shape[:2]
        landmarks_list = detector.detect(variant)
        best_landmarks = select_best_landmarks(
            landmarks_list=landmarks_list,
            image_width=variant_width,
            image_height=variant_height,
        )
        if best_landmarks is not None:
            crop_image = variant
            crop_height, crop_width = variant_height, variant_width
            break

    if best_landmarks is None and should_try_full_image_landmarks(candidate):
        full_image_height, full_image_width = rgb_image.shape[:2]
        full_image_landmarks = detector.detect(rgb_image)
        best_landmarks = select_best_landmarks_for_candidate(
            landmarks_list=full_image_landmarks,
            candidate_bbox=candidate.bbox,
            image_width=full_image_width,
            image_height=full_image_height,
        )
        if best_landmarks is not None:
            return create_face_result_from_landmarks(
                landmarks=best_landmarks,
                face_id=0,
                image_width=full_image_width,
                image_height=full_image_height,
                ear_threshold=ear_threshold,
                source=f"{candidate.source}_full",
                score=candidate.score,
            )
    if best_landmarks is None:
        return None

    landmark_bbox_in_crop = compute_bbox(best_landmarks, crop_width, crop_height)
    face_bbox = map_bbox_to_original_image(
        bbox=landmark_bbox_in_crop,
        crop_bbox=crop_bbox,
        resize_scale=resize_scale,
        image_width=image_width,
        image_height=image_height,
    )
    left_ear = compute_ear(best_landmarks, LEFT_EYE_INDEXES, crop_width, crop_height)
    right_ear = compute_ear(best_landmarks, RIGHT_EYE_INDEXES, crop_width, crop_height)
    avg_ear = (left_ear + right_ear) / 2.0
    face_area_ratio = compute_area_ratio(face_bbox, image_width, image_height)
    box_width = face_bbox[2] - face_bbox[0]
    box_height = face_bbox[3] - face_bbox[1]
    is_low_confidence_haar_eye = (
        candidate.source.startswith("haar")
        and face_area_ratio < HAAR_EYE_MIN_AREA_RATIO
        and min(box_width, box_height) < HAAR_EYE_MIN_FACE_PIXELS
    )
    if is_low_confidence_haar_eye:
        left_ear = None
        right_ear = None
        avg_ear = None

    return FaceResult(
        face_id=0,
        ear=avg_ear,
        left_ear=left_ear,
        right_ear=right_ear,
        is_closed=avg_ear is not None and avg_ear < ear_threshold,
        bbox=face_bbox,
        area_ratio=face_area_ratio,
        center_distance_ratio=compute_center_distance_ratio(
            face_bbox, image_width, image_height
        ),
        source=candidate.source,
        score=candidate.score,
        is_validated=True,
    )


def analyze_image(
    image_path: Path,
    face_candidate_detector: OpenCvFaceCandidateDetector,
    detector: FaceLandmarkDetector,
    max_faces: int,
    ear_threshold: float,
    min_face_size: float,
    crop_scale: float,
    landmark_min_crop_size: int,
) -> ImageResult:
    rgb_image = load_rgb_image(image_path)
    candidates = face_candidate_detector.detect(rgb_image)
    if not candidates:
        return ImageResult(
            image_path=image_path,
            face_count=0,
            closed_face_count=0,
            min_ear=None,
            status="no_face",
            faces=[],
            primary_face_id=None,
            primary_face_ear=None,
        )

    limited_candidates = candidates[:max_faces]
    faces = [
        create_face_result_from_candidate(candidate, face_id=index + 1)
        for index, candidate in enumerate(limited_candidates)
    ]
    primary_face = select_primary_face(faces)
    center_priority_faces = select_center_priority_faces(
        faces,
        limit=CENTER_PRIORITY_FACE_COUNT,
    )
    yunet_priority_faces = select_yunet_priority_faces(
        faces,
        limit=YUNET_PRIORITY_FACE_COUNT,
    )
    center_priority_face_ids = {face.face_id for face in center_priority_faces}
    yunet_priority_face_ids = {face.face_id for face in yunet_priority_faces}
    face_ids_to_validate = sorted(
        center_priority_face_ids
        | yunet_priority_face_ids
        | {primary_face.face_id}
    )

    for face_id in face_ids_to_validate:
        candidate = limited_candidates[face_id - 1]
        validated_face = validate_face_candidate(
            rgb_image=rgb_image,
            candidate=candidate,
            detector=detector,
            ear_threshold=ear_threshold,
            landmark_min_crop_size=landmark_min_crop_size,
            crop_scale=crop_scale,
        )
        if validated_face is None:
            continue
        validated_face.face_id = face_id
        faces[face_id - 1] = validated_face

    validated_faces = [face for face in faces if face.is_validated]
    validated_yunet_faces = [
        face for face in validated_faces if face.source.startswith("yunet")
    ]
    if validated_yunet_faces:
        validated_faces = validated_yunet_faces
    if validated_faces:
        faces = reindex_faces(validated_faces)
    else:
        # Keep one fallback face so completely failed landmark images still return context.
        # Prefer a YuNet face when available because it is usually more reliable than Haar.
        yunet_fallback_faces = select_yunet_priority_faces(faces, limit=1)
        if yunet_fallback_faces:
            fallback_primary_face = yunet_fallback_faces[0]
        else:
            fallback_primary_face = faces[primary_face.face_id - 1]
        faces = reindex_faces([fallback_primary_face])

    primary_face = select_primary_face(faces)
    final_center_priority_faces = select_center_priority_faces(
        faces,
        limit=CENTER_PRIORITY_FACE_COUNT,
    )
    final_center_priority_face_ids = {face.face_id for face in final_center_priority_faces}
    for face in faces:
        face.is_center_priority = face.face_id in final_center_priority_face_ids

    closed_face_count = sum(face.is_closed for face in faces if face.is_validated)
    validated_ears = [face.ear for face in faces if face.ear is not None]
    min_ear = min(validated_ears) if validated_ears else None
    is_person = should_classify_as_person(primary_face, faces)
    has_open_eye = has_reliable_open_eye_face(
        faces=faces,
        ear_threshold=ear_threshold,
        min_face_size=min_face_size,
    )
    if not is_person:
        status = "no_face"
    elif should_classify_closed_eye_from_center_faces(faces, ear_threshold, min_face_size):
        status = "closed_eye"
    elif should_classify_closed_eye(primary_face, faces, ear_threshold, min_face_size):
        status = "closed_eye"
    elif has_open_eye:
        status = "normal_face"
    else:
        status = "face_no_eye"
    return ImageResult(
        image_path=image_path,
        face_count=len(faces),
        closed_face_count=closed_face_count,
        min_ear=min_ear,
        status=status,
        faces=faces,
        primary_face_id=primary_face.face_id,
        primary_face_ear=primary_face.ear,
    )


def annotate_image(image_path: Path, image_result: ImageResult, output_dir: Path) -> None:
    annotated = load_review_image(image_path)
    draw = ImageDraw.Draw(annotated)
    summary_color = {
        "closed_eye": (220, 40, 40),
        "normal_face": (40, 180, 90),
        "face_no_eye": (240, 170, 40),
        "no_face": (40, 120, 220),
    }.get(image_result.status, (255, 255, 255))
    draw.text((12, 12), f"image_result={image_result.status}", fill=summary_color)

    for face in image_result.faces:
        if face.is_validated and face.is_closed:
            color = (220, 40, 40)
            eye_state = "closed_eye"
        elif face.is_validated and face.ear is not None:
            color = (40, 180, 90)
            eye_state = "normal_eye"
        elif face.is_validated:
            color = (40, 120, 220)
            eye_state = "eye_unknown"
        else:
            color = (40, 120, 220)
            eye_state = "detected_only"

        if face.is_primary:
            width = 5
        elif face.is_center_priority:
            width = 4
        else:
            width = 2

        role_tags: list[str] = []
        if face.is_primary:
            role_tags.append("primary")
        if face.is_center_priority:
            role_tags.append("center_top3")
        if not role_tags:
            role_tags.append("secondary")
        role = "+".join(role_tags)

        draw.rectangle(face.bbox, outline=color, width=width)
        if face.ear is None:
            label = f"{role} face {face.face_id} | {eye_state}"
        else:
            label = f"{role} face {face.face_id} | {eye_state} | EAR={face.ear:.3f}"
        label_position = (face.bbox[0] + 4, max(0, face.bbox[1] - 20))
        draw.text(label_position, label, fill=color)

    output_name = f"{image_path.stem}_{image_path.suffix[1:].lower()}_annotated.jpg"
    output_path = output_dir / output_name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    annotated.save(output_path, quality=92)


def write_csv(results: list[ImageResult], output_dir: Path) -> Path:
    csv_path = output_dir / "eye_detection_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "image_path",
                "status",
                "face_count",
                "closed_face_count",
                "primary_face_id",
                "primary_face_ear",
                "min_ear",
            ]
        )
        for result in results:
            min_ear = "" if result.min_ear is None else f"{result.min_ear:.4f}"
            primary_face_ear = (
                "" if result.primary_face_ear is None else f"{result.primary_face_ear:.4f}"
            )
            writer.writerow(
                [
                    str(result.image_path),
                    result.status,
                    result.face_count,
                    result.closed_face_count,
                    result.primary_face_id or "",
                    primary_face_ear,
                    min_ear,
                ]
            )
    return csv_path


def get_relative_image_path(image_path: Path, input_root: Path) -> Path:
    if input_root.is_file():
        return Path(image_path.name)
    return image_path.resolve().relative_to(input_root.resolve())


def copy_to_category(
    image_path: Path,
    input_root: Path,
    output_dir: Path,
    status: str,
) -> Path:
    relative_path = get_relative_image_path(image_path, input_root)
    destination = output_dir / status / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, destination)
    return destination


def ensure_output_structure(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for class_name in CLASS_NAMES:
        (output_dir / class_name).mkdir(parents=True, exist_ok=True)


def main() -> int:
    args = parse_args()
    ensure_dependencies()

    input_path = args.input_path.expanduser().resolve()
    if not input_path.exists():
        print(f"Input path does not exist: {input_path}", file=sys.stderr)
        return 1

    output_dir = args.output_dir.expanduser().resolve()
    exclude_dirs = [output_dir] if input_path.is_dir() else []

    image_paths = iter_images(input_path, exclude_dirs=exclude_dirs)
    if not image_paths:
        print("No supported images found.", file=sys.stderr)
        return 1
    ensure_raw_support(image_paths)

    ensure_output_structure(output_dir)

    face_candidate_detector = create_face_candidate_detector(args)
    detector = create_detector(
        max_faces=max(args.max_faces, CENTER_PRIORITY_FACE_COUNT),
        model_path=args.model_path,
    )

    results: list[ImageResult] = []
    try:
        for image_path in image_paths:
            result = analyze_image(
                image_path=image_path,
                face_candidate_detector=face_candidate_detector,
                detector=detector,
                max_faces=args.max_faces,
                ear_threshold=args.ear_threshold,
                min_face_size=args.min_face_size,
                crop_scale=args.crop_scale,
                landmark_min_crop_size=args.landmark_min_crop_size,
            )
            results.append(result)
            destination = copy_to_category(
                image_path=image_path,
                input_root=input_path,
                output_dir=output_dir,
                status=result.status,
            )
            if args.save_annotated:
                annotated_root = output_dir / "_annotated" / result.status
                annotated_relative = get_relative_image_path(image_path, input_path).with_suffix(".jpg")
                annotate_image(image_path, result, annotated_root / annotated_relative.parent)
            if image_path.suffix.lower() in RAW_IMAGE_EXTENSIONS:
                rw2_review_root = output_dir / "_rw2_review" / result.status
                rw2_review_relative = get_relative_image_path(image_path, input_path).with_suffix(".jpg")
                annotate_image(
                    image_path=image_path,
                    image_result=result,
                    output_dir=rw2_review_root / rw2_review_relative.parent,
                )
            primary_ear_text = (
                "n/a" if result.primary_face_ear is None else f"{result.primary_face_ear:.3f}"
            )
            print(
                f"{result.status:12} faces={result.face_count:<2} "
                f"closed={result.closed_face_count:<2} primary={result.primary_face_id or 'n/a':<3} "
                f"primary_ear={primary_ear_text} "
                f"dest={destination}"
            )
    finally:
        detector.close()

    csv_path = write_csv(results, output_dir)
    no_face_count = sum(result.status == "no_face" for result in results)
    face_no_eye_count = sum(result.status == "face_no_eye" for result in results)
    closed_eye_count = sum(result.status == "closed_eye" for result in results)
    normal_face_count = sum(result.status == "normal_face" for result in results)
    print(f"\nProcessed {len(results)} image(s).")
    print(f"No-face images: {no_face_count}")
    print(f"Face-no-eye images: {face_no_eye_count}")
    print(f"Closed-eye images: {closed_eye_count}")
    print(f"Normal-face images: {normal_face_count}")
    print(f"CSV report: {csv_path}")
    print(f"Classified files: {output_dir}")
    print(f"RW2 review JPGs: {output_dir / '_rw2_review'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
