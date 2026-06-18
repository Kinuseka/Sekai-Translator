from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image

_LEGACY_CONFIG_DIR = Path(__file__).resolve().parent / "configs"
_LEGACY_VARIANTS: tuple[str, ...] = ("yolov5n", "yolov5s", "yolov5m", "yolov5l", "yolov5x")
_VARIANT_DEPTH_WIDTH: dict[str, tuple[float, float]] = {
    "yolov5n": (0.33, 0.25),
    "yolov5s": (0.33, 0.50),
    "yolov5m": (0.67, 0.75),
    "yolov5l": (1.00, 1.00),
    "yolov5x": (1.33, 1.25),
}


def infer_legacy_yolov5_class_count(state_dict: dict[str, object]) -> int | None:
    weight = state_dict.get("model.24.m.0.weight")
    if weight is None or not hasattr(weight, "shape"):
        return None
    out_channels = int(weight.shape[0])
    anchors = 3
    return max(1, out_channels // anchors - 5)


@dataclass(frozen=True)
class _TensorView:
    values: torch.Tensor

    def tolist(self) -> list[float]:
        return [float(value) for value in self.values.tolist()]

    def item(self) -> float:
        return float(self.values.item())


@dataclass(frozen=True)
class _LegacyBox:
    xyxy: list[_TensorView]
    conf: list[_TensorView]
    cls: list[_TensorView]


@dataclass(frozen=True)
class _LegacyResult:
    boxes: list[_LegacyBox]
    masks: None
    names: dict[int, str]


class LegacyYOLOv5Adapter:
    """Adapter that exposes an Ultralytics-like predict() surface for legacy YOLOv5 models."""

    def __init__(self, model: Any, *, names: dict[int, str] | list[str] | None = None) -> None:
        self._model = model
        if isinstance(names, dict):
            self.names = names
        elif isinstance(names, list):
            self.names = {index: str(name) for index, name in enumerate(names)}
        else:
            self.names = {0: "text"}

    def predict(
        self,
        source: Image.Image,
        *,
        conf: float = 0.25,
        iou: float = 0.45,
        verbose: bool = False,
    ) -> list[_LegacyResult]:
        del verbose
        self._model.conf = conf
        self._model.iou = iou
        detections = self._model(source)
        prediction = detections.pred[0]
        boxes: list[_LegacyBox] = []
        for row in prediction:
            boxes.append(
                _LegacyBox(
                    xyxy=[_TensorView(row[:4])],
                    conf=[_TensorView(row[4:5])],
                    cls=[_TensorView(row[5:6])],
                )
            )
        return [_LegacyResult(boxes=boxes, masks=None, names=self.names)]


def load_legacy_yolov5_from_state_dict(
    state_dict: dict[str, object],
    *,
    class_count: int,
    variant: str = "yolov5s",
    detector_name: str,
) -> LegacyYOLOv5Adapter:
    repo_dir = _ensure_yolov5_repo()
    last_error: Exception | None = None

    for candidate_variant in _variant_candidates(variant):
        try:
            yaml_path = _write_variant_config(
                class_count=class_count,
                variant=candidate_variant,
                detector_name=detector_name,
            )
            with _yolov5_import_context(repo_dir):
                from models.common import AutoShape  # type: ignore
                from models.yolo import DetectionModel  # type: ignore

                detection_model = DetectionModel(str(yaml_path), ch=3, nc=class_count)
                detection_model.load_state_dict(state_dict, strict=True)
                detection_model.eval()
                wrapped = AutoShape(detection_model, verbose=False)
            names = getattr(detection_model, "names", None)
            return LegacyYOLOv5Adapter(wrapped, names=names)
        except Exception as exc:
            last_error = exc

    raise RuntimeError(
        f"Failed to load legacy YOLOv5 safetensors weights for {detector_name}."
    ) from last_error


def _ensure_yolov5_repo() -> Path:
    hub_dir = Path(torch.hub.get_dir()) / "ultralytics_yolov5_master"
    if hub_dir.is_dir():
        return hub_dir

    torch.hub.load(
        "ultralytics/yolov5",
        "yolov5s",
        pretrained=False,
        trust_repo=True,
        verbose=False,
    )
    if not hub_dir.is_dir():
        raise RuntimeError("Failed to download ultralytics/yolov5 source for legacy model loading.")
    return hub_dir


def _variant_candidates(preferred: str) -> tuple[str, ...]:
    if preferred in _LEGACY_VARIANTS:
        return (preferred, *_LEGACY_VARIANTS)
    return _LEGACY_VARIANTS


def _write_variant_config(*, class_count: int, variant: str, detector_name: str) -> Path:
    base_yaml = _LEGACY_CONFIG_DIR / "yolov5s-legacy.yaml"
    yaml_text = base_yaml.read_text(encoding="utf-8")
    yaml_text = yaml_text.replace("nc: 80", f"nc: {class_count}", 1)
    depth, width = _VARIANT_DEPTH_WIDTH.get(variant, _VARIANT_DEPTH_WIDTH["yolov5s"])
    yaml_text = yaml_text.replace("depth_multiple: 0.33", f"depth_multiple: {depth}", 1)
    yaml_text = yaml_text.replace("width_multiple: 0.50", f"width_multiple: {width}", 1)

    config_dir = Path(torch.hub.get_dir()) / "sekai-legacy-yolov5" / detector_name
    config_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = config_dir / f"{variant}.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path


def _yolov5_import_context(repo_dir: Path):
    del repo_dir
    return _LegacyYOLOv5ImportContext()


class _LegacyYOLOv5ImportContext:
    def __enter__(self) -> None:
        self._repo_dir = Path(torch.hub.get_dir()) / "ultralytics_yolov5_master"
        self._original_path = list(sys.path)
        if str(self._repo_dir) not in sys.path:
            sys.path.insert(0, str(self._repo_dir))
        self._stub_optional_dependencies()

    def __exit__(self, exc_type, exc, tb) -> None:
        del exc_type, exc, tb
        sys.path[:] = self._original_path

    @staticmethod
    def _stub_optional_dependencies() -> None:
        for module_name in ("seaborn", "pandas", "thop"):
            if module_name in sys.modules:
                continue
            stub = types.ModuleType(module_name)

            if module_name == "pandas":
                display = types.SimpleNamespace(max_columns=10, max_rows=10, width=1000)
                stub.options = types.SimpleNamespace(display=display)
                stub.DataFrame = object
            if module_name == "seaborn":
                stub.set = lambda *args, **kwargs: None
                stub.color_palette = lambda *args, **kwargs: []
            if module_name == "thop":
                stub.profile = lambda *args, **kwargs: (0, [])
            sys.modules[module_name] = stub
