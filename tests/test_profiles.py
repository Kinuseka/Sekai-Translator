import pytest

from app.core.errors import ValidationError
from app.pipeline.profiles import resolve_profile


def test_default_profile_resolution() -> None:
    selection = resolve_profile("fast_translate", None)
    assert selection.backends == ["anime-text-yolo"]
    assert selection.execution_mode == "single"


def test_mixed_selection_resolution() -> None:
    backends = ["anime-text-yolo", "comic-text-detector"]
    selection = resolve_profile("fast_translate", backends, execution_mode="mixed")
    assert selection.backends == backends
    assert selection.execution_mode == "mixed"


def test_single_mode_requires_exactly_one_backend() -> None:
    with pytest.raises(ValidationError):
        resolve_profile(
            "fast_translate",
            ["anime-text-yolo", "comic-text-detector"],
            execution_mode="single",
        )


def test_unknown_profile_rejected() -> None:
    with pytest.raises(ValidationError):
        resolve_profile("unknown_profile", None)


def test_full_layered_profile_resolution() -> None:
    selection = resolve_profile("full_layered", None)
    assert selection.execution_mode == "mixed"
    assert selection.backends == [
        "PP-DocLayoutV3",
        "anime-text-yolo",
        "comic-text-bubble-detector",
        "comic-text-detector",
        "speech-bubble-segmentation",
    ]


def test_koharu_hybrid_profile_resolution() -> None:
    selection = resolve_profile("koharu_hybrid", None)
    assert selection.execution_mode == "mixed"
    assert selection.backends == [
        "comic-text-bubble-detector",
        "comic-text-detector",
        "speech-bubble-segmentation",
    ]


def test_koharu_full_parity_profile_resolution() -> None:
    selection = resolve_profile("koharu_full_parity", None)
    assert selection.execution_mode == "mixed"
    assert selection.backends == [
        "comic-text-bubble-detector",
        "comic-text-detector",
        "speech-bubble-segmentation",
    ]
