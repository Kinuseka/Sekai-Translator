import pytest

from app.pipeline.detection.anime_text_yolo import (
    class_count_from_safetensors_metadata,
    class_names_from_safetensors_metadata,
    variant_from_weights_filename,
)


def test_variant_from_weights_filename() -> None:
    assert variant_from_weights_filename("yolo12s_animetext.safetensors") == "yolo12s"
    assert variant_from_weights_filename("/cache/yolo12n_animetext.safetensors") == "yolo12n"


def test_variant_from_weights_filename_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="Could not infer YOLO12 variant"):
        variant_from_weights_filename("custom-model.safetensors")


def test_class_count_from_safetensors_metadata_prefers_yaml_nc() -> None:
    metadata = {
        "yaml": '{"nc": 1, "scale": "s"}',
        "names": '{"0": "text_block", "1": "unused"}',
    }
    assert class_count_from_safetensors_metadata(metadata) == 1


def test_class_names_from_safetensors_metadata() -> None:
    metadata = {"names": '{"0": "text_block"}'}
    assert class_names_from_safetensors_metadata(metadata) == {0: "text_block"}
