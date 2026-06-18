from dataclasses import dataclass
from typing import Literal

from app.core.errors import ValidationError

ExecutionMode = Literal["single", "mixed"]


@dataclass(frozen=True)
class PipelineProfile:
    name: str
    description: str
    default_backends: tuple[str, ...]
    execution_mode: ExecutionMode


@dataclass(frozen=True)
class ResolvedProfileSelection:
    profile: PipelineProfile
    backends: list[str]
    execution_mode: ExecutionMode


PROFILE_REGISTRY: dict[str, PipelineProfile] = {
    "fast_translate": PipelineProfile(
        name="fast_translate",
        description="Default fast translation pipeline.",
        default_backends=("anime-text-yolo",),
        execution_mode="single",
    ),
    "bubble_aware": PipelineProfile(
        name="bubble_aware",
        description="Adds bubble-aware detector context.",
        default_backends=("anime-text-yolo", "comic-text-bubble-detector"),
        execution_mode="mixed",
    ),
    "inpaint_ready": PipelineProfile(
        name="inpaint_ready",
        description="Adds mask detector for inpainting workflows.",
        default_backends=("anime-text-yolo", "comic-text-detector"),
        execution_mode="mixed",
    ),
    "layout_aware": PipelineProfile(
        name="layout_aware",
        description="Adds document layout understanding.",
        default_backends=("anime-text-yolo", "PP-DocLayoutV3"),
        execution_mode="mixed",
    ),
    "full_layered": PipelineProfile(
        name="full_layered",
        description="Full layered process for layout, text, bubble, and mask orchestration.",
        default_backends=(
            "PP-DocLayoutV3",
            "anime-text-yolo",
            "comic-text-bubble-detector",
            "comic-text-detector",
            "speech-bubble-segmentation",
        ),
        execution_mode="mixed",
    ),
    "koharu_hybrid": PipelineProfile(
        name="koharu_hybrid",
        description="Koharu-style hybrid detection with bubble-aware text and CTD mask refinement.",
        default_backends=(
            "comic-text-bubble-detector",
            "comic-text-detector",
            "speech-bubble-segmentation",
        ),
        execution_mode="mixed",
    ),
    "koharu_full_parity": PipelineProfile(
        name="koharu_full_parity",
        description="Strict Koharu parity staging with dedicated text, mask, and bubble artifacts.",
        default_backends=(
            "comic-text-bubble-detector",
            "comic-text-detector",
            "speech-bubble-segmentation",
        ),
        execution_mode="mixed",
    ),
}

SUPPORTED_BACKENDS: set[str] = {
    "anime-text-yolo",
    "speech-bubble-segmentation",
    "comic-text-bubble-detector",
    "comic-text-detector",
    "PP-DocLayoutV3",
}

INCOMPATIBLE_PAIRS: set[frozenset[str]] = set()


def resolve_profile(
    profile_name: str,
    selected_backends: list[str] | None,
    execution_mode: ExecutionMode | None = None,
) -> ResolvedProfileSelection:
    if profile_name not in PROFILE_REGISTRY:
        raise ValidationError(
            stage="profile",
            message=f"Unknown profile '{profile_name}'",
            details={"available_profiles": list(PROFILE_REGISTRY.keys())},
        )

    profile = PROFILE_REGISTRY[profile_name]
    resolved_backends = list(profile.default_backends) if not selected_backends else list(selected_backends)
    resolved_execution_mode = execution_mode or profile.execution_mode

    unknown = sorted({backend for backend in resolved_backends if backend not in SUPPORTED_BACKENDS})
    if unknown:
        raise ValidationError(
            stage="profile",
            message="Unknown detector backend(s).",
            details={"unknown_backends": unknown, "supported": sorted(SUPPORTED_BACKENDS)},
        )

    for backend in resolved_backends:
        for other in resolved_backends:
            if backend == other:
                continue
            if frozenset({backend, other}) in INCOMPATIBLE_PAIRS:
                raise ValidationError(
                    stage="profile",
                    message="Incompatible backend selection.",
                    details={"backends": resolved_backends},
                )

    if resolved_execution_mode == "single" and len(resolved_backends) != 1:
        raise ValidationError(
            stage="profile",
            message="Single mode requires exactly one detector backend.",
            details={"backends": resolved_backends},
        )

    if not resolved_backends:
        raise ValidationError(
            stage="profile",
            message="At least one detector backend must be selected.",
            details={},
        )

    return ResolvedProfileSelection(
        profile=profile,
        backends=resolved_backends,
        execution_mode=resolved_execution_mode,
    )


def profile_payload() -> list[dict[str, str | list[str]]]:
    return [
        {
            "name": profile.name,
            "description": profile.description,
            "default_backends": list(profile.default_backends),
            "execution_mode": profile.execution_mode,
        }
        for profile in PROFILE_REGISTRY.values()
    ]
