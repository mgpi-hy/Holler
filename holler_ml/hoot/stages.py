"""The versioned HOOT stage graph.

The enum is the stable operator vocabulary.  ``DEFAULT_STAGE_ORDER`` is a
topological order and intentionally puts the work-grouped split before any
learned fitting, even though the enum retains the order from the original
pipeline specification.
"""

from __future__ import annotations

from enum import Enum


class Stage(str, Enum):
    CORPUS_EXPORT = "corpus-export"
    STYLOMETRY = "stylometry"
    EMBEDDING = "embedding"
    SPLIT = "split"
    CLUSTERING = "clustering"
    PACING = "pacing"
    BEATS = "beats"
    MIRROR_PREPARE = "mirror-prepare"
    MIRROR_GENERATE = "mirror-generate"
    MIRROR_VALIDATE = "mirror-validate"
    MIRROR_ASSEMBLE = "mirror-assemble"
    LORA_TRAIN = "lora-train"
    VALIDATE = "validate"
    RUNTIME_BUNDLE = "runtime-bundle"

    @classmethod
    def parse(cls, value: str | Stage) -> Stage:
        """Parse the stable name, accepting only documented migration aliases."""

        if isinstance(value, cls):
            return value
        normalized = value.strip().lower().replace("_", "-")
        aliases = {
            "synth": cls.MIRROR_GENERATE,
            "train": cls.LORA_TRAIN,
        }
        if normalized in aliases:
            return aliases[normalized]
        try:
            return cls(normalized)
        except ValueError as exc:
            choices = ", ".join(stage.value for stage in cls)
            raise ValueError(f"unknown HOOT stage {value!r}; choose one of: {choices}") from exc


STAGE_DEPENDENCIES: dict[Stage, tuple[Stage, ...]] = {
    Stage.CORPUS_EXPORT: (),
    Stage.SPLIT: (Stage.CORPUS_EXPORT,),
    Stage.STYLOMETRY: (Stage.CORPUS_EXPORT, Stage.SPLIT),
    Stage.EMBEDDING: (Stage.CORPUS_EXPORT, Stage.SPLIT),
    Stage.CLUSTERING: (Stage.SPLIT, Stage.STYLOMETRY, Stage.EMBEDDING),
    Stage.PACING: (Stage.SPLIT, Stage.STYLOMETRY),
    Stage.BEATS: (Stage.SPLIT, Stage.CORPUS_EXPORT),
    Stage.MIRROR_PREPARE: (
        Stage.SPLIT,
        Stage.CLUSTERING,
        Stage.PACING,
        Stage.BEATS,
    ),
    Stage.MIRROR_GENERATE: (Stage.MIRROR_PREPARE,),
    Stage.MIRROR_VALIDATE: (Stage.MIRROR_GENERATE,),
    Stage.MIRROR_ASSEMBLE: (Stage.MIRROR_VALIDATE,),
    Stage.LORA_TRAIN: (Stage.MIRROR_ASSEMBLE,),
    Stage.VALIDATE: (Stage.LORA_TRAIN,),
    Stage.RUNTIME_BUNDLE: (
        Stage.VALIDATE,
        Stage.CLUSTERING,
        Stage.PACING,
        Stage.BEATS,
    ),
}


DEFAULT_STAGE_ORDER: tuple[Stage, ...] = (
    Stage.CORPUS_EXPORT,
    Stage.SPLIT,
    Stage.STYLOMETRY,
    Stage.EMBEDDING,
    Stage.CLUSTERING,
    Stage.PACING,
    Stage.BEATS,
    Stage.MIRROR_PREPARE,
    Stage.MIRROR_GENERATE,
    Stage.MIRROR_VALIDATE,
    Stage.MIRROR_ASSEMBLE,
    Stage.LORA_TRAIN,
    Stage.VALIDATE,
    Stage.RUNTIME_BUNDLE,
)


PAID_STAGES: frozenset[Stage] = frozenset(
    {Stage.BEATS, Stage.MIRROR_GENERATE, Stage.LORA_TRAIN, Stage.VALIDATE}
)


def validate_stage_order(stages: tuple[Stage, ...]) -> None:
    """Reject duplicates and dependency inversions in a configured order.

    A dependency may be omitted when an operator intends to consume a verified
    prebuilt artifact.  If both stages are present, however, the dependency
    must precede its consumer.
    """

    if len(stages) != len(set(stages)):
        raise ValueError("stages contains a duplicate stage")
    positions = {stage: index for index, stage in enumerate(stages)}
    for stage, dependencies in STAGE_DEPENDENCIES.items():
        if stage not in positions:
            continue
        for dependency in dependencies:
            if dependency in positions and positions[dependency] > positions[stage]:
                raise ValueError(
                    f"stage {stage.value!r} appears before dependency {dependency.value!r}"
                )


def select_stages(
    stages: tuple[Stage, ...],
    *,
    from_stage: Stage | str | None = None,
    only: Stage | str | None = None,
    through: Stage | str | None = None,
) -> tuple[Stage, ...]:
    """Select a contiguous suffix/prefix or one isolated stage."""

    requested = sum(value is not None for value in (from_stage, only, through))
    if requested > 1:
        raise ValueError("use only one of --from, --only, or --through")

    def locate(value: Stage | str) -> int:
        stage = Stage.parse(value)
        try:
            return stages.index(stage)
        except ValueError as exc:
            raise ValueError(f"stage {stage.value!r} is not enabled by this configuration") from exc

    if only is not None:
        return (stages[locate(only)],)
    if from_stage is not None:
        return stages[locate(from_stage) :]
    if through is not None:
        return stages[: locate(through) + 1]
    return stages
