"""Python mirror of ``holler-common/src/revision_contract.rs`` revision-v1."""

from __future__ import annotations

REVISION_CONTRACT_VERSION = "revision-v1"

_REGISTER_DESCRIPTIONS = {
    "rhythmic": (
        "Rhythmic register: prose with strong cadence, parallel constructions, repetition as "
        "structural device, polysyndeton, staccato fragments alternating with long accumulative "
        "sentences. Think literary-speculative's measured pacing, layered-density."
    ),
    "spare": (
        "Spare register: stripped-down declarative prose, short sentences, concrete nouns, "
        "active verbs, minimal modification. Data and observation over interpretation. Think "
        "spare-declarative compression, physical-direct prose."
    ),
    "dialogue": (
        "Dialogue register: naturalistic speech patterns, attribution integrated with physical "
        "action, subtext carried by what is NOT said. Preserve all quotation marks and formatting "
        "exactly. Do NOT wrap narration in quotes."
    ),
    "complex": (
        "Complex register: dense subordinate clauses, Latinate vocabulary, interior "
        "consciousness, multiple embedded perspectives within single sentences. Think unreliable "
        "surfaces, hard-SF's philosophical patience."
    ),
    "exclamatory": (
        "Exclamatory register: compressed impact, short sharp sentences, strong verbs, emotional "
        "detonation through restraint then release. Think O'Connor's grotesque precision, "
        "Tiptree's scientific devastation."
    ),
}
_FALLBACK_DESCRIPTION = "Rewrite to improve prose quality while preserving voice."
_INSTRUCTION = (
    "Rewrite the following paragraph in this register. Preserve all meaning, plot content, "
    "character actions, and factual details. The rewritten paragraph must be COMPLETE -- do not "
    "truncate or cut short. Output ONLY the rewritten paragraph, no commentary."
)


def register_description(register: str, explicit_description: str | None = None) -> str:
    if explicit_description is not None and explicit_description.strip():
        return explicit_description.strip()
    return _REGISTER_DESCRIPTIONS.get(register, _FALLBACK_DESCRIPTION)


def revision_system_with_description(
    register: str,
    explicit_description: str | None,
    runtime_constraints: str | None = None,
) -> str:
    """Mirror Rust's description-aware builder exactly."""

    prompt = f"{register_description(register, explicit_description)}\n\n{_INSTRUCTION}"
    if runtime_constraints is not None and runtime_constraints.strip():
        prompt += "\n\nRUNTIME STORY CONSTRAINTS (preserve; do not mention):\n"
        prompt += runtime_constraints.strip()
    return prompt


def revision_system(register: str, runtime_constraints: str | None = None) -> str:
    return revision_system_with_description(register, None, runtime_constraints)


def revision_envelope_with_description(
    register: str,
    explicit_description: str | None,
    input_text: str,
    runtime_constraints: str | None = None,
) -> dict[str, str]:
    return {
        "contract_version": REVISION_CONTRACT_VERSION,
        "system": revision_system_with_description(
            register, explicit_description, runtime_constraints
        ),
        "user": input_text,
    }


def revision_envelope(
    register: str, input_text: str, runtime_constraints: str | None = None
) -> dict[str, str]:
    return revision_envelope_with_description(register, None, input_text, runtime_constraints)


def training_messages(register: str, input_text: str, target_text: str) -> list[dict[str, str]]:
    envelope = revision_envelope(register, input_text)
    return [
        {"role": "system", "content": envelope["system"]},
        {"role": "user", "content": envelope["user"]},
        {"role": "assistant", "content": target_text},
    ]


def training_messages_with_description(
    register: str,
    explicit_description: str | None,
    input_text: str,
    target_text: str,
) -> list[dict[str, str]]:
    """Mirror ``holler_common::training_messages_with_description`` argument order."""

    envelope = revision_envelope_with_description(register, explicit_description, input_text)
    return [
        {"role": "system", "content": envelope["system"]},
        {"role": "user", "content": envelope["user"]},
        {"role": "assistant", "content": target_text},
    ]


__all__ = [
    "REVISION_CONTRACT_VERSION",
    "register_description",
    "revision_envelope",
    "revision_envelope_with_description",
    "revision_system",
    "revision_system_with_description",
    "training_messages",
    "training_messages_with_description",
]
