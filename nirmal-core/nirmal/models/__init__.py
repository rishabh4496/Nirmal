"""Local model weight discovery. Read-only; see ``kukkiri_weights`` for the contract."""

from .kukkiri_weights import (
    DOCUMENTED_KUKKIRI_MODELS_ROOT,
    DOCUMENTED_KUKKIRI_ROOT,
    RECOGNIZED_SUFFIXES,
    DiscoveryReport,
    PinnedArtifact,
    RejectedEntry,
    RootStatus,
    WeightCandidate,
    classify_candidate,
    discover_weights,
    pins_from_registry,
)

__all__ = [
    "DOCUMENTED_KUKKIRI_MODELS_ROOT",
    "RECOGNIZED_SUFFIXES",
    "DiscoveryReport",
    "PinnedArtifact",
    "RejectedEntry",
    "RootStatus",
    "WeightCandidate",
    "classify_candidate",
    "discover_weights",
    "pins_from_registry",
]
