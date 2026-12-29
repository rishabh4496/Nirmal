"""Stage 3 frame-pair verification primitives.

Thresholds in this module are provisional. They must be calibrated against
measured source/restored pairs before a result can gate production work.
"""

from .stage import (
    CheckStatus,
    MetricCheck,
    ResidualBlockDetector,
    RetryRecommendation,
    VerificationResult,
    VerificationStatus,
    verify_frame_pairs,
)

__all__ = [
    "CheckStatus",
    "MetricCheck",
    "ResidualBlockDetector",
    "RetryRecommendation",
    "VerificationResult",
    "VerificationStatus",
    "verify_frame_pairs",
]
