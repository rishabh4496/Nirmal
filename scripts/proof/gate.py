"""Proof gate CLI for the restoration verification lane (P2-6).

Runs ``proof_real.evaluate`` on one or more ``(source, restored)`` pairs and,
optionally, on a rejected negative-control output. The negative control must
FAIL all three calibration checks, otherwise the gate itself is not trusted:

  * a seam check (``region.*.seam``) fails
  * a smear check (``region.face*.smear``) fails
  * the torso coverage check (``region.torso_blur.coverage``) fails

Usage (from the repository root)::

    python -m scripts.proof.gate \\
        --pair SOURCE.mp4 RESTORED.mp4 [SIDECAR.json] \\
        --negative-control SOURCE.mp4 KIYO_V4_OUTPUT.mp4 [SIDECAR.json] \\
        --out-dir .temp/proof/gate

Exit codes: 0 = every pair passes and the negative control is rejected;
1 = a proof or calibration check failed; 2 = usage error.

This module imports nothing from ``nirmal``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from . import DEFAULT_WORK_ROOT
    from . import proof_real
except ImportError:  # executed as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from proof import DEFAULT_WORK_ROOT  # type: ignore
    from proof import proof_real  # type: ignore

SCHEMA = "nirmal-proof-gate/1"
TORSO_COVERAGE_KEY = "region.torso_blur.coverage"


def assert_negative_control(report: Mapping[str, Any]) -> dict[str, Any]:
    """True only when the rejected output fails seam, smear and torso coverage."""
    checks = report.get("checks", {})
    seam_failed = sorted(
        k for k, v in checks.items() if k.startswith("region.") and k.endswith(".seam") and not v.get("pass")
    )
    smear_failed = sorted(
        k for k, v in checks.items() if k.startswith("region.") and k.endswith(".smear") and not v.get("pass")
    )
    torso_check = checks.get(TORSO_COVERAGE_KEY)
    torso_failed = torso_check is not None and not torso_check.get("pass")
    ok = bool(seam_failed) and bool(smear_failed) and torso_failed
    return {
        "pass": ok,
        "seam_failed": seam_failed,
        "smear_failed": smear_failed,
        "torso_coverage_failed": torso_failed,
        "requirement": "negative control must fail seam, smear and torso coverage",
    }


def _parse_group(values: Sequence[str] | None, flag: str) -> tuple[Path, Path, Path | None] | None:
    if not values:
        return None
    if len(values) not in (2, 3):
        raise SystemExit(f"{flag} takes SOURCE RESTORED [SIDECAR], got {len(values)} values")
    sidecar = Path(values[2]) if len(values) == 3 else None
    return Path(values[0]), Path(values[1]), sidecar


def _label(path: Path) -> str:
    return path.stem.replace(".", "_")


def run_gate(
    pairs: Sequence[tuple[Path, Path, Path | None]],
    negative: tuple[Path, Path, Path | None] | None,
    out_dir: Path,
    *,
    sample_stride: int = 1,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pair_results: list[dict[str, Any]] = []
    for source, restored, sidecar in pairs:
        label = _label(restored)
        pair_dir = out_dir / label
        report = proof_real.evaluate(source, restored, sidecar=sidecar, out_dir=pair_dir, sample_stride=sample_stride)
        pair_results.append({
            "label": label,
            "source": str(source),
            "restored": str(restored),
            "pass": report["pass"],
            "failed_checks": report["failed_checks"],
            "report": str(pair_dir / "proof_report.json"),
            "contact_sheet": report["contact_sheet"],
        })

    negative_result: dict[str, Any] | None = None
    if negative is not None:
        n_source, n_restored, n_sidecar = negative
        label = _label(n_restored)
        pair_dir = out_dir / f"negative_control_{label}"
        report = proof_real.evaluate(n_source, n_restored, sidecar=n_sidecar, out_dir=pair_dir, sample_stride=sample_stride)
        calibration = assert_negative_control(report)
        negative_result = {
            "label": label,
            "restored": str(n_restored),
            "rejected_as_expected": calibration["pass"],
            "calibration": calibration,
            "failed_checks": report["failed_checks"],
            "report": str(pair_dir / "proof_report.json"),
            "contact_sheet": report["contact_sheet"],
        }

    all_pairs_pass = all(p["pass"] for p in pair_results) if pair_results else False
    negative_ok = True if negative_result is None else negative_result["rejected_as_expected"]
    gate = {
        "schema": SCHEMA,
        "pass": bool(all_pairs_pass and negative_ok),
        "pairs": pair_results,
        "negative_control": negative_result,
    }
    (out_dir / "gate_report.json").write_text(json.dumps(gate, indent=2, sort_keys=True), encoding="utf-8")
    return gate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Un-cheatable restoration proof gate (P2-6).")
    parser.add_argument(
        "--pair", action="append", nargs="+", metavar="ARG",
        help="SOURCE RESTORED [SIDECAR]; repeat for several pairs",
    )
    parser.add_argument(
        "--negative-control", nargs="+", metavar="ARG",
        help="SOURCE REJECTED_OUTPUT [SIDECAR]; the output must fail seam, smear and torso coverage",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_WORK_ROOT / "gate")
    parser.add_argument("--sample-stride", type=int, default=1)
    args = parser.parse_args(argv)

    if not args.pair:
        parser.error("at least one --pair SOURCE RESTORED is required")
    try:
        pairs = [_parse_group(group, "--pair") for group in args.pair]
        negative = _parse_group(args.negative_control, "--negative-control")
    except SystemExit as exc:
        parser.error(str(exc))
    for source, restored, sidecar in [p for p in pairs if p is not None] + ([negative] if negative else []):
        for path in (source, restored, sidecar):
            if path is not None and not Path(path).exists():
                parser.error(f"file not found: {path}")

    gate = run_gate([p for p in pairs if p is not None], negative, args.out_dir, sample_stride=args.sample_stride)
    summary = {
        "pass": gate["pass"],
        "pairs": [{"label": p["label"], "pass": p["pass"], "failed_checks": p["failed_checks"]} for p in gate["pairs"]],
        "negative_control": None if gate["negative_control"] is None else {
            "rejected_as_expected": gate["negative_control"]["rejected_as_expected"],
            "calibration": gate["negative_control"]["calibration"],
        },
        "gate_report": str(args.out_dir / "gate_report.json"),
    }
    print(json.dumps(summary, indent=2))
    return 0 if gate["pass"] else 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
