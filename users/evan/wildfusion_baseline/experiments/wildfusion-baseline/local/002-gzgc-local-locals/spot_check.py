from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path


EXPECTED_COLUMNS = {
    frozenset({"megadescriptor-l-384"}): "none",
    frozenset({"megadescriptor-l-384", "disk-lightglue"}): "lg-disk",
    frozenset({"megadescriptor-l-384", "superpoint-lightglue"}): "lg-sp",
    frozenset({"megadescriptor-l-384", "aliked-lightglue"}): "lg-aliked",
    frozenset({"megadescriptor-l-384", "loftr"}): "loftr",
    frozenset(
        {
            "megadescriptor-l-384",
            "superpoint-lightglue",
            "disk-lightglue",
            "aliked-lightglue",
            "loftr",
        }
    ): "all",
}
ALLOWED_LOCAL_EXTRACTORS = {
    "superpoint-lightglue",
    "disk-lightglue",
    "aliked-lightglue",
    "loftr",
}


@dataclass
class Issue:
    level: str
    path: Path
    message: str


@dataclass
class Expectations:
    dataset: str
    dataset_slug: str
    priority: str
    calibration: str
    k: int
    budget: int
    train_ratio: float
    val_ratio_of_test: float
    split_seed: int
    use_bbox: bool
    mu_default: float


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value)


def _is_close(value: float, expected: float, tol: float = 1e-6) -> bool:
    return math.isclose(float(value), float(expected), rel_tol=tol, abs_tol=tol)


def _issue(level: str, path: Path, message: str) -> Issue:
    return Issue(level=level, path=path, message=message)


def _check_required(path: Path, data: dict, keys: list[str]) -> list[Issue]:
    missing = [key for key in keys if key not in data]
    if not missing:
        return []
    return [_issue("ERROR", path, f"Missing keys: {', '.join(missing)}")]


def _check_result(path: Path, data: dict, expected: Expectations) -> tuple[list[Issue], str | None]:
    issues: list[Issue] = []
    required = [
        "dataset",
        "dataset_slug",
        "priority_extractor",
        "calibrated_extractors",
        "calibration",
        "k",
        "B",
        "train_ratio",
        "val_ratio_of_test",
        "split_seed",
        "mu_default",
        "use_bbox",
        "bbox_enabled",
        "accuracy",
        "ece",
    ]
    issues.extend(_check_required(path, data, required))
    if any(issue.level == "ERROR" for issue in issues):
        return issues, None

    if data["dataset"] != expected.dataset:
        issues.append(_issue("ERROR", path, f"dataset={data['dataset']} expected {expected.dataset}"))
    if data["dataset_slug"] != expected.dataset_slug:
        issues.append(
            _issue("ERROR", path, f"dataset_slug={data['dataset_slug']} expected {expected.dataset_slug}")
        )
    if data["priority_extractor"] != expected.priority:
        issues.append(
            _issue("ERROR", path, f"priority_extractor={data['priority_extractor']} expected {expected.priority}")
        )
    if data["calibration"] != expected.calibration:
        issues.append(
            _issue("ERROR", path, f"calibration={data['calibration']} expected {expected.calibration}")
        )
    if int(data["k"]) != expected.k:
        issues.append(_issue("ERROR", path, f"k={data['k']} expected {expected.k}"))
    if data["B"] != expected.budget:
        issues.append(_issue("ERROR", path, f"B={data['B']} expected {expected.budget}"))
    if not _is_close(data["train_ratio"], expected.train_ratio):
        issues.append(
            _issue("ERROR", path, f"train_ratio={data['train_ratio']} expected {expected.train_ratio}")
        )
    if not _is_close(data["val_ratio_of_test"], expected.val_ratio_of_test):
        issues.append(
            _issue(
                "ERROR",
                path,
                f"val_ratio_of_test={data['val_ratio_of_test']} expected {expected.val_ratio_of_test}",
            )
        )
    if int(data["split_seed"]) != expected.split_seed:
        issues.append(_issue("ERROR", path, f"split_seed={data['split_seed']} expected {expected.split_seed}"))
    if not _is_close(data["mu_default"], expected.mu_default):
        issues.append(
            _issue("WARN", path, f"mu_default={data['mu_default']} expected {expected.mu_default}")
        )

    if bool(data["use_bbox"]) != expected.use_bbox:
        issues.append(_issue("ERROR", path, f"use_bbox={data['use_bbox']} expected {expected.use_bbox}"))
    if bool(data["bbox_enabled"]) != bool(data["use_bbox"]):
        issues.append(
            _issue(
                "ERROR",
                path,
                f"bbox_enabled={data['bbox_enabled']} does not match use_bbox={data['use_bbox']}",
            )
        )

    accuracy = data["accuracy"]
    if not _is_finite_number(accuracy):
        issues.append(_issue("ERROR", path, f"accuracy not finite: {accuracy}"))
    elif not (0.0 <= float(accuracy) <= 1.0):
        issues.append(_issue("ERROR", path, f"accuracy out of range [0,1]: {accuracy}"))

    ece = data["ece"]
    if not _is_finite_number(ece):
        issues.append(_issue("ERROR", path, f"ece not finite: {ece}"))
    elif not (0.0 <= float(ece) <= 1.0):
        issues.append(_issue("ERROR", path, f"ece out of range [0,1]: {ece}"))

    calibrated = data["calibrated_extractors"]
    if not isinstance(calibrated, list) or not calibrated:
        issues.append(_issue("ERROR", path, "calibrated_extractors is empty or not a list"))
        return issues, None

    if len(calibrated) != len(set(calibrated)):
        issues.append(_issue("ERROR", path, "calibrated_extractors contains duplicates"))
    if expected.priority not in calibrated:
        issues.append(_issue("ERROR", path, "priority extractor missing from calibrated_extractors"))

    unknown = [name for name in calibrated if name not in ALLOWED_LOCAL_EXTRACTORS and name != expected.priority]
    if unknown:
        issues.append(_issue("ERROR", path, f"unexpected calibrated_extractors: {', '.join(unknown)}"))

    column = EXPECTED_COLUMNS.get(frozenset(calibrated))
    if column is None:
        issues.append(_issue("WARN", path, "calibrated_extractors set does not match any expected column"))
    return issues, column


def _check_timing(result_path: Path, timing_path: Path, result_data: dict) -> list[Issue]:
    issues: list[Issue] = []
    if not timing_path.exists():
        issues.append(_issue("WARN", result_path, f"missing timing file: {timing_path.name}"))
        return issues

    timing_data = _load_json(timing_path)
    meta = timing_data.get("meta")
    if not isinstance(meta, dict):
        issues.append(_issue("ERROR", timing_path, "timing meta missing or invalid"))
        return issues

    output_path = meta.get("output_path")
    if output_path:
        output_name = Path(str(output_path)).name
        if output_name != result_path.name:
            issues.append(
                _issue(
                    "WARN",
                    timing_path,
                    f"timing output_path name {output_name} does not match {result_path.name}",
                )
            )

    for key in ("dataset", "dataset_slug", "priority_extractor"):
        if key in result_data and key in meta and result_data[key] != meta[key]:
            issues.append(
                _issue(
                    "WARN",
                    timing_path,
                    f"timing meta {key}={meta[key]} does not match result {result_data[key]}",
                )
            )

    total_wall = timing_data.get("total_wall_s")
    if total_wall is not None and not _is_finite_number(total_wall):
        issues.append(_issue("ERROR", timing_path, f"total_wall_s not finite: {total_wall}"))

    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description="Spot-check local matcher sweep artifacts for errors.")
    parser.add_argument("--artifacts-dir", default=None, help="Path to artifacts directory")
    parser.add_argument("--dataset", default="gzgc")
    parser.add_argument("--dataset-slug", default="giraffezebraid")
    parser.add_argument("--priority", default="megadescriptor-l-384")
    parser.add_argument("--calibration", default="isotonic")
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--budget", type=int, default=300)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio-of-test", type=float, default=0.5)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--mu-default", type=float, default=0.5)
    parser.add_argument("--no-bbox", action="store_true", help="Expect bbox to be disabled")
    parser.add_argument("--fail-on-warning", action="store_true")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    artifacts_dir = Path(args.artifacts_dir).expanduser() if args.artifacts_dir else script_dir / "artifacts"
    if not artifacts_dir.is_dir():
        print(f"Artifacts dir not found: {artifacts_dir}")
        sys.exit(1)

    expected = Expectations(
        dataset=args.dataset,
        dataset_slug=args.dataset_slug,
        priority=args.priority,
        calibration=args.calibration,
        k=args.k,
        budget=args.budget,
        train_ratio=args.train_ratio,
        val_ratio_of_test=args.val_ratio_of_test,
        split_seed=args.split_seed,
        use_bbox=not args.no_bbox,
        mu_default=args.mu_default,
    )

    result_paths = sorted(path for path in artifacts_dir.glob("*.json") if not path.name.endswith("_timing.json"))
    if not result_paths:
        print(f"No result JSONs found in {artifacts_dir}")
        sys.exit(1)

    issues: list[Issue] = []
    columns_found: dict[str, list[Path]] = {}
    for result_path in result_paths:
        data = _load_json(result_path)
        result_issues, column = _check_result(result_path, data, expected)
        issues.extend(result_issues)
        if column:
            columns_found.setdefault(column, []).append(result_path)
        timing_path = result_path.with_name(f"{result_path.stem}_timing.json")
        issues.extend(_check_timing(result_path, timing_path, data))

    expected_columns = set(EXPECTED_COLUMNS.values())
    missing = sorted(expected_columns.difference(columns_found))
    if missing:
        issues.append(
            _issue(
                "WARN",
                artifacts_dir,
                f"missing expected columns: {', '.join(missing)}",
            )
        )

    duplicates = {name: paths for name, paths in columns_found.items() if len(paths) > 1}
    for name, paths in duplicates.items():
        joined = ", ".join(p.name for p in paths)
        issues.append(_issue("WARN", artifacts_dir, f"duplicate column {name}: {joined}"))

    error_count = sum(1 for issue in issues if issue.level == "ERROR")
    warn_count = sum(1 for issue in issues if issue.level == "WARN")

    if issues:
        for issue in issues:
            print(f"[{issue.level}] {issue.path}: {issue.message}")
    else:
        print("No issues found.")

    print(f"Checked {len(result_paths)} result files. Errors: {error_count}. Warnings: {warn_count}.")

    if error_count > 0 or (warn_count > 0 and args.fail_on_warning):
        sys.exit(1)


if __name__ == "__main__":
    main()
