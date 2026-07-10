"""Batch-evaluate video detector accuracy on labeled real/fake samples."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from utils.mmcv_compat import apply_mmcv_compat

apply_mmcv_compat()

from models.video_detector import VideoDetector

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


@dataclass
class SampleResult:
    file: str
    true_label: str
    predicted_label: str
    confidence: float
    correct: bool
    processing_time: float
    error: str | None = None


def _collect_videos(directory: Path, limit: int | None = None) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    files = [
        path
        for path in sorted(directory.iterdir())
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]
    if limit and len(files) > limit:
        files = files[:limit]
    return files


def _compute_metrics(results: list[SampleResult]) -> dict[str, float | int]:
    evaluated = [r for r in results if r.error is None]
    failed = [r for r in results if r.error is not None]
    total = len(evaluated)
    correct = sum(1 for r in evaluated if r.correct)

    tp = sum(1 for r in evaluated if r.true_label == "Fake" and r.predicted_label == "Fake")
    tn = sum(1 for r in evaluated if r.true_label == "Real" and r.predicted_label == "Real")
    fp = sum(1 for r in evaluated if r.true_label == "Real" and r.predicted_label == "Fake")
    fn = sum(1 for r in evaluated if r.true_label == "Fake" and r.predicted_label == "Real")

    accuracy = correct / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "total_files": len(results),
        "evaluated": total,
        "failed": len(failed),
        "correct": correct,
        "incorrect": total - correct,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "avg_processing_time": (
            sum(r.processing_time for r in evaluated) / total if total else 0.0
        ),
    }


def _evaluate_folder(
    detector: VideoDetector,
    directory: Path,
    true_label: str,
    limit: int | None = None,
) -> list[SampleResult]:
    results: list[SampleResult] = []
    videos = _collect_videos(directory, limit)

    for video_path in videos:
        start = time.perf_counter()
        try:
            prediction = detector.predict(video_path)
            elapsed = time.perf_counter() - start
            predicted_label = str(prediction["label"])
            confidence = float(prediction["confidence"])
            results.append(
                SampleResult(
                    file=video_path.name,
                    true_label=true_label,
                    predicted_label=predicted_label,
                    confidence=confidence,
                    correct=predicted_label == true_label,
                    processing_time=elapsed,
                )
            )
            status = "OK" if predicted_label == true_label else "MISS"
            print(
                f"[{status}] {true_label:4} -> {predicted_label:4} "
                f"({confidence * 100:.1f}%) | {video_path.name} | {elapsed:.1f}s"
            )
        except Exception as exc:  # pylint: disable=broad-except
            elapsed = time.perf_counter() - start
            results.append(
                SampleResult(
                    file=video_path.name,
                    true_label=true_label,
                    predicted_label="Error",
                    confidence=0.0,
                    correct=False,
                    processing_time=elapsed,
                    error=str(exc),
                )
            )
            print(f"[ERR] {video_path.name}: {exc}")

    return results


def _write_reports(
    output_dir: Path,
    results: list[SampleResult],
    metrics: dict[str, float | int],
    real_dir: Path,
    fake_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"video_eval_{timestamp}.csv"
    json_path = output_dir / f"video_eval_{timestamp}.json"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "file",
                "true_label",
                "predicted_label",
                "confidence",
                "correct",
                "processing_time",
                "error",
            ],
        )
        writer.writeheader()
        for row in results:
            writer.writerow(asdict(row))

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "real_dir": str(real_dir.resolve()),
        "fake_dir": str(fake_dir.resolve()),
        "metrics": metrics,
        "results": [asdict(row) for row in results],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return csv_path, json_path


def _print_summary(metrics: dict[str, float | int]) -> None:
    print("\n" + "=" * 60)
    print("VIDEO DETECTOR EVALUATION REPORT")
    print("=" * 60)
    print(f"Total files      : {metrics['total_files']}")
    print(f"Evaluated        : {metrics['evaluated']}")
    print(f"Failed           : {metrics['failed']}")
    print(f"Correct          : {metrics['correct']}")
    print(f"Incorrect        : {metrics['incorrect']}")
    print(f"Accuracy         : {metrics['accuracy'] * 100:.2f}%")
    print(f"Precision (Fake) : {metrics['precision'] * 100:.2f}%")
    print(f"Recall (Fake)    : {metrics['recall'] * 100:.2f}%")
    print(f"F1 Score         : {metrics['f1'] * 100:.2f}%")
    print(f"Specificity (Real): {metrics['specificity'] * 100:.2f}%")
    print("-" * 60)
    print(f"True Positives   : {metrics['true_positives']}")
    print(f"True Negatives   : {metrics['true_negatives']}")
    print(f"False Positives  : {metrics['false_positives']}")
    print(f"False Negatives  : {metrics['false_negatives']}")
    print(f"Avg time/file    : {metrics['avg_processing_time']:.2f}s")
    print("=" * 60)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate video detector on labeled samples.")
    parser.add_argument("--real-dir", required=True, help="Folder with authentic videos")
    parser.add_argument("--fake-dir", required=True, help="Folder with deepfake videos")
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "eval_reports"),
        help="Where to save CSV/JSON reports",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of samples per folder")
    args = parser.parse_args()

    real_dir = Path(args.real_dir).expanduser().resolve()
    fake_dir = Path(args.fake_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    real_videos = _collect_videos(real_dir, args.limit)
    fake_videos = _collect_videos(fake_dir, args.limit)
    if not real_videos:
        print(f"No video files found in real directory: {real_dir}", file=sys.stderr)
        return 1
    if not fake_videos:
        print(f"No video files found in fake directory: {fake_dir}", file=sys.stderr)
        return 1

    print(f"Real samples: {len(real_videos)} from {real_dir}")
    print(f"Fake samples: {len(fake_videos)} from {fake_dir}")
    print("Loading FakeFormer video detector...\n")

    detector = VideoDetector()
    results: list[SampleResult] = []
    results.extend(_evaluate_folder(detector, real_dir, "Real", args.limit))
    results.extend(_evaluate_folder(detector, fake_dir, "Fake", args.limit))

    metrics = _compute_metrics(results)
    csv_path, json_path = _write_reports(output_dir, results, metrics, real_dir, fake_dir)
    _print_summary(metrics)
    print(f"\nDetailed CSV : {csv_path}")
    print(f"Detailed JSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
