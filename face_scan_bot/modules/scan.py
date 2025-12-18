import json
from pathlib import Path
from typing import Dict, List

import cv2
from tqdm import tqdm

from .faces import FaceDetector
from .ffmpeg_reader import FFmpegDecodeError, FFProbeError, iter_frames, probe_media
from .match import MatchResult, Template, load_template, match_embeddings
from .tracker import Tracker
from .utils import ensure_dir, sanitized_id


class ScanError(RuntimeError):
    pass


def _write_jsonl(path: Path, record: Dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_template_for_user(user_id: str, base_dir: str | Path) -> Template:
    template_path = Path(base_dir) / user_id / "template.json"
    if not template_path.exists():
        raise ScanError(f"템플릿을 찾을 수 없습니다: {template_path}")
    return load_template(template_path)


def process_input(
    source: str,
    detector: FaceDetector,
    template: Template,
    run_dir: Path,
    fps: float,
    topk: int,
    min_track_frames: int,
    save_crops: bool,
    crop_max: int,
    threshold_low: float | None,
    threshold_high: float | None,
    min_samples_high: int,
) -> Dict:
    tracker = Tracker(iou_threshold=0.3, max_missed=int(fps), topk=topk, save_crop=save_crops)
    num_frames = 0
    duration_estimate = None
    try:
        probe = probe_media(source)
        duration_estimate = probe.duration
    except FFProbeError:
        duration_estimate = None

    try:
        for frame, ts in iter_frames(source, fps=fps):
            detections = detector.detect(frame)
            tracker.update(detections, ts, frame if save_crops else None)
            num_frames += 1
    except (FFProbeError, FFmpegDecodeError) as exc:
        raise ScanError(str(exc))

    tracks = tracker.finalize(min_track_frames)
    matches = []
    best_score = None
    best_decision = "LOW"

    evidence_dir = run_dir / "evidence"
    for track in tracks:
        match_res: MatchResult = match_embeddings(
            track.embeddings(),
            template,
            threshold_low=threshold_low,
            threshold_high=threshold_high,
            top_k=topk,
            min_samples_high=min_samples_high,
        )
        crop_files: List[str] = []
        if save_crops:
            input_dir = evidence_dir / sanitized_id(source)
            ensure_dir(input_dir)
            for idx, sample in enumerate(track.samples[:crop_max]):
                if sample.crop is None:
                    continue
                crop_path = input_dir / f"track_{track.track_id}_{idx}.jpg"
                cv2.imwrite(str(crop_path), sample.crop)
                crop_files.append(str(crop_path.relative_to(run_dir)))
        matches.append(
            {
                "track_id": track.track_id,
                "score": match_res.score,
                "decision": match_res.decision,
                "timestamps": track.timestamps(),
                "num_samples": len(track.samples),
                "quality_max": max(s.quality for s in track.samples),
                "stats": match_res.stats,
                "crops": crop_files,
            }
        )
        if best_score is None or match_res.score > best_score:
            best_score = match_res.score
            best_decision = match_res.decision

    return {
        "input": source,
        "status": "ok",
        "duration_estimate": duration_estimate,
        "num_frames_processed": num_frames,
        "num_tracks": len(tracks),
        "best_score": best_score,
        "best_decision": best_decision,
        "matches": matches,
    }


def scan_sources(
    user_id: str,
    url_file: str | Path,
    out_dir: str | Path,
    template_dir: str | Path,
    fps: float = 2.0,
    topk: int = 10,
    min_track_frames: int = 5,
    save_crops: bool = False,
    crop_max: int = 3,
    threshold_low: float | None = None,
    threshold_high: float | None = None,
    max_inputs: int | None = None,
    min_samples_high: int = 3,
) -> Path:
    run_dir = Path(out_dir)
    ensure_dir(run_dir)
    results_path = run_dir / "results.jsonl"
    errors_path = run_dir / "errors.jsonl"
    for path in [results_path, errors_path]:
        path.write_text("", encoding="utf-8")

    template = load_template_for_user(user_id, base_dir=template_dir)
    detector = FaceDetector()

    with Path(url_file).open("r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    if max_inputs is not None:
        lines = lines[:max_inputs]

    for src in tqdm(lines, desc="비디오 스캔"):
        try:
            result = process_input(
                source=src,
                detector=detector,
                template=template,
                run_dir=run_dir,
                fps=fps,
                topk=topk,
                min_track_frames=min_track_frames,
                save_crops=save_crops,
                crop_max=crop_max,
                threshold_low=threshold_low,
                threshold_high=threshold_high,
                min_samples_high=min_samples_high,
            )
            _write_jsonl(results_path, result)
        except ScanError as exc:
            _write_jsonl(errors_path, {"input": src, "error": str(exc)})

    return run_dir
