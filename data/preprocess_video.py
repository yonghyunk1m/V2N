"""
data/preprocess_video.py — Raw PianoVAM videos → JPEG-based HDF5 conversion.

Converts raw PianoVAM videos into an efficient HDF5 format using
JPEG-encoded frames for lazy loading.

Key features:
- OpenCV grab/retrieve for FPS downsampling without temporary files
- Multiprocessing for parallel video processing
- JPEG bytes per frame (efficient storage & lazy loading)
- Perspective transform using 4-corner points from metadata
- Configurable resolution, FPS, grayscale, bottom margin

Called from run.py:
    from data.preprocess_video import preprocess_video
    preprocess_video(cfg.preprocess.video, cfg.data_dir)

Standalone:
    python -m data.preprocess_video data_dir=/path/to/PianoVAM_v1.1
"""

import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import cv2
import h5py
import hydra
import numpy as np
from tqdm import tqdm

# Valid / excluded splits
VALID_SPLITS = {"train", "ext-train", "valid", "test"}
EXCLUDED_SPLITS = {"special(blurry)", "special(4hands)"}


@dataclass
class VideoProcessResult:
    """Result of processing a single video."""
    record_time: str
    frames: list[bytes]
    duration: float
    actual_fps: float
    tsv_path: str


# ---------------------------------------------------------------------------
# Video processing core
# ---------------------------------------------------------------------------

def parse_point(point_str: str) -> tuple[int, int]:
    """Convert a string 'x, y' into a tuple (int(x), int(y))."""
    x_str, y_str = point_str.split(",")
    return int(x_str.strip()), int(y_str.strip())


def get_perspective_transform(
    record: dict,
    target_width: int,
    target_height: int,
    bottom_margin: int = 0,
) -> np.ndarray:
    """
    Create perspective transform matrix from 4 corner points.

    Args:
        record: Metadata record containing Point_LT, Point_RT, Point_RB, Point_LB
        target_width: Target output width
        target_height: Target output height
        bottom_margin: Additional pixels to include below the keyboard
    """
    pt_lt = parse_point(record["Point_LT"])
    pt_rt = parse_point(record["Point_RT"])
    pt_rb = parse_point(record["Point_RB"])
    pt_lb = parse_point(record["Point_LB"])

    src_pts = np.array([
        pt_lt,
        pt_rt,
        [pt_rb[0], pt_rb[1] + bottom_margin],
        [pt_lb[0], pt_lb[1] + bottom_margin],
    ], dtype=np.float32)

    dst_pts = np.array([
        [0, 0],
        [target_width - 1, 0],
        [target_width - 1, target_height - 1],
        [0, target_height - 1],
    ], dtype=np.float32)

    return cv2.getPerspectiveTransform(src_pts, dst_pts)


def process_video_opencv_grab_retrieve(
    video_path: str,
    record: dict,
    target_width: int,
    target_height: int,
    target_fps: int,
    bottom_margin: int = 0,
    grayscale: bool = True,
    jpeg_quality: int = 95,
) -> tuple[list[bytes], float, float]:
    """
    Process video using OpenCV grab/retrieve for FPS conversion without temporary files.

    Returns:
        frames: List of JPEG-encoded frame bytes
        duration: Video duration in seconds (derived from extracted frames / fps)
        actual_fps: The configured target FPS
    """
    if target_fps <= 0:
        raise ValueError(f"target_fps must be > 0, got {target_fps}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    try:
        fps_in = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps_in) or fps_in <= 0:
            raise RuntimeError(f"Invalid input FPS (CAP_PROP_FPS={fps_in}) for {video_path}")
        if fps_in + 1e-6 < float(target_fps):
            raise RuntimeError(
                f"Input FPS ({fps_in}) < target FPS ({target_fps}) for {video_path}. "
                "Only downsampling is supported."
            )

        M = get_perspective_transform(record, target_width, target_height, bottom_margin)

        frames: list[bytes] = []
        index_in = -1
        index_out = -1

        while True:
            ok = cap.grab()
            if not ok:
                break
            index_in += 1

            out_due = int(index_in / fps_in * float(target_fps))
            if out_due > index_out:
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    raise RuntimeError(f"Failed to retrieve frame at index_in={index_in} from {video_path}")
                index_out += 1

                warped = cv2.warpPerspective(frame, M, (target_width, target_height))
                if warped is None:
                    raise RuntimeError(f"warpPerspective returned None for {video_path} at index_in={index_in}")

                if grayscale:
                    warped = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

                ok, encoded = cv2.imencode(
                    ".jpg", warped, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)]
                )
                if not ok or encoded is None:
                    raise RuntimeError(f"imencode failed for {video_path} at index_in={index_in}")
                frames.append(encoded.tobytes())

        if not frames:
            raise RuntimeError(f"No frames extracted from {video_path}")

        duration = len(frames) / float(target_fps)
        return frames, duration, float(target_fps)
    finally:
        cap.release()


def _process_single_video(args: tuple) -> VideoProcessResult:
    """Worker function for multiprocessing."""
    record_time, record, video_path, tsv_path, config = args

    frames, duration, actual_fps = process_video_opencv_grab_retrieve(
        video_path=video_path,
        record=record,
        target_width=config["target_width"],
        target_height=config["target_height"],
        target_fps=config["target_fps"],
        bottom_margin=config["bottom_margin"],
        grayscale=config["grayscale"],
        jpeg_quality=config["jpeg_quality"],
    )

    return VideoProcessResult(
        record_time=record_time,
        frames=frames,
        duration=duration,
        actual_fps=actual_fps,
        tsv_path=tsv_path,
    )


# ---------------------------------------------------------------------------
# HDF5 example / sanity check
# ---------------------------------------------------------------------------

def _decode_jpeg_bytes_cv2(jpeg_bytes: np.ndarray, grayscale: bool) -> np.ndarray:
    """Decode a JPEG byte array (uint8) into an image array using OpenCV."""
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    img = cv2.imdecode(jpeg_bytes, flag)
    if img is None:
        raise RuntimeError("cv2.imdecode returned None")
    return img


def save_example_from_hdf5(
    hdf5_path: Path,
    record_time: str,
    out_dir: Path,
    fps: float,
    max_frames: int = 75,
) -> None:
    """Save first frame as PNG + short MP4 clip for sanity check."""
    out_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(hdf5_path, "r") as hf:
        grayscale = bool(hf.attrs.get("grayscale", True))
        frames_ds = hf[record_time]["frames"]
        n_frames = int(frames_ds.shape[0])
        n_write = min(max_frames, n_frames)
        if n_write <= 0:
            return

        b0 = np.asarray(frames_ds[0], dtype=np.uint8)
        img0 = _decode_jpeg_bytes_cv2(b0, grayscale=grayscale)

        cv2.imwrite(str(out_dir / f"{record_time}_frame000.png"), img0)

        h, w = img0.shape[:2]
        first_bgr = cv2.cvtColor(img0, cv2.COLOR_GRAY2BGR) if grayscale else img0

        mp4_path = out_dir / f"{record_time}_clip.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(mp4_path), fourcc, float(fps), (w, h))

        try:
            writer.write(first_bgr)
            for i in range(1, n_write):
                bi = np.asarray(frames_ds[i], dtype=np.uint8)
                imgi = _decode_jpeg_bytes_cv2(bi, grayscale=grayscale)
                if grayscale:
                    imgi = cv2.cvtColor(imgi, cv2.COLOR_GRAY2BGR)
                writer.write(imgi)
        finally:
            writer.release()


# ---------------------------------------------------------------------------
# Metadata & split helpers
# ---------------------------------------------------------------------------

def load_metadata(metadata_path: str) -> dict:
    """Load metadata JSON → dict keyed by record_time."""
    with open(metadata_path, "r") as f:
        metadata = json.load(f)

    records = {}
    for _idx, record in metadata.items():
        record_time = record.get("record_time")
        if record_time:
            records[record_time] = record
    return records


def filter_records_by_split(
    records: dict,
    valid_splits: set,
    debug: bool = False,
) -> dict[str, list[str]]:
    """Group record_times by split."""
    split_records: dict[str, list[str]] = defaultdict(list)

    for record_time, record in records.items():
        split = record.get("split", "unknown")
        if split in EXCLUDED_SPLITS:
            continue
        if split in valid_splits:
            split_records[split].append(record_time)

    if debug:
        for split in split_records:
            split_records[split] = split_records[split][:1]

    return dict(split_records)


# ---------------------------------------------------------------------------
# Per-split processing → HDF5
# ---------------------------------------------------------------------------

def process_split(
    split_name: str,
    record_times: list[str],
    records: dict,
    data_dir: Path,
    output_dir: Path,
    config: dict,
) -> dict:
    """Process all videos in a split and save to a single HDF5 file."""
    split_output_dir = output_dir / split_name
    split_output_dir.mkdir(parents=True, exist_ok=True)

    hdf5_filename = config["hdf5_filename"]
    hdf5_path = split_output_dir / hdf5_filename
    tmp_hdf5_path = split_output_dir / f"{hdf5_filename}.tmp"

    video_dir = data_dir / "Video"
    tsv_dir = data_dir / "TSV"

    worker_config = {
        "target_width": config["width"],
        "target_height": config["height"],
        "target_fps": config["target_fps"],
        "bottom_margin": config["bottom_margin"],
        "grayscale": config["grayscale"],
        "jpeg_quality": config["jpeg_quality"],
    }

    tasks = []
    for record_time in record_times:
        record = records[record_time]
        video_path = str(video_dir / f"{record_time}.mp4")
        tsv_path = str(tsv_dir / f"{record_time}.tsv")

        if not Path(video_path).exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        if not Path(tsv_path).exists():
            raise FileNotFoundError(f"TSV not found: {tsv_path}")

        tasks.append((record_time, record, video_path, tsv_path, worker_config))

    if not tasks:
        raise RuntimeError(f"No tasks for split={split_name}. Check files or split selection.")

    num_workers = config["workers"]
    print(f"Processing {len(tasks)} videos with {num_workers} workers...")

    stats = {}
    dtype = h5py.special_dtype(vlen=np.dtype("uint8"))

    if tmp_hdf5_path.exists():
        tmp_hdf5_path.unlink()

    try:
        with h5py.File(tmp_hdf5_path, "w") as hf:
            hf.attrs["target_fps"] = config["target_fps"]
            hf.attrs["target_width"] = config["width"]
            hf.attrs["target_height"] = config["height"]
            hf.attrs["grayscale"] = config["grayscale"]
            hf.attrs["bottom_margin"] = config["bottom_margin"]

            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = {executor.submit(_process_single_video, task): task[0] for task in tasks}

                with tqdm(total=len(futures), desc=f"Processing+Writing {split_name}") as pbar:
                    for future in as_completed(futures):
                        record_time = futures[future]
                        try:
                            result = future.result()
                        except Exception as e:
                            for f in futures:
                                f.cancel()
                            raise RuntimeError(
                                f"Failed processing record_time={record_time} (split={split_name}): {e}"
                            ) from e

                        if not result.frames:
                            raise RuntimeError(f"No frames from {result.record_time} (split={split_name})")

                        if result.record_time in hf:
                            del hf[result.record_time]
                        group = hf.create_group(result.record_time)

                        frame_dataset = group.create_dataset("frames", (len(result.frames),), dtype=dtype)
                        for i, frame_bytes in enumerate(result.frames):
                            frame_dataset[i] = np.frombuffer(frame_bytes, dtype=np.uint8)

                        group.attrs["duration"] = result.duration
                        group.attrs["n_frames"] = len(result.frames)
                        group.attrs["actual_fps"] = result.actual_fps
                        group.attrs["tsv_path"] = result.tsv_path

                        stats[result.record_time] = {
                            "n_frames": len(result.frames),
                            "duration": result.duration,
                            "actual_fps": result.actual_fps,
                        }

                        # Per-video details file
                        details_path = split_output_dir / f"{result.record_time}_video_details.txt"
                        with open(details_path, "w") as f:
                            f.write(f"duration: {result.duration}\n")
                            f.write(f"n_frames: {len(result.frames)}\n")
                            f.write(f"fps: {result.actual_fps}\n")

                        result.frames.clear()
                        pbar.update(1)

        # Atomic rename
        if hdf5_path.exists():
            hdf5_path.unlink()
        tmp_hdf5_path.rename(hdf5_path)
    except Exception:
        if tmp_hdf5_path.exists():
            tmp_hdf5_path.unlink()
        raise

    print(f"Saved {len(stats)} videos to {hdf5_path}")

    # Optional sanity-check artifacts
    if config.get("save_examples", False) and stats:
        sample_rt = next(iter(stats.keys()))
        examples_dir = split_output_dir / "examples"
        save_example_from_hdf5(
            hdf5_path=hdf5_path,
            record_time=sample_rt,
            out_dir=examples_dir,
            fps=float(config["target_fps"]),
            max_frames=int(config.get("example_frames", 75)),
        )
        print(f"Saved example artifacts for {split_name}: {sample_rt} -> {examples_dir}")

    return stats


# ---------------------------------------------------------------------------
# Public entry point (called from run.py)
# ---------------------------------------------------------------------------

def _resolve_path(path_str: str, data_dir: Path) -> Path:
    """Resolve a path: absolute → as-is, relative → under data_dir."""
    p = Path(path_str)
    return p if p.is_absolute() else data_dir / p


def preprocess_video(pcfg, data_dir: str) -> None:
    """
    Main entry point for video preprocessing.

    Args:
        pcfg: Preprocess video config (cfg.preprocess.video).
        data_dir: Root directory for resolving relative paths.
    """
    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset root not found: {data_dir}")

    metadata_path = _resolve_path(str(pcfg.metadata), data_dir)
    output_dir = _resolve_path(str(pcfg.output_dir), data_dir)

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading metadata from {metadata_path}")
    records = load_metadata(str(metadata_path))
    print(f"Found {len(records)} records")

    print(f"\nSettings:")
    print(f"  Resolution: {pcfg.width}x{pcfg.height}")
    print(f"  FPS: {pcfg.target_fps}")
    print(f"  Bottom margin: {pcfg.bottom_margin}")
    print(f"  Grayscale: {pcfg.grayscale}")
    print(f"  Workers: {pcfg.workers}")

    valid_splits = set(pcfg.splits)
    split_records = filter_records_by_split(
        records,
        valid_splits,
        debug=pcfg.debug,
    )

    print(f"\nRecords per split:")
    for split, record_list in split_records.items():
        print(f"  {split}: {len(record_list)}")

    if pcfg.debug:
        print("\n[DEBUG MODE] Processing only 1 sample per split")

    # Build config dict for workers (plain dict, no OmegaConf in subprocesses)
    config = {
        "width": int(pcfg.width),
        "height": int(pcfg.height),
        "target_fps": int(pcfg.target_fps),
        "bottom_margin": int(pcfg.bottom_margin),
        "grayscale": bool(pcfg.grayscale),
        "jpeg_quality": int(pcfg.jpeg_quality),
        "workers": int(pcfg.workers),
        "hdf5_filename": str(pcfg.hdf5_filename),
        "save_examples": bool(pcfg.save_examples),
        "example_frames": int(pcfg.example_frames),
    }

    all_stats = {}
    for split_name, record_times in split_records.items():
        if not record_times:
            continue
        print(f"\nProcessing {split_name} ({len(record_times)} samples)...")
        stats = process_split(
            split_name=split_name,
            record_times=record_times,
            records=records,
            data_dir=data_dir,
            output_dir=output_dir,
            config=config,
        )
        all_stats[split_name] = stats

    # Save summary
    summary = {
        "data_dir": str(data_dir),
        "output_dir": str(output_dir),
        "settings": {k: v for k, v in config.items() if k != "workers"},
        "splits": {
            split: {
                "num_videos": len(stats),
                "total_frames": sum(s["n_frames"] for s in stats.values()),
                "videos": list(stats.keys()),
            }
            for split, stats in all_stats.items()
        },
    }

    summary_path = output_dir / "processing_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nDone! Summary saved to {summary_path}")


@hydra.main(version_base=None, config_path="../configs/oofv_1s", config_name="config")
def _main(cfg) -> None:
    preprocess_video(cfg.preprocess.video, cfg.data_dir)


if __name__ == "__main__":
    _main()
