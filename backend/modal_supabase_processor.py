"""
Modal Video Processor for Supabase Integration

This module provides GPU-accelerated video processing that:
1. Downloads videos from Supabase Storage (signed URL in payload)
2. Processes with YOLO models (including pose estimation)
3. Writes progress updates directly to Supabase Postgres
4. Uploads results back to Supabase Storage
"""
from __future__ import annotations

import os
import sys
import asyncio
import json
import tempfile
import math
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Dict, Any, Tuple, List
import time

import modal

try:
    # fastapi is installed in the Modal image; guarded so the module is still
    # importable for tooling/tests that don't need the Modal HTTP entry point.
    from fastapi import Request
except ImportError:  # pragma: no cover - only happens outside the Modal image
    Request = Any  # type: ignore[assignment,misc]


# --- Supabase + HMAC helpers --------------------------------------------------
# Shared with backend/modal_pdf_export.py via backend/supabase_helpers.py.
# Mounted into the Modal image below as /root/supabase_helpers.py.
from supabase_helpers import supabase_client, verify_hmac  # noqa: F401  (used in HMAC-protected endpoints)

# The RAWI pose artifact this worker writes for Phase 2. Shared with
# badminton-rally-mobile's RawInferenceCodec.kt reader; see
# backend/raw_inference_codec.py's module docstring for the format. Mounted
# into the Modal image below as /root/raw_inference_codec.py, the same way
# supabase_helpers.py is.
from raw_inference_codec import (  # noqa: E402
    RawBox,
    RawFrame,
    RawHeader,
    RawKeypoint,
    RawPerson,
    RawShuttle,
    VERSION as VERSION_RAW_INFERENCE,
    encode as encode_raw_inference,
)

if TYPE_CHECKING:
    from camera_motion import CameraMotion


# Path where the Modal "badminton-tracker-models" volume is mounted inside
# worker containers (see `models_vol`/`app`/`image` config further down).
# Defined here, ahead of every module-level constant that is built from it
# (e.g. GB_BALL_MODEL_PATH below), because top-level assignments execute at
# import time in file order — unlike the in-function uses of MODELS_PATH,
# which resolve lazily and would tolerate a later definition.
MODELS_PATH = "/models"

# The pose weights filename and a deployment stamp, folded into every pose
# artifact's model_version string (see raw_inference_from_skeleton_frames)
# so a cloud-written RAWI file can always be told apart from an on-device one
# and traced back to the worker that wrote it. POSE_MODEL_NAME mirrors the
# literal loaded in _run_full_yolo_loop's `pose_model = YOLO(...)` call; kept
# as a separate constant rather than imported from there because that call is
# inside a function loaded once per container boot, not a module-level name.
# No deployment-revision constant existed before this; MODAL_IMAGE_ID is set
# by Modal's own runtime, one per built image.
POSE_MODEL_NAME = "yolo26m-pose.pt"
WORKER_REVISION = os.environ.get("MODAL_IMAGE_ID", "unknown")

# The Phase 2 pose artifact, in the results bucket beside results.json. Small
# enough for a phone to fetch, and in the format the phone's own pipeline
# already reads, so no analysis code has to exist twice.
POSES_ARTIFACT_NAME = "poses.raw"
COCO_KEYPOINT_COUNT = 17


# --- Rally clip generation ----------------------------------------------------
# Cut the source video into per-rally MP4 clips with a frame-accurate ffmpeg
# re-encode, upload each to the 'clips' bucket, and upsert a rally_clips row.
# Idempotent via UNIQUE (video_id, rally_index).

# Clip padding. Detected rally bounds are first-shot → last-shot CONTACT, and
# both ends cut off footage the viewer needs:
#   * a serve is not a shuttle direction reversal (static → moving keeps
#     dot > 0), so the first shot the detector fires on is the RETURN of
#     serve — the serve itself is always outside the detected window;
#   * the window ends at the last racket contact, so the shuttle is still
#     airborne and the outcome (in/out, winner) is never on screen.
# Padding is applied at CUT time only: the rally bounds in results.json stay
# the raw analytical window, so player/shot metrics are unaffected. The
# rally_clips row stores the PADDED bounds, because those describe the clip
# file the apps actually play (its duration and seek offsets).
CLIP_PRE_ROLL_S = 2.0
CLIP_POST_ROLL_S = 1.5


def probe_video_duration(video_path: str) -> Optional[float]:
    """Source duration in seconds via ffprobe, or None if it can't be read.

    Used only to clamp post-roll; ffmpeg itself stops cleanly at EOF, so a
    None here costs nothing but a possibly-optimistic end_timestamp in the DB.
    """
    import subprocess

    try:
        out = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=nw=1:nk=1",
                video_path,
            ],
            check=True, capture_output=True, timeout=30,
        )
        return float(out.stdout.decode().strip())
    except Exception as e:
        print(f"[MODAL] ffprobe duration probe failed ({e}); post-roll unclamped")
        return None


def pad_rally_windows(
    rallies: list,
    video_duration: Optional[float] = None,
    pre_roll: float = CLIP_PRE_ROLL_S,
    post_roll: float = CLIP_POST_ROLL_S,
) -> list:
    """Add `clip_start`/`clip_end` to each rally: the detected window widened
    by pre/post roll.

    Padding may only consume the dead air BETWEEN rallies — it never reaches
    into a neighbour's detected window, so no two clips duplicate rally
    footage. It also never shrinks a window below what was detected (relevant
    when the incoming rallies themselves overlap), and is clamped to
    [0, video_duration].

    Returns a new list sorted by start_timestamp; input dicts are not mutated.
    """
    ordered = sorted(rallies, key=lambda r: r["start_timestamp"])
    padded = []
    for i, rally in enumerate(ordered):
        start = float(rally["start_timestamp"])
        end = float(rally["end_timestamp"])

        clip_start = start - pre_roll
        clip_end = end + post_roll

        if i > 0:
            clip_start = max(clip_start, float(ordered[i - 1]["end_timestamp"]))
        if i + 1 < len(ordered):
            clip_end = min(clip_end, float(ordered[i + 1]["start_timestamp"]))

        # Never shrink the detected window, then clamp to the real video.
        clip_start = max(0.0, min(clip_start, start))
        clip_end = max(clip_end, end)
        if video_duration and video_duration > 0:
            clip_end = min(clip_end, video_duration)

        padded.append({**rally, "clip_start": clip_start, "clip_end": clip_end})
    return padded


# How far a clip boundary must move before its notes are re-anchored, in
# seconds. Below this a re-cut that agreed with the previous cut would write a
# row per note on every Phase 2 run, churning updated_at on data nobody
# touched. Above it, a note is pointing at footage it was not written against.
ANNOTATION_SHIFT_EPSILON_S = 0.05


def shift_annotation_offsets(
    annotations: List[Dict[str, Any]],
    old_clip_start: float,
    new_clip_start: float,
    new_clip_end: float,
) -> List[Dict[str, Any]]:
    """Re-anchor a clip's notes when the re-cut moves the clip's boundaries.

    `rally_annotations.timestamp_seconds` is an OFFSET INTO THE CLIP FILE, not
    a position in the source video: both apps seek straight to it (see
    ClipDetailViewModel.seekTo). The re-cut upserts on
    (video_id, rally_index), so the row id survives while the footage beneath
    it moves, and the offset has to move with it:

        new_offset = old_offset + (old_clip_start - new_clip_start)

    A note whose re-anchored offset falls outside the new window is clamped to
    the window and flagged rather than moved silently. A note pointing a second
    off is recoverable by a coach who watches it; a note pointing at footage
    that no longer exists is not, and the flag is what lets a caller say so.

    Returns one row per note whose offset ACTUALLY CHANGES, so a re-cut that
    reproduced the previous boundaries writes nothing.
    """
    delta = old_clip_start - new_clip_start
    if abs(delta) < ANNOTATION_SHIFT_EPSILON_S:
        return []

    window = max(0.0, new_clip_end - new_clip_start)
    rows: List[Dict[str, Any]] = []
    for annotation in annotations:
        old_offset = float(annotation.get("timestamp_seconds") or 0.0)
        moved = old_offset + delta
        clamped_offset = min(max(moved, 0.0), window)
        rows.append({
            "id": annotation["id"],
            "timestamp_seconds": clamped_offset,
            "clamped": clamped_offset != moved,
        })
    return rows


def raw_inference_from_skeleton_frames(
    skeleton_frames: List[Dict[str, Any]],
    fps: float,
    total_frames: int,
    video_width: int,
    video_height: int,
    model_version: str,
    camera: Optional["CameraMotion"] = None,
    replay_shuttles: Optional[Dict[str, List[float]]] = None,
    replay_boxes: Optional[Dict[int, List[Dict[str, Any]]]] = None,
) -> Tuple[RawHeader, List[RawFrame], Optional["CameraMotion"]]:
    """Project Phase 2's skeleton frames onto the RawInference wire shape.

    A projection, not a computation. Nothing here decides which player is
    which, which side of the net anyone is on, or whether a detection is
    plausible; all of that is :analysis's on the phone, and putting any of it
    here would be the second implementation this whole design exists to avoid
    (see LocalInferenceEngine.kt:9-11).

    What it does decide is what crosses the wire. Two things, both about size
    or soundness rather than meaning:

      * only the players the identity tracker retained, which is what keeps a
        30-minute match at tens of megabytes rather than a hundred-odd with
        the crowd included;
      * optional measured TrackNet coordinates and YOLO shuttle centres for
        mobile replay. Versioned tracks include only selected observations
        and their corroborating boxes. No filled-in coordinates.
        This has no effect on rally_clips, the sole source of cloud boundaries.

    A player whose keypoint list is not COCO-17 is dropped rather than written
    short: the phone's ground-point gate rejects a short list by size, so a
    truncated player would cost coverage with nothing able to say why.

    The box is DERIVED here, because Phase 2's player dict does not carry one
    (built around :3272) - and its confidence is the mean of the person's own
    keypoint confidences, because that number is what ranks candidates within
    a side on the phone. A constant would turn that ranking into "whichever
    the model listed first".

    The timestamp is the frame's container presentation time as the Phase 2
    loop recorded it (CAP_PROP_POS_MSEC), never frame / fps. PlayerPose's own
    KDoc is explicit that playback matches on the former and that the two
    disagree on variable-frame-rate footage.

    `camera` is passed through unchanged into the returned tuple, for the
    caller to hand to `encode_raw_inference`. This function does not track
    the camera itself (that is `CameraMotionTracker`, Task 12, driven by the
    Phase 2 loop in Task 14); it only carries the result along so this
    projection stays the single place a caller builds a RawInference from
    Phase 2's output.
    """
    frames: List[RawFrame] = []
    for entry in skeleton_frames:
        persons: List[RawPerson] = []
        for player in entry.get("players") or []:
            keypoints = player.get("keypoints") or []
            if len(keypoints) != COCO_KEYPOINT_COUNT:
                continue
            # Phase 2's player dict has no bbox (see :3272); the box is
            # derived, by the same helper the thumbnail capture uses.
            bbox = _bbox_from_player_keypoints(player) or {}
            # The ranking score. NearPlayerSelector picks the highest
            # boxConfidence among the candidates that pass its gates on one
            # side, with a strict `>`, so a constant here would silently make
            # the first passing candidate win instead of the best one.
            confidences = [float(k.get("confidence") or 0.0) for k in keypoints]
            # math.fsum, not sum(): plain float summation of 17 terms drifts
            # off the true mean by an ULP or two. Immaterial once this narrows
            # to the float32 the wire format stores, but fsum is the actual
            # mean of the inputs and sum()/len() is only an approximation of
            # it, so there is no reason to keep the sloppier one.
            mean_confidence = math.fsum(confidences) / len(confidences) if confidences else 0.0
            persons.append(
                RawPerson(
                    box=RawBox(
                        class_id=0,
                        confidence=mean_confidence,
                        x1=float(bbox.get("x1") or 0.0),
                        y1=float(bbox.get("y1") or 0.0),
                        x2=float(bbox.get("x2") or 0.0),
                        y2=float(bbox.get("y2") or 0.0),
                    ),
                    keypoints=[
                        RawKeypoint(
                            x=float(k.get("x") or 0.0),
                            y=float(k.get("y") or 0.0),
                            confidence=float(k.get("confidence") or 0.0),
                        )
                        for k in keypoints
                    ],
                )
            )
        # Phase 2 increments the counter before emitting its first pose.
        # TrackNet numbers decoded images from zero. JSON keys are strings.
        index = int(entry.get("frame") or 0)
        point = replay_shuttles.get(str(index - 1)) if replay_shuttles else None
        candidates = replay_boxes.get(index, []) if replay_boxes else []
        frames.append(
            RawFrame(
                frame=index,
                timestamp=float(entry.get("timestamp") or 0.0),
                shuttle=RawShuttle(
                    point[0], point[1], point[2] if len(point) > 2 else 1.0, True,
                ) if point else None,
                boxes=[
                    RawBox(2, b["confidence"], b["x"], b["y"], b["x"], b["y"])
                    for b in candidates
                ],
                persons=persons,
            )
        )
    header = RawHeader(
        fps=fps,
        total_frames=total_frames,
        video_width=video_width,
        video_height=video_height,
        model_version=model_version,
    )
    return header, frames, camera


def clip_row_id_for(sb, video_id: str, rally_index: int) -> Optional[str]:
    """The rally_clips.id for one rally of one video, or None.

    Separate from the upsert because the upsert's response shape has changed
    between supabase-py versions and this needs exactly one field.
    """
    rows = (
        sb.table("rally_clips")
        .select("id")
        .eq("video_id", video_id)
        .eq("rally_index", rally_index)
        .limit(1)
        .execute()
    ).data or []
    return rows[0]["id"] if rows else None


def cut_and_upload_rally_clips(video_path: str, rallies: list, video_id: str, owner_id: str):
    """
    For each detected rally, cut the source video with a frame-accurate
    libx264 re-encode, upload to the 'clips' Supabase Storage bucket, and
    upsert a rally_clips DB row.

    Each cut covers the rally window widened by CLIP_PRE_ROLL_S /
    CLIP_POST_ROLL_S (see `pad_rally_windows`) so the serve and the shuttle's
    landing are inside the clip.

    A single bad rally (e.g., end_timestamp past actual video duration) logs
    a warning and continues — partial success is acceptable.
    """
    import subprocess

    sb = supabase_client()

    # User-supplied match name, set once at upload. Copied onto every clip so
    # the mobile app's clip list identifies the match instead of falling back
    # to "Rally #{index}". Fetched here rather than passed in, to avoid
    # threading a new argument through both call sites. Best-effort: a failure
    # just means clips keep the old generic label.
    try:
        _row = sb.table("videos").select("title").eq("id", video_id).single().execute()
        match_title = (_row.data or {}).get("title")
    except Exception:
        match_title = None

    padded = pad_rally_windows(rallies, video_duration=probe_video_duration(video_path))

    # The bounds this re-cut is about to overwrite, read BEFORE the upsert.
    # rally_clips.id survives an upsert on (video_id, rally_index), so the
    # notes hanging off these rows outlive the footage they describe unless
    # their offsets move with it. See shift_annotation_offsets.
    previous_bounds: Dict[int, float] = {}
    try:
        existing = (
            sb.table("rally_clips")
            .select("rally_index,start_timestamp")
            .eq("video_id", video_id)
            .execute()
        ).data or []
        previous_bounds = {
            int(row["rally_index"]): float(row["start_timestamp"])
            for row in existing
            if row.get("start_timestamp") is not None
        }
    except Exception as e:
        # An unreadable previous cut is not a reason to abandon the re-cut,
        # but it IS a reason to say so: with no previous bounds every note on
        # this video keeps an offset nobody checked.
        print(f"[MODAL] previous clip bounds unreadable, notes will not be re-anchored: {e}")

    for rally in padded:
        rally_id = rally.get("id")
        if rally_id is None:
            continue
        clip_start = rally["clip_start"]
        clip_end = rally["clip_end"]
        # Offset of the first detected shot within the clip — where the
        # thumbnail should be grabbed, so it shows play rather than the
        # pre-serve pause the pre-roll adds.
        shot_offset = max(0.5, float(rally["start_timestamp"]) - clip_start)
        clip_local = f"/cache/{video_id}_rally_{rally_id}.mp4"
        try:
            # Frame-accurate re-encode (libx264 ultrafast). The -ss BEFORE -i
            # form lets the demuxer fast-seek to the preceding keyframe; the
            # encoder then emits frames starting at the exact requested
            # timestamp. Roughly 10-15s per clip on A10G; ~50x slower than
            # `-c copy` but produces clips with exact rally boundaries
            # instead of keyframe-aligned ones.
            # NOTE: as INPUT options (before -i), -ss and -to are both
            # absolute positions in the source timeline, so -to is the cut's
            # end — not a duration relative to -ss. Verified against the
            # image's ffmpeg; do not reorder these past -i.
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-ss", str(clip_start),
                    "-to", str(clip_end),
                    "-i", video_path,
                    "-c:v", "libx264",
                    "-preset", "ultrafast",
                    "-crf", "23",
                    "-c:a", "aac",
                    "-b:a", "128k",
                    "-movflags", "+faststart",
                    clip_local,
                ],
                check=True,
                capture_output=True,
                timeout=300,  # re-encoding a 30s clip ~10-15s on A10G; 5min cap is generous
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            stderr = e.stderr.decode(errors="replace") if hasattr(e, "stderr") and e.stderr else str(e)
            try:
                sb.table("processing_logs").insert({
                    "video_id": video_id,
                    "owner_id": owner_id,
                    "message": f"clip generation failed for rally {rally_id}: {stderr[:200]}",
                    "level": "warning",
                    "category": "processing",
                }).execute()
            except Exception:
                pass  # don't let logging failure crash the pipeline
            # remove any partial clip file
            try:
                if os.path.exists(clip_local):
                    os.remove(clip_local)
            except OSError:
                pass
            continue

        storage_path = f"{owner_id}/{video_id}/rally_{rally_id}.mp4"
        thumb_storage_path = None
        try:
            with open(clip_local, "rb") as f:
                sb.storage.from_("clips").upload(
                    path=storage_path,
                    file=f.read(),
                    file_options={"content-type": "video/mp4", "upsert": "true"},
                )

            # Best-effort thumbnail. A failure here must not block the clip insert.
            thumb_local = f"/cache/{video_id}_rally_{rally_id}.jpg"
            try:
                subprocess.run(
                    [
                        "ffmpeg", "-y",
                        "-ss", str(shot_offset),
                        "-i", clip_local,
                        "-vframes", "1",
                        "-vf", "scale=480:-1",
                        "-q:v", "3",
                        thumb_local,
                    ],
                    check=True,
                    capture_output=True,
                    timeout=30,
                )
                candidate = f"{owner_id}/{video_id}/rally_{rally_id}.jpg"
                with open(thumb_local, "rb") as f:
                    sb.storage.from_("thumbnails").upload(
                        path=candidate,
                        file=f.read(),
                        file_options={"content-type": "image/jpeg", "upsert": "true"},
                    )
                thumb_storage_path = candidate
            except Exception as e:
                stderr = (
                    e.stderr.decode(errors="replace")
                    if hasattr(e, "stderr") and e.stderr
                    else str(e)
                )
                try:
                    sb.table("processing_logs").insert({
                        "video_id": video_id,
                        "owner_id": owner_id,
                        "message": f"thumbnail generation failed for rally {rally_id}: {stderr[:200]}",
                        "level": "warning",
                        "category": "processing",
                    }).execute()
                except Exception:
                    pass
            finally:
                try:
                    if os.path.exists(thumb_local):
                        os.remove(thumb_local)
                except OSError:
                    pass

            # Padded bounds: these describe the clip file, so the apps' seek
            # offsets and displayed duration match what plays. The unpadded
            # analytical window stays in results.json's `rallies`.
            sb.table("rally_clips").upsert({
                "video_id":               video_id,
                "owner_id":               owner_id,
                "rally_index":            rally_id,
                "start_timestamp":        clip_start,
                "end_timestamp":          clip_end,
                "duration_seconds":       clip_end - clip_start,
                "clip_storage_path":      storage_path,
                "thumbnail_storage_path": thumb_storage_path,
            }, on_conflict="video_id,rally_index").execute()

            # Re-anchor this clip's notes against its new bounds.
            old_start = previous_bounds.get(rally_id)
            if old_start is not None:
                try:
                    clip_row_id = clip_row_id_for(sb, video_id, rally_id)
                    if clip_row_id is None:
                        sb.table("processing_logs").insert({
                            "video_id": video_id,
                            "owner_id": owner_id,
                            "message": (
                                f"rally {rally_id}: could not resolve its clip row, "
                                f"notes were not re-anchored"
                            ),
                            "level": "warning",
                            "category": "processing",
                        }).execute()
                    else:
                        existing_notes = (
                            sb.table("rally_annotations")
                            .select("id,timestamp_seconds")
                            .eq("clip_id", clip_row_id)
                            .execute()
                        ).data or []
                        shifts = shift_annotation_offsets(
                            existing_notes,
                            old_clip_start=old_start,
                            new_clip_start=clip_start,
                            new_clip_end=clip_end,
                        )
                        clamped = 0
                        for row in shifts:
                            sb.table("rally_annotations").update(
                                {"timestamp_seconds": row["timestamp_seconds"]}
                            ).eq("id", row["id"]).execute()
                            clamped += 1 if row["clamped"] else 0
                        if shifts:
                            sb.table("processing_logs").insert({
                                "video_id": video_id,
                                "owner_id": owner_id,
                                "message": (
                                    f"rally {rally_id}: re-anchored {len(shifts)} note(s) "
                                    f"across a {old_start - clip_start:+.2f}s boundary move"
                                    + (f", {clamped} clamped to the clip window" if clamped else "")
                                ),
                                "level": "warning" if clamped else "info",
                                "category": "processing",
                            }).execute()
                except Exception as e:
                    print(f"[MODAL] annotation re-anchor failed for rally {rally_id}: {e}")

            # Stamp the match name, but only where the user hasn't set one.
            # 0004 grants authenticated UPDATE on rally_clips.title, so a clip
            # may have been renamed from the phone; putting title in the upsert
            # payload above would wipe that edit on every re-cut.
            if match_title:
                sb.table("rally_clips").update({"title": match_title}) \
                    .eq("video_id", video_id) \
                    .eq("rally_index", rally_id) \
                    .is_("title", "null") \
                    .execute()
        except Exception as e:
            try:
                sb.table("processing_logs").insert({
                    "video_id": video_id,
                    "owner_id": owner_id,
                    "message": f"clip upload/insert failed for rally {rally_id}: {str(e)[:200]}",
                    "level": "warning",
                    "category": "processing",
                }).execute()
            except Exception:
                pass
        finally:
            try:
                if os.path.exists(clip_local):
                    os.remove(clip_local)
            except OSError:
                pass


def delete_stale_rally_clips(video_id: str, keep_count: int):
    """Delete rally_clips rows (plus their storage objects and annotations)
    with rally_index > keep_count. Needed after a re-cut that produced fewer
    rallies than an earlier cut for the same video — upsert alone would
    leave the old higher-numbered clips visible in the apps."""
    sb = supabase_client()
    stale = (
        sb.table("rally_clips")
        .select("id,clip_storage_path,thumbnail_storage_path")
        .eq("video_id", video_id)
        .gt("rally_index", keep_count)
        .execute()
    ).data or []
    if not stale:
        return 0

    clip_paths = [r["clip_storage_path"] for r in stale if r.get("clip_storage_path")]
    thumb_paths = [r["thumbnail_storage_path"] for r in stale if r.get("thumbnail_storage_path")]
    try:
        if clip_paths:
            sb.storage.from_("clips").remove(clip_paths)
        if thumb_paths:
            sb.storage.from_("thumbnails").remove(thumb_paths)
    except Exception as e:
        # Orphaned storage objects are invisible to the apps (they read the
        # DB rows); don't let storage hiccups block the row cleanup.
        print(f"[MODAL] stale clip storage removal failed: {e}")

    clip_ids = [r["id"] for r in stale]
    try:
        doomed = (
            sb.table("rally_annotations").select("id").in_("clip_id", clip_ids).execute()
        ).data or []
        if doomed:
            # Said out loud rather than swallowed. These notes are a coach's
            # own writing and this is the only record that they existed.
            print(
                f"[MODAL] deleting {len(doomed)} annotation(s) with "
                f"{len(clip_ids)} stale clip(s) for video {video_id}"
            )
        sb.table("rally_annotations").delete().in_("clip_id", clip_ids).execute()
    except Exception as e:
        print(f"[MODAL] stale clip annotation cleanup failed: {e}")
    sb.table("rally_clips").delete().eq("video_id", video_id).gt(
        "rally_index", keep_count
    ).execute()
    return len(stale)


DEFAULT_FPS = 30.0


def normalize_fps(value: Any, default: float = DEFAULT_FPS) -> Tuple[float, bool]:
    """Coerce a probed frame rate to something usable.

    Returns `(fps, was_substituted)`.

    OpenCV's CAP_PROP_FPS returns 0 for some containers and variable-frame-rate
    sources. An unclamped 0 is quietly destructive in two different ways:
    every rally detector bails on its `fps <= 0` guard (so no rallies and no
    clips, while the web app's `result.fps || 30` still renders a client-side
    timeline), and the Phase 2 speed loop divides by it.
    """
    try:
        fps = float(value)
    except (TypeError, ValueError):
        return default, True
    if not math.isfinite(fps) or fps <= 0:
        return default, True
    return fps, False


def valid_net_line(
    nl: Optional[Tuple[float, float]],
    nr: Optional[Tuple[float, float]],
    width: float = 0.0,
    height: float = 0.0,
) -> bool:
    """Is this pair of net endpoints usable as a court-side divider?

    Requires two distinct, in-frame points with enough horizontal separation
    for the y-at-x interpolation in `PlayerIdentityTracker._get_court_side`
    to be well-conditioned.

    Today's only writer of manual_court_keypoints (CourtSetup.vue) requires
    all 12 keypoints, so real placements always pass. This guard exists
    because a degenerate line fails SILENTLY and catastrophically rather than
    loudly: `_get_court_side` skips interpolation when dx == 0 and compares
    against `court_midline_y`, which for (0,0)/(0,0) endpoints is 0 — so every
    position in the frame classifies as "bottom". That single condition
    disables the heaviest term in the assignment cost matrix, swap detection,
    and single-visible-player re-acquisition all at once, while the startup log
    still reports "manual net keypoints".
    """
    if nl is None or nr is None:
        return False
    for pt in (nl, nr):
        for v in pt:
            if not math.isfinite(v) or v < 0:
                return False
    # Both endpoints at the origin is the classic "unplaced keypoint" payload.
    if nl[0] == 0 and nl[1] == 0 and nr[0] == 0 and nr[1] == 0:
        return False
    # The net spans the court's width, so its endpoints must be meaningfully
    # separated horizontally. 1% of frame width, floored at 2px for tiny inputs.
    min_dx = max(2.0, 0.01 * width) if width > 0 else 2.0
    if abs(nr[0] - nl[0]) < min_dx:
        return False
    if width > 0 and (nl[0] > width or nr[0] > width):
        return False
    if height > 0 and (nl[1] > height or nr[1] > height):
        return False
    return True


def compute_homography_matrix(corners, court_width=6.1, court_length=13.4):
    try:
        import cv2
        import numpy as np
        src = np.array(corners, dtype=np.float32)
        dst = np.array([
            [0, 0],
            [court_width, 0],
            [court_width, court_length],
            [0, court_length],
        ], dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(src, dst)
        return matrix
    except Exception:
        return None


# =============================================================================
# POSE CLASSIFICATION HELPERS
# =============================================================================
# These functions classify badminton-specific poses from YOLO keypoints.
# Based on pose_detection.py PoseAnalyzer class (simplified for Modal deployment)

def calculate_iou(box1: Dict, box2: Dict) -> float:
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    Boxes should have x1, y1, x2, y2 keys.
    """
    # Calculate intersection
    x1 = max(box1["x1"], box2["x1"])
    y1 = max(box1["y1"], box2["y1"])
    x2 = min(box1["x2"], box2["x2"])
    y2 = min(box1["y2"], box2["y2"])
    
    if x2 <= x1 or y2 <= y1:
        return 0.0
    
    intersection = (x2 - x1) * (y2 - y1)
    
    # Calculate union
    area1 = (box1["x2"] - box1["x1"]) * (box1["y2"] - box1["y1"])
    area2 = (box2["x2"] - box2["x1"]) * (box2["y2"] - box2["y1"])
    union = area1 + area2 - intersection
    
    if union <= 0:
        return 0.0
    
    return intersection / union


def skeleton_bbox_from_keypoints(kpts) -> Optional[Dict]:
    """
    Calculate bounding box from skeleton keypoints.
    Returns None if insufficient keypoints are valid.
    """
    valid_points = [(float(pt[0]), float(pt[1])) for pt in kpts if pt[0] > 0 and pt[1] > 0]
    
    if len(valid_points) < 5:  # Need at least 5 valid keypoints
        return None
    
    xs = [p[0] for p in valid_points]
    ys = [p[1] for p in valid_points]
    
    return {
        "x1": min(xs),
        "y1": min(ys),
        "x2": max(xs),
        "y2": max(ys)
    }


def _pick_best_two_player_frame(
    skeleton_frames: List[Dict],
    video_height: int,
    max_search_seconds: float,
    fps: float,
) -> Optional[Dict]:
    """
    Pick the frame best suited for player-identity thumbnails.

    Criteria (in priority order):
      1. Exactly 2 players detected in the frame.
      2. Both have valid center coordinates.
      3. Their center Y-coordinates are separated by >=25% of video_height
         (so bounding boxes don't overlap).
      4. Sum of keypoint confidences across both players is maximal.

    Prefer frames within the first max_search_seconds; fall back to
    "best anywhere" if no early frame qualifies.

    Returns the chosen frame dict or None if no qualifying frame exists.
    """
    min_sep_px = video_height * 0.25
    early_cutoff_frame = int(max_search_seconds * fps)

    def _center_xy(c):
        if c is None:
            return None
        if isinstance(c, dict):
            x = c.get("x")
            y = c.get("y")
            if x is None or y is None:
                return None
            return float(x), float(y)
        try:
            return float(c[0]), float(c[1])
        except (KeyError, IndexError, TypeError):
            return None

    def score(frame: Dict) -> float:
        players = frame.get("players") or []
        if len(players) != 2:
            return -1.0
        c0 = _center_xy(players[0].get("center"))
        c1 = _center_xy(players[1].get("center"))
        if not c0 or not c1:
            return -1.0
        if abs(c0[1] - c1[1]) < min_sep_px:
            return -1.0
        conf_sum = 0.0
        for p in players:
            for kp in p.get("keypoints") or []:
                if isinstance(kp, dict) and "confidence" in kp:
                    conf_sum += float(kp.get("confidence") or 0)
                elif isinstance(kp, (list, tuple)) and len(kp) >= 3:
                    conf_sum += float(kp[2])
                elif isinstance(kp, (list, tuple)) and len(kp) >= 2 and kp[0] and kp[1]:
                    conf_sum += 1.0
        return conf_sum

    best_early: Optional[Dict] = None
    best_early_score = -1.0
    best_any: Optional[Dict] = None
    best_any_score = -1.0
    for frame in skeleton_frames:
        s = score(frame)
        if s <= 0:
            continue
        frame_num = int(frame.get("frame") or 0)
        if frame_num <= early_cutoff_frame and s > best_early_score:
            best_early = frame
            best_early_score = s
        if s > best_any_score:
            best_any = frame
            best_any_score = s

    return best_early or best_any


def _bbox_from_player_keypoints(player: Dict) -> Optional[Dict]:
    """
    Compute a tight bbox around a player's keypoints.
    Handles both dict-form keypoints ({name, x, y, confidence}) and
    raw-array form ([x, y, ...]).

    Returns {x1, y1, x2, y2} or None when insufficient valid keypoints.
    """
    kpts = player.get("keypoints") or []
    xs: List[float] = []
    ys: List[float] = []
    for kp in kpts:
        if isinstance(kp, dict):
            x = kp.get("x")
            y = kp.get("y")
        elif isinstance(kp, (list, tuple)) and len(kp) >= 2:
            x, y = kp[0], kp[1]
        else:
            continue
        if x is None or y is None:
            continue
        try:
            fx = float(x)
            fy = float(y)
        except (TypeError, ValueError):
            continue
        if fx <= 0 or fy <= 0:
            continue
        xs.append(fx)
        ys.append(fy)
    if len(xs) < 5:
        return None
    return {"x1": min(xs), "y1": min(ys), "x2": max(xs), "y2": max(ys)}


def _capture_player_thumbnails(
    video_path: Path,
    frame_number: int,
    players: List[Dict],
    padding_ratio: float = 0.15,
) -> Optional[Tuple[bytes, bytes]]:
    """
    Decode the given frame from disk, crop each player's bounding box with
    padding, JPEG-encode at ~85% quality.

    Players may carry a bbox directly; otherwise one is derived from their
    keypoints.

    Returns (player_0_jpeg, player_1_jpeg) in the incoming list order -
    caller is responsible for matching that order to player_id. Returns
    None on any failure (disk read, empty bbox, encode error).
    """
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        ok, img = cap.read()
        if not ok or img is None:
            return None
    finally:
        cap.release()

    h, w = img.shape[:2]
    out: List[bytes] = []
    for p in players:
        bbox = p.get("bbox")
        if not bbox:
            bbox = _bbox_from_player_keypoints(p)
        if not bbox:
            return None
        if isinstance(bbox, dict):
            x1 = bbox.get("x1")
            y1 = bbox.get("y1")
            x2 = bbox.get("x2")
            y2 = bbox.get("y2")
        else:
            try:
                x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
            except (IndexError, TypeError):
                return None
        if x1 is None or y1 is None or x2 is None or y2 is None:
            return None
        try:
            x1f, y1f, x2f, y2f = float(x1), float(y1), float(x2), float(y2)
        except (TypeError, ValueError):
            return None
        pad_x = (x2f - x1f) * padding_ratio
        pad_y = (y2f - y1f) * padding_ratio
        ix1 = max(0, int(x1f - pad_x))
        iy1 = max(0, int(y1f - pad_y))
        ix2 = min(w, int(x2f + pad_x))
        iy2 = min(h, int(y2f + pad_y))
        if ix2 <= ix1 or iy2 <= iy1:
            return None
        crop = img[iy1:iy2, ix1:ix2]
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return None
        out.append(buf.tobytes())
    if len(out) != 2:
        return None
    return out[0], out[1]


def skeleton_center_from_keypoints(kpts) -> Optional[Tuple[float, float]]:
    """
    Calculate center position from skeleton keypoints (ankle/feet midpoint preferred).
    Uses feet position for accurate court positioning - this is where the player
    actually stands on the court, not where their torso is.
    
    Returns None if insufficient keypoints.
    """
    # COCO keypoint indices
    LEFT_ANKLE_IDX = 15
    RIGHT_ANKLE_IDX = 16
    LEFT_HIP_IDX = 11
    RIGHT_HIP_IDX = 12
    
    # Primary: Try ankle midpoint first (most accurate for court position)
    left_ankle = kpts[LEFT_ANKLE_IDX] if len(kpts) > LEFT_ANKLE_IDX else None
    right_ankle = kpts[RIGHT_ANKLE_IDX] if len(kpts) > RIGHT_ANKLE_IDX else None
    
    if left_ankle is not None and right_ankle is not None:
        la_x, la_y = float(left_ankle[0]), float(left_ankle[1])
        ra_x, ra_y = float(right_ankle[0]), float(right_ankle[1])
        # Check if both ankles are valid (position > 0)
        if la_x > 0 and la_y > 0 and ra_x > 0 and ra_y > 0:
            return ((la_x + ra_x) / 2, (la_y + ra_y) / 2)
    
    # Fallback 1: Use hip midpoint if ankles not visible (far players)
    left_hip = kpts[LEFT_HIP_IDX] if len(kpts) > LEFT_HIP_IDX else None
    right_hip = kpts[RIGHT_HIP_IDX] if len(kpts) > RIGHT_HIP_IDX else None
    
    if left_hip is not None and right_hip is not None:
        lh_x, lh_y = float(left_hip[0]), float(left_hip[1])
        rh_x, rh_y = float(right_hip[0]), float(right_hip[1])
        if lh_x > 0 and lh_y > 0 and rh_x > 0 and rh_y > 0:
            return ((lh_x + rh_x) / 2, (lh_y + rh_y) / 2)
    
    # Fallback 2: center of all valid keypoints
    valid_points = [(float(pt[0]), float(pt[1])) for pt in kpts if pt[0] > 0 and pt[1] > 0]
    if len(valid_points) < 3:
        return None
    
    xs = [p[0] for p in valid_points]
    ys = [p[1] for p in valid_points]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def calculate_movement(history: List[Dict], current_pos: Tuple[float, float]) -> float:
    """
    Calculate total movement over history of positions.
    Returns total displacement in pixels.
    """
    if not history:
        return 0.0
    
    total_movement = 0.0
    prev_pos = (history[0]["x"], history[0]["y"])
    
    for entry in history[1:]:
        curr = (entry["x"], entry["y"])
        dx = curr[0] - prev_pos[0]
        dy = curr[1] - prev_pos[1]
        total_movement += (dx**2 + dy**2)**0.5
        prev_pos = curr
    
    # Add movement from last history to current
    dx = current_pos[0] - prev_pos[0]
    dy = current_pos[1] - prev_pos[1]
    total_movement += (dx**2 + dy**2)**0.5
    
    return total_movement


def calculate_angle(p1: Tuple[float, float], p2: Tuple[float, float], p3: Tuple[float, float]) -> float:
    """Calculate angle at p2 between lines p1-p2 and p2-p3 (in degrees)"""
    v1 = (p1[0] - p2[0], p1[1] - p2[1])
    v2 = (p3[0] - p2[0], p3[1] - p2[1])
    
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    mag1 = math.sqrt(v1[0]**2 + v1[1]**2)
    mag2 = math.sqrt(v2[0]**2 + v2[1]**2)
    
    if mag1 == 0 or mag2 == 0:
        return 0.0
    
    cos_angle = max(-1, min(1, dot / (mag1 * mag2)))
    return math.degrees(math.acos(cos_angle))


def get_keypoint_position(keypoints: List[Dict], name: str, min_conf: float = 0.3) -> Optional[Tuple[float, float]]:
    """Get position of a named keypoint with sufficient confidence"""
    kp = next((k for k in keypoints if k["name"] == name), None)
    if kp and kp.get("confidence", 0) >= min_conf and kp.get("x") is not None and kp.get("y") is not None:
        return (kp["x"], kp["y"])
    return None


def calculate_body_angles(keypoints: List[Dict]) -> Dict[str, float]:
    """Calculate body angles from keypoints for pose classification"""
    angles = {
        "left_elbow": 0.0,
        "right_elbow": 0.0,
        "left_shoulder": 0.0,
        "right_shoulder": 0.0,
        "left_knee": 0.0,
        "right_knee": 0.0,
        "left_hip": 0.0,
        "right_hip": 0.0,
        "torso_lean": 0.0,
        "arm_raise": 0.0,
    }
    
    # Get joint positions (low confidence threshold for far players)
    ls = get_keypoint_position(keypoints, "left_shoulder", 0.1)
    rs = get_keypoint_position(keypoints, "right_shoulder", 0.1)
    le = get_keypoint_position(keypoints, "left_elbow", 0.1)
    re = get_keypoint_position(keypoints, "right_elbow", 0.1)
    lw = get_keypoint_position(keypoints, "left_wrist", 0.1)
    rw = get_keypoint_position(keypoints, "right_wrist", 0.1)
    lh = get_keypoint_position(keypoints, "left_hip", 0.1)
    rh = get_keypoint_position(keypoints, "right_hip", 0.1)
    lk = get_keypoint_position(keypoints, "left_knee", 0.1)
    rk = get_keypoint_position(keypoints, "right_knee", 0.1)
    la = get_keypoint_position(keypoints, "left_ankle", 0.1)
    ra = get_keypoint_position(keypoints, "right_ankle", 0.1)
    
    # Left elbow angle (shoulder-elbow-wrist)
    if ls and le and lw:
        angles["left_elbow"] = calculate_angle(ls, le, lw)
    
    # Right elbow angle
    if rs and re and rw:
        angles["right_elbow"] = calculate_angle(rs, re, rw)
    
    # Left shoulder angle (elbow-shoulder-hip)
    if le and ls and lh:
        angles["left_shoulder"] = calculate_angle(le, ls, lh)
    
    # Right shoulder angle
    if re and rs and rh:
        angles["right_shoulder"] = calculate_angle(re, rs, rh)
    
    # Left knee angle (hip-knee-ankle)
    if lh and lk and la:
        angles["left_knee"] = calculate_angle(lh, lk, la)
    
    # Right knee angle
    if rh and rk and ra:
        angles["right_knee"] = calculate_angle(rh, rk, ra)
    
    # Left hip angle (shoulder-hip-knee)
    if ls and lh and lk:
        angles["left_hip"] = calculate_angle(ls, lh, lk)
    
    # Right hip angle
    if rs and rh and rk:
        angles["right_hip"] = calculate_angle(rs, rh, rk)
    
    # Torso lean (vertical alignment of shoulders to hips)
    if ls and rs and lh and rh:
        shoulder_mid = ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2)
        hip_mid = ((lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2)
        dx = shoulder_mid[0] - hip_mid[0]
        dy = hip_mid[1] - shoulder_mid[1]  # Y increases downward
        angles["torso_lean"] = math.degrees(math.atan2(dx, dy))
    
    # Arm raise (average height of wrists relative to shoulders)
    if lw and rw and ls and rs:
        shoulder_y = (ls[1] + rs[1]) / 2
        wrist_y = (lw[1] + rw[1]) / 2
        angles["arm_raise"] = shoulder_y - wrist_y  # Positive = above shoulders
    
    return angles


def classify_pose(keypoints: List[Dict]) -> Dict[str, Any]:
    """
    Classify the pose type based on keypoints.
    
    Returns dict with pose_type and confidence.
    
    Badminton pose types:
    - smash: Arm high, body leaning back
    - overhead: Arm raised to hit above head
    - serving: Arm raised, upright stance
    - lunge: One leg significantly more bent
    - forehand/backhand: Arm extended to side
    - ready: Slight crouch, balanced stance
    - standing: Upright, relaxed
    - recovery: Moving back to center
    """
    angles = calculate_body_angles(keypoints)
    
    # Get key positions for classification
    nose = get_keypoint_position(keypoints, "nose", 0.1)
    lw = get_keypoint_position(keypoints, "left_wrist", 0.1)
    rw = get_keypoint_position(keypoints, "right_wrist", 0.1)
    ls = get_keypoint_position(keypoints, "left_shoulder", 0.1)
    rs = get_keypoint_position(keypoints, "right_shoulder", 0.1)
    
    # Calculate useful metrics
    wrist_above_head = False
    wrist_above_shoulder = False
    arm_extended_wide = False
    
    # Check wrist positions
    if nose:
        if lw and lw[1] < nose[1]:
            wrist_above_head = True
        if rw and rw[1] < nose[1]:
            wrist_above_head = True
    
    if ls and lw and lw[1] < ls[1]:
        wrist_above_shoulder = True
    if rs and rw and rw[1] < rs[1]:
        wrist_above_shoulder = True
    
    # Check arm extension
    if nose:
        body_center_x = nose[0]
        if lw and abs(lw[0] - body_center_x) > 80:
            arm_extended_wide = True
        if rw and abs(rw[0] - body_center_x) > 80:
            arm_extended_wide = True
    
    # Knee bend analysis
    left_knee = angles["left_knee"]
    right_knee = angles["right_knee"]
    left_knee_bent = left_knee < 150 if left_knee > 0 else False
    right_knee_bent = right_knee < 150 if right_knee > 0 else False
    deep_knee_bend = left_knee < 120 or right_knee < 120
    knee_diff = abs(left_knee - right_knee) if (left_knee > 0 and right_knee > 0) else 0
    
    torso_lean = angles["torso_lean"]
    arm_raise = angles["arm_raise"]
    
    # Classification (priority order)
    pose_type = "ready"  # Default
    confidence = 0.5
    
    # 1. SMASH - Arm high, body leaning back
    if wrist_above_head and arm_raise > 30:
        if torso_lean < -5:
            pose_type = "smash"
            confidence = 0.85
    
    # 2. OVERHEAD - Arm raised above head
    elif wrist_above_head:
        pose_type = "overhead"
        confidence = 0.8
    
    # 3. SERVING - Arm raised, upright
    elif wrist_above_shoulder and abs(torso_lean) < 20:
        if not arm_extended_wide:
            pose_type = "serving"
            confidence = 0.75
    
    # 4. LUNGE - Asymmetric leg bend
    elif knee_diff > 25 and deep_knee_bend:
        pose_type = "lunge"
        confidence = 0.8
    
    # 5. FOREHAND/BACKHAND - Arm extended to side
    elif arm_extended_wide and not wrist_above_shoulder:
        if lw and rw and nose:
            if abs(lw[0] - nose[0]) > abs(rw[0] - nose[0]):
                pose_type = "backhand"
            else:
                pose_type = "forehand"
            confidence = 0.7
        else:
            pose_type = "forehand"
            confidence = 0.6
    
    # 6. READY - Balanced crouch
    elif left_knee_bent and right_knee_bent and knee_diff < 20:
        if abs(torso_lean) < 25:
            pose_type = "ready"
            confidence = 0.75
    
    # 7. RECOVERY - Moving back to position
    elif 15 < abs(torso_lean) < 35 and not deep_knee_bend:
        pose_type = "recovery"
        confidence = 0.6
    
    # 8. STANDING - Upright, relaxed
    elif left_knee > 155 and right_knee > 155 and abs(torso_lean) < 15:
        pose_type = "standing"
        confidence = 0.7
    
    return {
        "pose_type": pose_type,
        "confidence": confidence,
        "body_angles": angles
    }

# =============================================================================
# =============================================================================
# RAW TRACKER METRICS ACCUMULATOR (BoT-SORT diagnostics)
# =============================================================================
# Records unsupervised tracking-quality metrics across a video — no ground
# truth needed. Relies on badminton priors: ~2 players, persistent IDs, smooth
# motion, ~static court positions. Writes a summary JSON + per-frame JSONL to
# /cache/tracker_metrics/ and echoes a single-line [tracker-metrics] record to
# stdout per run so Modal logs can be scraped for anomalies over time.

class TrackerMetricsAccumulator:
    """
    Per-video accumulator for raw-tracker diagnostics. Fed directly from the
    raw tracker output BEFORE the downstream PlayerIdentityTracker runs, so
    the numbers reflect the tracker's own quality, not post-processing.

    Headline metrics:
      - id_switches_per_min    (lower is better)
      - coverage_any_player    (higher is better, ~1.0 ideal)
      - unique_track_ids       (high value = fragmentation)
      - teleports_per_min      (lower is better)
    """

    def __init__(self, video_id: str, tracker_type: str, fps: float,
                 width: int, height: int, total_frames: int,
                 output_dir: str = "/cache/tracker_metrics"):
        self.video_id = video_id
        self.tracker_type = tracker_type
        self.fps = float(fps) if fps else 0.0
        self.width = int(width)
        self.height = int(height)
        self.total_frames = int(total_frames)
        self.started_at = time.time()

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._frames_path = self.output_dir / f"{video_id}_{tracker_type}_frames.jsonl"
        self._frames_file = None  # lazy

        # Frame-level counters
        self.frames_seen = 0
        self.frames_with_any_track = 0
        self.frames_with_2_tracks = 0
        self.frames_with_untracked_det = 0
        self.total_detections = 0
        self.untracked_detections = 0

        # Per-track aggregates
        self.track_first_frame: Dict[int, int] = {}
        self.track_last_frame: Dict[int, int] = {}
        self.track_frame_count: Dict[int, int] = {}
        self.track_bbox_heights: Dict[int, list] = {}
        self.track_step_distances: Dict[int, list] = {}
        self.track_side_counts: Dict[int, Dict[str, int]] = {}
        self.track_keypoint_jitter: Dict[int, list] = {}
        self._track_prev_kp: Dict[int, tuple] = {}

        # Anomaly event counters
        self.teleport_events = 0
        self.court_flip_events = 0
        self.id_swap_events = 0

        # Previous-frame state for swap / teleport / side-flip detection
        self._prev_centers: Dict[int, tuple] = {}
        self._prev_side: Dict[int, str] = {}

    def _ensure_frames_file(self):
        if self._frames_file is None:
            self._frames_file = open(self._frames_path, "w")

    def update(self, frame_idx: int, frame_pts: float,
               track_ids, boxes, kpts_xy=None, kpts_conf=None,
               kp_conf_thresh: float = 0.3):
        """
        Record raw tracker output for one frame. Never raises — on any error,
        logs and no-ops so metric collection can't kill the processing run.
        """
        try:
            self._update_impl(frame_idx, frame_pts, track_ids, boxes,
                              kpts_xy, kpts_conf, kp_conf_thresh)
        except Exception as e:
            print(f"[tracker-metrics] update failed @ frame {frame_idx}: {e}")

    def _update_impl(self, frame_idx, frame_pts, track_ids, boxes,
                     kpts_xy, kpts_conf, kp_conf_thresh):
        self.frames_seen += 1

        tids = list(track_ids) if track_ids is not None else []
        n_dets = len(tids)
        n_untracked = sum(1 for t in tids if t is None or int(t) < 0)
        n_tracked = n_dets - n_untracked

        self.total_detections += n_dets
        self.untracked_detections += n_untracked
        if n_tracked > 0:
            self.frames_with_any_track += 1
        if n_tracked == 2:
            self.frames_with_2_tracks += 1
        if n_untracked > 0:
            self.frames_with_untracked_det += 1

        current_centers: Dict[int, tuple] = {}
        current_sides: Dict[int, str] = {}
        per_track_rows = []
        midline_x = self.width / 2.0 if self.width > 0 else 0.0

        for i, tid in enumerate(tids):
            if tid is None:
                continue
            tid = int(tid)
            if tid < 0:
                continue
            if boxes is None or i >= len(boxes):
                continue
            bx = boxes[i]
            x1, y1, x2, y2 = float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            bbox_h = max(0.0, y2 - y1)

            if tid not in self.track_first_frame:
                self.track_first_frame[tid] = frame_idx
                self.track_frame_count[tid] = 0
                self.track_bbox_heights[tid] = []
                self.track_step_distances[tid] = []
                self.track_side_counts[tid] = {"left": 0, "right": 0}
                self.track_keypoint_jitter[tid] = []
            self.track_last_frame[tid] = frame_idx
            self.track_frame_count[tid] += 1
            self.track_bbox_heights[tid].append(bbox_h)
            side = "left" if cx < midline_x else "right"
            self.track_side_counts[tid][side] += 1
            current_sides[tid] = side

            if tid in self._prev_centers:
                px, py = self._prev_centers[tid]
                step = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
                self.track_step_distances[tid].append(step)
                if self.width > 0 and step > self.width * 0.25:
                    self.teleport_events += 1
            if tid in self._prev_side and self._prev_side[tid] != side:
                self.court_flip_events += 1

            if kpts_xy is not None and kpts_conf is not None and i < len(kpts_xy):
                curr_xy = kpts_xy[i]
                curr_c = kpts_conf[i]
                prev = self._track_prev_kp.get(tid)
                if prev is not None:
                    prev_xy, prev_c = prev
                    jitters = []
                    for k in range(min(len(curr_xy), len(prev_xy))):
                        if (float(curr_c[k]) > kp_conf_thresh and
                                float(prev_c[k]) > kp_conf_thresh):
                            dx = float(curr_xy[k][0]) - float(prev_xy[k][0])
                            dy = float(curr_xy[k][1]) - float(prev_xy[k][1])
                            jitters.append((dx * dx + dy * dy) ** 0.5)
                    if jitters:
                        jitters.sort()
                        self.track_keypoint_jitter[tid].append(jitters[len(jitters) // 2])
                self._track_prev_kp[tid] = (curr_xy, curr_c)

            current_centers[tid] = (cx, cy)
            per_track_rows.append({
                "tid": tid,
                "cx": round(cx, 1), "cy": round(cy, 1),
                "h": round(bbox_h, 1),
                "side": side,
            })

        # ID-swap proxy: if curr_tid's nearest prev track is NOT curr_tid,
        # yet curr_tid existed in prev, flag a swap. Guarded by a max distance
        # so far-apart matches (both players are apart) don't count.
        if self.width > 0 and len(self._prev_centers) >= 2 and len(current_centers) >= 2:
            max_d = self.width * 0.1
            for curr_tid, (cx, cy) in current_centers.items():
                best_d = float("inf")
                best_prev = None
                for prev_tid, (px, py) in self._prev_centers.items():
                    d = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
                    if d < best_d:
                        best_d = d
                        best_prev = prev_tid
                if (best_prev is not None and best_prev != curr_tid and
                        curr_tid in self._prev_centers and best_d < max_d):
                    self.id_swap_events += 1

        self._prev_centers = current_centers
        self._prev_side = current_sides

        # Per-frame JSONL row (raw tracker slice only — keep it lean).
        self._ensure_frames_file()
        self._frames_file.write(json.dumps({
            "frame": frame_idx,
            "t": round(frame_pts, 3),
            "n_det": n_dets,
            "n_tracked": n_tracked,
            "n_untracked": n_untracked,
            "tracks": per_track_rows,
        }) + "\n")

    def finalize(self, identity_tracker_stats: Optional[Dict] = None) -> Dict:
        """Write summary JSON to disk and echo a single-line record to stdout."""
        try:
            if self._frames_file is not None:
                self._frames_file.flush()
                self._frames_file.close()
        except Exception:
            pass

        duration_sec = self.total_frames / self.fps if self.fps > 0 else 0
        duration_min = duration_sec / 60.0 if duration_sec > 0 else 0

        tracks_out = []
        for tid, cnt in self.track_frame_count.items():
            steps = sorted(self.track_step_distances.get(tid, []))
            median_step = steps[len(steps) // 2] if steps else 0.0
            max_step = steps[-1] if steps else 0.0
            heights = self.track_bbox_heights.get(tid, [])
            min_h = min(heights) if heights else 0.0
            max_h = max(heights) if heights else 0.0
            sides = self.track_side_counts.get(tid, {"left": 0, "right": 0})
            tot = sides["left"] + sides["right"]
            side_consistency = max(sides["left"], sides["right"]) / tot if tot > 0 else 0
            jitter = sorted(self.track_keypoint_jitter.get(tid, []))
            median_jitter = jitter[len(jitter) // 2] if jitter else 0.0
            tracks_out.append({
                "track_id": tid,
                "frames": cnt,
                "first_frame": self.track_first_frame[tid],
                "last_frame": self.track_last_frame[tid],
                "lifetime_frames": self.track_last_frame[tid] - self.track_first_frame[tid] + 1,
                "median_step_px": round(median_step, 2),
                "max_step_px": round(max_step, 2),
                "bbox_h_min": round(min_h, 1),
                "bbox_h_max": round(max_h, 1),
                "bbox_h_range": round(max_h - min_h, 1),
                "side_consistency": round(side_consistency, 3),
                "majority_side": "left" if sides["left"] >= sides["right"] else "right",
                "median_keypoint_jitter_px": round(median_jitter, 2),
            })
        tracks_out.sort(key=lambda t: t["frames"], reverse=True)
        long_tracks = [t for t in tracks_out if t["frames"] >= 30]

        coverage_2 = self.frames_with_2_tracks / self.frames_seen if self.frames_seen > 0 else 0
        coverage_any = self.frames_with_any_track / self.frames_seen if self.frames_seen > 0 else 0
        untracked_pct = self.untracked_detections / self.total_detections if self.total_detections > 0 else 0

        summary = {
            "video_id": self.video_id,
            "tracker_type": self.tracker_type,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "total_frames": self.total_frames,
            "frames_seen": self.frames_seen,
            "duration_sec": round(duration_sec, 2),
            "elapsed_sec": round(time.time() - self.started_at, 2),
            "id_switches": self.id_swap_events,
            "id_switches_per_min": round(self.id_swap_events / duration_min, 2) if duration_min > 0 else 0,
            "coverage_both_players": round(coverage_2, 4),
            "coverage_any_player": round(coverage_any, 4),
            "unique_track_ids": len(self.track_frame_count),
            "long_tracks_count": len(long_tracks),
            "teleport_events": self.teleport_events,
            "teleports_per_min": round(self.teleport_events / duration_min, 2) if duration_min > 0 else 0,
            "court_side_flips": self.court_flip_events,
            "untracked_detection_pct": round(untracked_pct, 4),
            "total_detections": self.total_detections,
            "untracked_detections": self.untracked_detections,
            "tracks": tracks_out,
            "identity_tracker": identity_tracker_stats or {},
            "frames_jsonl_path": str(self._frames_path),
        }

        summary_path = self.output_dir / f"{self.video_id}_{self.tracker_type}_summary.json"
        try:
            summary_path.write_text(json.dumps(summary, indent=2))
        except Exception as e:
            print(f"[tracker-metrics] failed to write summary: {e}")

        headline = {k: v for k, v in summary.items()
                    if k not in ("tracks", "identity_tracker", "frames_jsonl_path")}
        print(f"[tracker-metrics] {json.dumps(headline)}")
        print(f"[tracker-metrics] summary_path={summary_path}")
        print(f"[tracker-metrics] frames_path={self._frames_path}")
        return summary


# =============================================================================
# ROBUST PLAYER IDENTITY TRACKER
# =============================================================================
# Prevents skeleton ID swapping by maintaining stable player-to-skeleton mapping
# using velocity prediction, court-side priors, appearance heuristics, and
# swap detection/correction.

class PlayerIdentityTracker:
    """
    Maintains consistent player_id ↔ skeleton mapping throughout a video session.

    Rests on the FIXED-SIDES INVARIANT: an uploaded video is always exactly one
    badminton game, so each player stays on one side of the net for its whole
    duration. Court side is therefore ground truth for identity, not a hint.

    Design principles:
    1. CALIBRATION PHASE: First frame locks initial assignment by Y-sort,
       subsequent calibration frames use track-ID continuity (no re-sorting).
       Completion guarantees the two players hold DIFFERENT sides.
    2. HARD SIDE CONSTRAINT: after calibration a skeleton may only be assigned
       to the player who owns its side of the net. Each player is therefore
       chosen from its own disjoint candidate set, so the two assignments cannot
       trade places — a swap is not something to detect and repair, it is
       structurally impossible. A narrow NET_BAND_PX hysteresis band around the
       net keeps tight net play from dropping frames.
    3. VELOCITY PREDICTION: Predict expected position using an exponential
       moving average.
    4. COMPOSITE COST MATCHING: distance, velocity, area, track-ID and
       stickiness costs break ties WITHIN a player's own side.

    Superseded by principle 2 and deliberately removed: majority-vote smoothing
    over a sliding window, and swap detection/correction. Both existed to damp
    or repair assignment flips that the hard constraint cannot produce. See
    docs/2026-07-25-metric-pipeline-audit.md.

    Convention:
    - Player 0 = top of video (far side of court, smaller Y)
    - Player 1 = bottom of video (near side of court, larger Y)
    """

    def __init__(
        self,
        video_height: float,
        fps: float,
        video_width: float = 1920.0,
        net_left: Optional[Tuple[float, float]] = None,
        net_right: Optional[Tuple[float, float]] = None,
    ):
        self.video_height = video_height
        self.video_width = video_width
        self.fps = fps
        self.MAX_INST_VEL = max(40.0, 0.035 * max(video_width, video_height))

        # Court-side split: when manual net-line keypoints are provided, use
        # the actual net as the top/bottom divider. Otherwise fall back to the
        # video's pixel centre — which only works for near-perfect overhead
        # shots and fails badly on any tilted camera.
        if net_left is not None and net_right is not None:
            self.net_line: Optional[Tuple[float, float, float, float]] = (
                net_left[0], net_left[1], net_right[0], net_right[1]
            )
            # Fallback midline used only when computing side for very low / very high x
            # that falls outside the net-endpoint range.
            self.court_midline_y = (net_left[1] + net_right[1]) / 2.0
        else:
            self.net_line = None
            self.court_midline_y = video_height / 2.0

        # Per-player state (indexed by player_id: 0 or 1)
        self.positions: Dict[int, List[Dict]] = {0: [], 1: []}  # history of {x, y, frame}
        self.velocities: Dict[int, Tuple[float, float]] = {0: (0.0, 0.0), 1: (0.0, 0.0)}
        self.avg_areas: Dict[int, float] = {0: 0.0, 1: 0.0}  # running avg bbox area
        self.calibrated: Dict[int, bool] = {0: False, 1: False}
        self.last_track_ids: Dict[int, int] = {}  # player_id -> last YOLO track_id
        self.court_sides: Dict[int, str] = {0: "top", 1: "bottom"}  # locked court side

        # Calibration parameters
        self.CALIBRATION_FRAMES = 15  # Frames to establish baseline
        # Upper bound on extending calibration while both players still resolve
        # to the same court side (see _run_calibration). 300 frames = 10s at
        # 30fps — long enough to outlast a warm-up or a walk-on, short enough
        # that the fallback still leaves most of the video calibrated.
        self.CALIBRATION_MAX_FRAMES = 300
        self.calibration_observations: Dict[int, List[Tuple[float, float]]] = {0: [], 1: []}
        self.calibration_complete = False
        self.calibration_initial_locked = False  # True after first 2-player frame locks assignment
        self.frames_processed = 0

        # Tracking parameters
        self.VELOCITY_SMOOTHING = 0.3  # EMA alpha for velocity (lower = smoother)
        self.POSITION_HISTORY_LEN = 30  # Keep last N positions
        self.MAX_MATCH_DISTANCE = 250.0  # Max pixels for valid match
        self.AREA_SMOOTHING = 0.1  # EMA alpha for area

        # Hysteresis band around the net line, in pixels. A skeleton whose feet
        # fall inside this band is treated as claimable by EITHER player rather
        # than being excluded by the hard side constraint below — otherwise
        # tight net play, where a lunging front foot can cross the net line by a
        # few pixels, would drop frames. Scales with resolution.
        self.NET_BAND_PX = max(8.0, 0.01 * max(video_width, video_height))

        # Diagnostics. Two distinct things, deliberately NOT merged:
        #
        #   frames_unsplittable — 2+ skeletons were available but could not be
        #     split one-per-side, so a player was left unassigned. This is the
        #     failure mode the hard side constraint newly introduces, and the
        #     measurement that sizes NET_BAND_PX. Should be near zero.
        #   frames_single_skeleton — only one skeleton existed at all, so the
        #     second player was never assignable. Upstream pose coverage, not an
        #     identity problem, and common on real footage (pose routinely drops
        #     the far player). Counting these in the same bucket would drown the
        #     signal above in normal noise.
        self.frames_unsplittable = 0
        self.frames_single_skeleton = 0

        # Cost weights for composite matching. These now only break ties WITHIN
        # a player's own side of the net — the side itself is a hard constraint,
        # not a weighted term (see match_skeletons).
        self.W_DISTANCE = 1.0       # Weight for Euclidean distance cost
        self.W_VELOCITY = 0.6       # Weight for velocity-predicted distance
        self.W_COURT_SIDE = 0.8     # Only discriminates inside NET_BAND_PX now
        self.W_AREA = 0.2           # Weight for bbox area similarity
        self.W_TRACK_ID = 0.15      # Weight for YOLO track ID continuity (low — far player IDs are unreliable)
        self.W_STICKINESS = 0.5     # Weight for keeping same assignment as previous frame (hysteresis)

        # Previous-frame assignment map: skeleton_index -> player_id
        # Used for the stickiness cost term.
        self.prev_assignment: Dict[int, int] = {}  # skel_idx -> pid last frame
        self.prev_skel_centers: List[Tuple[float, float]] = []  # centres from previous frame
    
    def _predict_position(self, player_id: int) -> Optional[Tuple[float, float]]:
        """
        Predict next position for a player using last known position + velocity.
        Returns None if no history available.
        """
        if not self.positions[player_id]:
            return None
        last = self.positions[player_id][-1]
        vx, vy = self.velocities[player_id]
        return (last["x"] + vx, last["y"] + vy)
    
    def _update_velocity(self, player_id: int, new_x: float, new_y: float) -> None:
        """Update velocity estimate using Exponential Moving Average."""
        if not self.positions[player_id]:
            return
        last = self.positions[player_id][-1]
        dt_frames = max(1, self.frames_processed - last.get("frame", self.frames_processed - 1))
        # Instantaneous velocity (pixels per frame)
        inst_vx = (new_x - last["x"]) / dt_frames
        inst_vy = (new_y - last["y"]) / dt_frames
        speed = (inst_vx**2 + inst_vy**2)**0.5
        if speed > self.MAX_INST_VEL:
            scale = self.MAX_INST_VEL / speed
            inst_vx *= scale
            inst_vy *= scale
        # EMA update
        alpha = self.VELOCITY_SMOOTHING
        old_vx, old_vy = self.velocities[player_id]
        self.velocities[player_id] = (
            alpha * inst_vx + (1 - alpha) * old_vx,
            alpha * inst_vy + (1 - alpha) * old_vy
        )
    
    def _update_area(self, player_id: int, area: float) -> None:
        """Update running average of bounding box area."""
        if self.avg_areas[player_id] == 0.0:
            self.avg_areas[player_id] = area
        else:
            alpha = self.AREA_SMOOTHING
            self.avg_areas[player_id] = alpha * area + (1 - alpha) * self.avg_areas[player_id]
    
    def _add_position(self, player_id: int, x: float, y: float, frame: int) -> None:
        """Record a position and maintain history length."""
        self.positions[player_id].append({"x": x, "y": y, "frame": frame})
        if len(self.positions[player_id]) > self.POSITION_HISTORY_LEN:
            self.positions[player_id].pop(0)
    
    def _get_court_side(self, y: float, x: Optional[float] = None) -> str:
        """
        Determine which side of the court a point is on.

        When the manual net-line keypoints are available, use the actual
        net's y-at-x (linearly interpolated between net_left and net_right)
        so tilted-camera frames correctly identify which side of the NET a
        player is on — not which side of the arbitrary pixel midline.
        """
        if x is not None:
            return "top" if y < self._net_y_at(x) else "bottom"
        return "top" if y < self.court_midline_y else "bottom"
    
    def _net_y_at(self, x: float) -> float:
        """The net line's y at a given x, or the fallback midline."""
        if self.net_line is not None:
            x0, y0, x1, y1 = self.net_line
            dx = x1 - x0
            if abs(dx) > 1e-6:
                return y0 + ((x - x0) / dx) * (y1 - y0)
        return self.court_midline_y

    def _in_net_band(self, y: float, x: float) -> bool:
        """Is this point close enough to the net that its side is ambiguous?

        Inside the band the hard side constraint is relaxed so a lunging front
        foot crossing the net line by a few pixels does not cost a frame.
        """
        return abs(y - self._net_y_at(x)) <= self.NET_BAND_PX

    def _claimable_skeletons(
        self, player_id: int, skeletons: List[Dict]
    ) -> List[int]:
        """Indices of skeletons this player is allowed to be assigned to.

        The hard constraint: a skeleton belongs to the player who owns its side
        of the net. Because the two players hold different sides (guaranteed by
        _run_calibration), the two candidate lists are disjoint except inside
        the net band — which is what makes swaps structurally impossible.
        """
        expected = self.court_sides[player_id]
        out: List[int] = []
        for idx, skel in enumerate(skeletons):
            sx, sy = skel["center"]
            if self._get_court_side(sy, sx) == expected or self._in_net_band(sy, sx):
                out.append(idx)
        return out

    def _compute_assignment_cost(
        self,
        player_id: int,
        skeleton: Dict,
        skeleton_center: Tuple[float, float],
        skeleton_index: int = -1,
    ) -> float:
        """
        Compute composite cost of assigning a skeleton to a player_id.
        Lower cost = better match.

        Components:
        1. Distance to last known position (or predicted position)
        2. Distance to velocity-predicted position
        3. Court-side consistency penalty
        4. Bounding box area similarity
        5. YOLO track ID continuity bonus (low weight — unreliable for far player)
        6. Assignment stickiness — bonus for keeping same pid↔skeleton as last frame
        """
        cost = 0.0
        sx, sy = skeleton_center

        # --- Component 1: Distance to last known position ---
        if self.positions[player_id]:
            last = self.positions[player_id][-1]
            dist = ((sx - last["x"])**2 + (sy - last["y"])**2)**0.5
            # Normalize by max match distance
            cost += self.W_DISTANCE * min(dist / self.MAX_MATCH_DISTANCE, 2.0)
        else:
            # No history - use court-side prior only
            cost += self.W_DISTANCE * 1.0  # Neutral cost

        # --- Component 2: Distance to velocity-predicted position ---
        predicted = self._predict_position(player_id)
        if predicted is not None:
            pred_dist = ((sx - predicted[0])**2 + (sy - predicted[1])**2)**0.5
            cost += self.W_VELOCITY * min(pred_dist / self.MAX_MATCH_DISTANCE, 2.0)

        # --- Component 3: Court-side consistency ---
        if self.calibrated[player_id]:
            expected_side = self.court_sides[player_id]
            actual_side = self._get_court_side(sy, sx)
            if actual_side != expected_side:
                cost += self.W_COURT_SIDE * 1.5  # Heavy penalty for wrong side
        else:
            # During calibration, use Y-position convention (Player 0 = top)
            if player_id == 0:
                # Player 0 should be near top (small Y) - penalize large Y
                cost += self.W_COURT_SIDE * (sy / self.video_height)
            else:
                # Player 1 should be near bottom (large Y) - penalize small Y
                cost += self.W_COURT_SIDE * (1.0 - sy / self.video_height)

        # --- Component 4: Bounding box area similarity ---
        if self.avg_areas[player_id] > 0 and skeleton.get("area", 0) > 0:
            area_ratio = skeleton["area"] / self.avg_areas[player_id]
            # Penalize large deviations from expected area
            area_diff = abs(1.0 - area_ratio)
            cost += self.W_AREA * min(area_diff, 2.0)

        # --- Component 5: YOLO track ID continuity ---
        if player_id in self.last_track_ids and skeleton.get("track_id", -1) >= 0:
            if skeleton["track_id"] == self.last_track_ids[player_id]:
                cost -= self.W_TRACK_ID * 0.5  # Bonus for same track ID
            # No penalty for different track ID (YOLO may reassign)

        # --- Component 6: Assignment stickiness (hysteresis) ---
        # Match this skeleton to a previous-frame skeleton by proximity,
        # then reward keeping the same player_id assignment.
        if skeleton_index >= 0 and self.prev_skel_centers:
            matched_prev_idx = self._match_to_prev_skeleton(sx, sy)
            if matched_prev_idx is not None and matched_prev_idx in self.prev_assignment:
                if self.prev_assignment[matched_prev_idx] == player_id:
                    cost -= self.W_STICKINESS  # Reward keeping same assignment
                else:
                    cost += self.W_STICKINESS * 0.3  # Small penalty for switching

        return cost

    def _match_to_prev_skeleton(self, sx: float, sy: float) -> Optional[int]:
        """Find the closest previous-frame skeleton to (sx, sy). Returns index or None."""
        if not self.prev_skel_centers:
            return None
        best_idx = None
        best_dist = float("inf")
        for idx, (px, py) in enumerate(self.prev_skel_centers):
            d = ((sx - px)**2 + (sy - py)**2)**0.5
            if d < best_dist:
                best_dist = d
                best_idx = idx
        # Only match if reasonably close (half the max match distance)
        if best_dist < self.MAX_MATCH_DISTANCE:
            return best_idx
        return None
    
    def _run_calibration(self, skeletons: List[Dict]) -> None:
        """
        During calibration phase, collect position observations and establish
        court-side assignments based on consistent Y-position patterns.

        IMPORTANT: The very first frame with >=2 skeletons uses Y-sort to lock
        the initial player_id -> track_id mapping. All subsequent calibration
        frames use track-ID / proximity continuity instead of re-sorting by Y,
        which prevents frame-to-frame flicker when players are at similar heights.
        """
        if len(skeletons) < 2:
            # One skeleton. Without a net line its side is unknowable, so it
            # waits for a frame with two. With the net line from the marks,
            # its side IS its identity (the fixed-sides invariant), and waiting
            # would be wrong: on a recording whose far player is never
            # detected, no frame ever holds two, calibration never ended and
            # the whole video emitted no player (IMG_4795, 2026-09-28).
            if self.net_line is not None and skeletons:
                skel = skeletons[0]
                cx, cy = skel["center"]
                pid = 0 if self._get_court_side(cy, cx) == "top" else 1
                self.calibration_observations[pid].append(skel["center"])
                self._add_position(pid, cx, cy, self.frames_processed)
                self._update_area(pid, skel.get("area", 0))
                if skel.get("track_id", -1) >= 0:
                    self.last_track_ids[pid] = skel["track_id"]
                self._complete_calibration_from_net_line()
            return

        if not self.calibration_initial_locked:
            # --- FIRST 2-PLAYER FRAME: sort by Y to establish initial mapping ---
            sorted_skels = sorted(skeletons[:2], key=lambda s: s["center"][1])
            for pid, skel in enumerate(sorted_skels):
                center = skel["center"]
                self.calibration_observations[pid].append(center)
                self._add_position(pid, center[0], center[1], self.frames_processed)
                self._update_area(pid, skel.get("area", 0))
                if skel.get("track_id", -1) >= 0:
                    self.last_track_ids[pid] = skel["track_id"]
            self.calibration_initial_locked = True
        else:
            # --- SUBSEQUENT CALIBRATION FRAMES: match by proximity to last known position ---
            # This avoids re-sorting by Y which causes flicker when players are close
            for pid in range(2):
                best_skel = None
                best_dist = float("inf")
                last_pos = self.positions[pid][-1] if self.positions[pid] else None

                for skel in skeletons[:4]:  # check up to 4 candidates
                    cx, cy = skel["center"]
                    # Prefer matching by YOLO track_id first
                    if (pid in self.last_track_ids and
                            skel.get("track_id", -1) >= 0 and
                            skel["track_id"] == self.last_track_ids[pid]):
                        best_skel = skel
                        break
                    # Fall back to proximity
                    if last_pos is not None:
                        d = ((cx - last_pos["x"])**2 + (cy - last_pos["y"])**2)**0.5
                        if d < best_dist:
                            best_dist = d
                            best_skel = skel

                if best_skel is not None:
                    center = best_skel["center"]
                    self.calibration_observations[pid].append(center)
                    self._add_position(pid, center[0], center[1], self.frames_processed)
                    self._update_area(pid, best_skel.get("area", 0))
                    if best_skel.get("track_id", -1) >= 0:
                        self.last_track_ids[pid] = best_skel["track_id"]

        # Check if calibration is complete
        if self.frames_processed >= self.CALIBRATION_FRAMES:
            obs = {pid: self.calibration_observations[pid] for pid in (0, 1)}
            if not (obs[0] and obs[1]):
                # Without a net line a side can only be locked once both
                # players have been seen: keep collecting rather than
                # half-calibrating. With one, the net decides.
                self._complete_calibration_from_net_line()
                return

            avg_y = {pid: sum(o[1] for o in obs[pid]) / len(obs[pid]) for pid in (0, 1)}
            avg_x = {pid: sum(o[0] for o in obs[pid]) / len(obs[pid]) for pid in (0, 1)}

            # Refine the fallback midline BEFORE deriving sides from it.
            # This ordering is load-bearing: it used to run *after* the
            # assignment below, so both players were classified against the raw
            # pixel centre and could land on the same side — and the refinement
            # then cemented that state for the rest of the video. Placing the
            # midline midway between the two observed players makes opposite
            # sides automatic whenever no net line is available.
            self.court_midline_y = (avg_y[0] + avg_y[1]) / 2.0

            sides = {pid: self._get_court_side(avg_y[pid], avg_x[pid]) for pid in (0, 1)}

            if sides[0] == sides[1]:
                # Both players resolved to the same side. With a real net line
                # this means the calibration window is unrepresentative — a
                # warm-up, players walking on, one player fetching the shuttle —
                # not a geometry error. Keep collecting and re-evaluate.
                if self.frames_processed < self.CALIBRATION_MAX_FRAMES:
                    return

                # Waited long enough: the net line is empirically contradicted
                # for this clip, so drop it and split by relative position,
                # which cannot yield equal sides. Keeping the net line here
                # would lock an assignment that live classification then
                # disagrees with on every frame.
                print(
                    "[TRACKER] Both players stayed on one side of the net line for "
                    f"{self.frames_processed} frames; ignoring the net line and "
                    "splitting players by relative position"
                )
                self.net_line = None
                top_pid = 0 if avg_y[0] <= avg_y[1] else 1
                sides = {top_pid: "top", 1 - top_pid: "bottom"}

            for pid in (0, 1):
                self.court_sides[pid] = sides[pid]
                self.calibrated[pid] = True

            self.calibration_complete = True

    def _complete_calibration_from_net_line(self) -> None:
        """End calibration on the net line's word, once the window has passed.

        Only when a net line exists and only one side has been seen: the net
        fixes the sides (player 0 above it, player 1 below, this class's
        convention), so the side-constrained matching can run from here on and
        a second player arriving later is claimed by the other side. With both
        sides seen, _run_calibration's own two-player path decides as before.
        """
        if self.net_line is None or self.frames_processed < self.CALIBRATION_FRAMES:
            return
        seen = [pid for pid in (0, 1) if self.calibration_observations[pid]]
        if len(seen) != 1:
            return
        for pid in (0, 1):
            self.court_sides[pid] = "top" if pid == 0 else "bottom"
            self.calibrated[pid] = True
        self.calibration_complete = True

    def match_skeletons(
        self,
        active_skeletons: List[Dict],
        frame_number: int
    ) -> List[Tuple[int, Dict, Any]]:
        """
        Main entry point: match active skeletons to player IDs.

        Returns list of (player_id, keypoints, confidences) tuples. May return
        fewer than 2 entries — a player with no claimable skeleton on its side is
        left unassigned rather than guessed at.

        Post-calibration, court side is a HARD constraint; the composite cost
        (distance, velocity, area, track-ID, stickiness) only breaks ties within
        a player's own side.
        """
        self.frames_processed = frame_number

        if not active_skeletons:
            return []

        # --- CALIBRATION PHASE ---
        if not self.calibration_complete:
            self._run_calibration(active_skeletons)

            # During calibration, return assignments from calibration state
            # (which already used track-ID continuity after the first frame)
            result = []
            for pid in range(2):
                if self.positions[pid]:
                    last = self.positions[pid][-1]
                    # Find the skeleton closest to this player's last known position
                    best_skel = None
                    best_dist = float("inf")
                    for skel in active_skeletons:
                        cx, cy = skel["center"]
                        d = ((cx - last["x"])**2 + (cy - last["y"])**2)**0.5
                        if d < best_dist:
                            best_dist = d
                            best_skel = skel
                    if best_skel is not None:
                        result.append((pid, best_skel["kpts"], best_skel.get("conf")))

            # Update prev state for stickiness in next frame
            self.prev_skel_centers = [s["center"] for s in active_skeletons[:2]]
            self.prev_assignment = {}
            for pid, _, _ in result:
                for idx, skel in enumerate(active_skeletons[:2]):
                    if self.positions[pid]:
                        last = self.positions[pid][-1]
                        if abs(skel["center"][0] - last["x"]) < 1 and abs(skel["center"][1] - last["y"]) < 1:
                            self.prev_assignment[idx] = pid
                            break

            return result

        # --- MAIN MATCHING (post-calibration): HARD SIDE CONSTRAINT ---
        # Each player may only be assigned a skeleton on its own side of the net
        # (plus the narrow NET_BAND_PX ambiguity band). The two candidate sets
        # are therefore disjoint outside that band, so no ordering of costs can
        # make the players trade places. This replaces the old global 2xN
        # assignment plus majority-vote smoothing plus swap detection/correction:
        # a swap is not detected and repaired, it cannot be represented.
        cost_matrix = [
            [
                self._compute_assignment_cost(pid, skel, skel["center"], skeleton_index=skel_idx)
                for skel_idx, skel in enumerate(active_skeletons)
            ]
            for pid in range(2)
        ]

        candidates = {pid: self._claimable_skeletons(pid, active_skeletons) for pid in (0, 1)}

        # Prefer placing BOTH players: cheapest pair of distinct skeletons drawn
        # from their respective candidate sets.
        assignments: List[Tuple[int, int]] = []
        best_pair_cost = float("inf")
        for i in candidates[0]:
            for j in candidates[1]:
                if i == j:
                    continue  # only reachable inside the net band
                pair_cost = cost_matrix[0][i] + cost_matrix[1][j]
                if pair_cost < best_pair_cost:
                    best_pair_cost = pair_cost
                    assignments = [(0, i), (1, j)]

        if not assignments:
            # No disjoint pair available — one player is not visible on its side
            # this frame, or both can only claim the same band skeleton. Place
            # the better-supported player and leave the other unassigned rather
            # than guessing: a missing frame costs a longer dt in the speed
            # calculation, a wrong frame corrupts both players' statistics.
            singles = [
                (min(cost_matrix[pid][k] for k in candidates[pid]), pid)
                for pid in (0, 1)
                if candidates[pid]
            ]
            if singles:
                _, pid = min(singles)
                best_idx = min(candidates[pid], key=lambda k: cost_matrix[pid][k])
                assignments = [(pid, best_idx)]
            # Only count this against the constraint when there WERE two
            # skeletons to split. With one skeleton a disjoint pair is impossible
            # by definition, and single-skeleton frames are common — lumping them
            # in would make the counter track pose coverage instead of the
            # constraint's own failure mode.
            if len(active_skeletons) >= 2:
                self.frames_unsplittable += 1
            else:
                self.frames_single_skeleton += 1

        # --- BUILD RESULTS AND UPDATE STATE ---
        result = []
        new_prev_assignment: Dict[int, int] = {}
        for pid, skel_idx in assignments:
            if skel_idx < len(active_skeletons):
                skel = active_skeletons[skel_idx]
                center = skel["center"]

                # Validate match distance before updating state
                predicted = self._predict_position(pid)
                if predicted is not None:
                    dist = ((center[0] - predicted[0])**2 + (center[1] - predicted[1])**2)**0.5
                    if dist > self.MAX_MATCH_DISTANCE * 2:
                        print(f"[TRACKER] Large jump for Player {pid} at frame {frame_number}: "
                              f"{dist:.0f}px (keeping assignment but not updating velocity)")
                        self._add_position(pid, center[0], center[1], frame_number)
                    else:
                        # Normal update
                        self._update_velocity(pid, center[0], center[1])
                        self._add_position(pid, center[0], center[1], frame_number)
                else:
                    # First match after calibration
                    self._add_position(pid, center[0], center[1], frame_number)

                self._update_area(pid, skel.get("area", 0))
                if skel.get("track_id", -1) >= 0:
                    self.last_track_ids[pid] = skel["track_id"]

                new_prev_assignment[skel_idx] = pid
                result.append((pid, skel["kpts"], skel.get("conf")))

        # Update previous-frame state for next iteration
        self.prev_skel_centers = [s["center"] for s in active_skeletons[:max(new_prev_assignment.keys()) + 1]] if new_prev_assignment else []
        self.prev_assignment = new_prev_assignment

        return result
    
    def get_last_position(self, player_id: int) -> Optional[Dict]:
        """Get the last known position for a player (for speed calculation)."""
        if self.positions[player_id]:
            return self.positions[player_id][-1]
        return None
    
    def get_stats(self) -> Dict:
        """Get tracker statistics for logging."""
        return {
            "calibration_complete": self.calibration_complete,
            # Swaps are structurally impossible under the hard side constraint,
            # so there is no swap counter. These are the replacement signals —
            # see the comments on the fields for why they are kept apart.
            "frames_unsplittable": self.frames_unsplittable,
            "frames_single_skeleton": self.frames_single_skeleton,
            "net_line_used": self.net_line is not None,
            "court_midline_y": self.court_midline_y,
            "player_0_side": self.court_sides[0],
            "player_1_side": self.court_sides[1],
            "player_0_positions": len(self.positions[0]),
            "player_1_positions": len(self.positions[1]),
        }


# =============================================================================
# WORKER HELPERS — shared between Phase 1 (_process_video_worker) and Phase 2
# (_process_analytics_worker, added in Task 5).
# =============================================================================
# These functions are extracted from the original monolithic worker so the
# two-phase pipeline can reuse them. They take explicit parameters instead of
# closing over worker-local state, and accept `send_log` / `send_status_update`
# callbacks so the calling worker can route messages with the right `phase`.
# =============================================================================


async def _download_video_to_cache(
    video_id: str,
    video_url: str,
    send_log,
) -> "Path":
    """
    Stream a video from a signed Supabase Storage URL to `/cache/{video_id}.mp4`.

    Used by both Phase 1 and Phase 2 workers. The signed URL is single-use and
    valid for ~1 hour. Logs download progress to `send_log` every ~5 seconds.

    Returns the local cache path. Raises on HTTP errors.
    """
    import httpx

    video_path = Path(f"/cache/{video_id}.mp4")

    async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=600.0)) as client:
        async with client.stream("GET", video_url) as response:
            response.raise_for_status()
            content_length = response.headers.get("content-length")
            total_bytes = int(content_length) if content_length else None
            downloaded = 0
            last_log = time.time()

            with open(video_path, "wb") as f:
                async for chunk in response.aiter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)
                    downloaded += len(chunk)

                    now = time.time()
                    if now - last_log >= 5.0:
                        if total_bytes:
                            pct = downloaded / total_bytes * 100
                            await send_log(
                                f"Downloading... {downloaded / (1024*1024):.0f}/"
                                f"{total_bytes / (1024*1024):.0f} MB ({pct:.0f}%)",
                                "info", "processing"
                            )
                        else:
                            await send_log(
                                f"Downloading... {downloaded / (1024*1024):.0f} MB",
                                "info", "processing"
                            )
                        last_log = now

    return video_path


async def _run_tracknet_pass(
    video_path: "Path",
    send_log,
    shuttle_tracker=None,
) -> Tuple[Dict[int, Dict[str, Any]], bool]:
    """
    Run TrackNetV3 shuttle tracking over the full video.

    Returns `(tracknet_positions, tracknet_available)` where positions is a
    `{frame_num: {x, y, visible}}` dict. If TrackNet weights are not present
    on the models volume, returns `({}, False)`.

    Logs all progress through the caller-supplied `send_log` callback.
    """
    tracknet_positions: Dict[int, Dict[str, Any]] = {}
    tracknet_available = False

    tracknet_model_path = f"{MODELS_PATH}/tracknet/TrackNet_best.pt"
    inpaintnet_model_path = f"{MODELS_PATH}/tracknet/InpaintNet_best.pt"

    if not os.path.exists(tracknet_model_path):
        await send_log(
            "TrackNet model not found - using YOLO shuttle detection only. "
            "Upload TrackNet weights to /tracknet/ for improved shuttle tracking.",
            "info", "model"
        )
        return tracknet_positions, tracknet_available

    try:
        sys.path.insert(0, "/root")
        from tracknet.inference import TrackNetInference

        await send_log("Loading TrackNetV3 for shuttle tracking...", "info", "model")
        tracker = TrackNetInference(device="cuda")
        tracker.load_weights(
            tracknet_model_path,
            inpaintnet_model_path if os.path.exists(inpaintnet_model_path) else None,
        )
        await send_log("TrackNetV3 loaded, running shuttle tracking pass...", "info", "model")

        # The synchronous inference loop must not re-enter the running event loop.
        loop = asyncio.get_running_loop()

        def tracknet_log(msg: str):
            asyncio.run_coroutine_threadsafe(send_log(msg, "info", "model"), loop).result(timeout=15)

        tracknet_positions = await asyncio.to_thread(
            tracker.track_video,
            str(video_path),
            # 32 sequences/batch × seq_len=8 = 256 frames/GPU call. A10G has
            # 24 GB; with fp16 model+inputs this stays well under 4 GB even
            # at 1080p input (TrackNet downsamples to 512×288 internally).
            batch_size=32,
            log_callback=tracknet_log,
            heatmap_callback=shuttle_tracker.heatmap if shuttle_tracker is not None else None,
            repeats_callback=shuttle_tracker.repeated if shuttle_tracker is not None else None,
        )
        tracknet_available = True

        visible_count = sum(1 for p in tracknet_positions.values() if p.get("visible"))
        total_tracked = len(tracknet_positions)
        pct = 100 * visible_count / max(total_tracked, 1)
        await send_log(
            f"TrackNet: shuttle detected in {visible_count}/{total_tracked} frames "
            f"({pct:.1f}%)",
            "success", "model"
        )
    except Exception as e:
        await send_log(f"TrackNet unavailable: {e}", "warning", "model")
        print(f"[MODAL] TrackNet error: {e}")

    return tracknet_positions, tracknet_available


# Good-Badminton shuttlecock detector (Apache-2.0, yo-WASSUP/Good-Badminton
# v0.1.0). Params mirror their ShuttlecockTracker defaults.
GB_BALL_MODEL_PATH = f"{MODELS_PATH}/gb_ball/yolo11s-ball.pt"
GB_BALL_CONF = 0.18
GB_BALL_MAX_AREA_RATIO = 0.004
GB_BALL_MAX_ASPECT = 4.0


def _gb_ball_detect_sync(video_path: str, model) -> Dict[int, Dict[str, Any]]:
    """Blocking full-video pass with the GB ball detector, batched 32 frames."""
    import cv2

    positions: Dict[int, Dict[str, Any]] = {}
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("GB ball pass could not open video")
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1
    frame_area = float(width * height)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    batch: List[Any] = []
    batch_idx: List[int] = []
    frame_idx = 0

    def flush():
        if not batch:
            return
        preds = model(batch, conf=GB_BALL_CONF, verbose=False)
        for fi, pred in zip(batch_idx, preds):
            best = None
            if pred.boxes is not None and len(pred.boxes) > 0:
                xywh = pred.boxes.xywh.cpu().numpy()
                confs = pred.boxes.conf.cpu().numpy()
                for (cx, cy, w, h), conf in zip(xywh, confs):
                    if w * h / frame_area > GB_BALL_MAX_AREA_RATIO:
                        continue
                    aspect = max(w, h) / max(min(w, h), 1e-6)
                    if aspect > GB_BALL_MAX_ASPECT:
                        continue
                    if best is None or conf > best[2]:
                        best = (float(cx), float(cy), float(conf))
            if best is not None:
                positions[fi] = {"x": best[0], "y": best[1], "visible": True}
            else:
                positions[fi] = {"x": 0, "y": 0, "visible": False}
        batch.clear()
        batch_idx.clear()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        batch.append(frame)
        batch_idx.append(frame_idx)
        if len(batch) >= 32:
            flush()
            if total and frame_idx % 2048 < 32:
                print(f"[MODAL] [phase1] GB ball pass: {frame_idx}/{total}")
        frame_idx += 1
    flush()
    cap.release()
    return positions


async def _run_gb_ball_pass(
    video_path: "Path",
    send_log,
) -> Dict[int, Dict[str, Any]]:
    """
    Run the Good-Badminton yolo11s-ball shuttlecock detector over the full
    video. Returns `{frame_num: {x, y, visible}}`.

    Raises RuntimeError if the weight is missing: a gb_fusion run must never
    silently degrade to legacy, or the A/B comparison is poisoned.
    """
    from ultralytics import YOLO

    if not os.path.exists(GB_BALL_MODEL_PATH):
        raise RuntimeError(
            "pipeline_variant=gb_fusion but the GB ball weight is missing at "
            f"{GB_BALL_MODEL_PATH}. Upload it with backend/upload_gb_ball.py."
        )

    await send_log("Loading Good-Badminton ball detector (yolo11s-ball)...", "info", "model")
    model = YOLO(GB_BALL_MODEL_PATH)
    await send_log("GB ball detector loaded, running full-video pass...", "info", "model")
    positions = await asyncio.to_thread(_gb_ball_detect_sync, str(video_path), model)

    visible = sum(1 for p in positions.values() if p.get("visible"))
    pct = 100 * visible / max(len(positions), 1)
    await send_log(
        f"GB ball detector: shuttle detected in {visible}/{len(positions)} frames ({pct:.1f}%)",
        "success", "model",
    )
    return positions


def _merge_shuttle_sources(
    tracknet_positions: Dict[int, Dict[str, Any]],
    gb_positions: Dict[int, Dict[str, Any]],
) -> Dict[int, Dict[str, Any]]:
    """
    Fuse per-frame shuttle positions: TrackNet wins where visible, the GB
    detector fills the gaps. Visible entries gain a `source` tag
    ('tracknet' | 'gb_yolo') that the detection loop propagates into each
    frame's shuttle_position.
    """
    merged: Dict[int, Dict[str, Any]] = {}
    for fn, pos in tracknet_positions.items():
        if pos.get("visible"):
            merged[fn] = {**pos, "source": "tracknet"}
    for fn, pos in gb_positions.items():
        if fn in merged:
            continue
        if pos.get("visible"):
            merged[fn] = {**pos, "source": "gb_yolo"}
        else:
            merged[fn] = {"x": 0, "y": 0, "visible": False}
    for fn, pos in tracknet_positions.items():
        if fn not in merged:
            merged[fn] = pos
    return merged


async def _run_detection_only_loop(
    video_path: "Path",
    total_frames: int,
    fps: float,
    width: int,
    height: int,
    video_id: str,
    tracknet_positions: Dict[int, Dict[str, Any]],
    tracknet_available: bool,
    manual_court_keypoints: Optional[Dict],
    send_log,
    send_status_update,
    shuttle_tracker=None,
) -> List[Dict[str, Any]]:
    """
    Run a stripped-down per-frame YOLO loop for Phase 1: detection model ONLY,
    no pose, no tracking, no skeleton accumulation. Emits a slim skeleton_frames
    list containing only `frame`, `timestamp`, `badminton_detections`, and
    `shuttle_position` for each frame.

    This is what the shot-gap rally detector (`detect_rallies_from_shots`)
    consumes from skeleton_frames — it only reads `frame`, `timestamp`, and
    `shuttle_position`. The richer per-frame skeleton data (`players`,
    `keypoints`, `pose_classifications`) is rebuilt in Phase 2's full YOLO loop.
    """
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO

    # Phase-1 YOLO inference batch size. 16 frames/call is the sweet spot:
    # ~5x throughput over per-frame inference (kernel-launch overhead
    # dominates for small detection models), without bloating GPU memory
    # at 1080p input. Larger batches give diminishing returns and risk
    # stretching the 2s progress cadence between updates.
    DETECT_BATCH_SIZE = 16
    yolo_half = torch.cuda.is_available()

    # Load detection model only (no pose).
    await send_log("Loading badminton detection model...", "info", "model")
    badminton_model_path = f"{MODELS_PATH}/badminton/best.pt"
    if os.path.exists(badminton_model_path):
        detection_model = YOLO(badminton_model_path)
        await send_log("Custom badminton model loaded", "success", "model")
    else:
        detection_model = YOLO("yolo11n.pt")
        await send_log("Using COCO model (custom model not found)", "info", "model")

    # Warmup at the actual batch size so the first real batch doesn't pay
    # the cudnn autotune cost — that delay would otherwise hit the user's
    # ETA on the first progress emission and look like a stall.
    dummy_batch = [np.zeros((640, 640, 3), dtype=np.uint8) for _ in range(DETECT_BATCH_SIZE)]
    _ = detection_model(dummy_batch, verbose=False, half=yolo_half)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Failed to open video file for detection loop")

    # Court polygon for shuttle ROI filtering (mirrors the full-loop logic
    # for consistency between Phase 1 and Phase 2 rally detection).
    court_polygon = None
    if manual_court_keypoints:
        try:
            corners = []
            for key in ["top_left", "top_right", "bottom_right", "bottom_left"]:
                if key in manual_court_keypoints and manual_court_keypoints[key]:
                    pt = manual_court_keypoints[key]
                    corners.append([float(pt[0]), float(pt[1])])
            if len(corners) == 4:
                corners_np = np.array(corners, dtype=np.float32)
                center = corners_np.mean(axis=0)
                expanded = center + (corners_np - center) * 1.02
                court_polygon = expanded.astype(np.int32)
        except Exception as e:
            await send_log(f"Court ROI init error (detection loop): {e}", "warning", "court")

    shuttle_court_polygon = None
    if court_polygon is not None:
        court_center = court_polygon.astype(np.float32).mean(axis=0)
        expanded = court_polygon.astype(np.float32).copy()
        for i in range(len(expanded)):
            expanded[i][0] = court_center[0] + (expanded[i][0] - court_center[0]) * 1.40
            if expanded[i][1] < court_center[1]:
                expanded[i][1] = 0
            else:
                expanded[i][1] = court_center[1] + (expanded[i][1] - court_center[1]) * 1.40
        shuttle_court_polygon = expanded.astype(np.int32)

    def _shuttle_in_court(sx, sy) -> bool:
        if shuttle_court_polygon is None:
            return True
        return cv2.pointPolygonTest(
            shuttle_court_polygon, (float(sx), float(sy)), measureDist=False
        ) >= 0

    # Static-cluster filtering (rejects fixed false positives like logos).
    _fps_scale = 30.0 / fps if fps > 0 else 1.0
    SHUTTLE_STATIC_DIST = max(4, int(0.013 * max(width, height) * _fps_scale))
    SHUTTLE_MIN_MOVE = max(2, int(0.007 * max(width, height) * _fps_scale))
    SHUTTLE_STATIC_COUNT = 3
    shuttle_static_clusters: List[Dict[str, Any]] = []
    prev_shuttle_pos: Optional[Dict[str, float]] = None

    skeleton_frames: List[Dict[str, Any]] = []
    frame_count = 0
    processed_count = 0
    last_progress = time.time()
    phase_start = time.time()

    while True:
        # Keep the established shot-detector clock separate from the source
        # PTS for the selected shuttle (OpenCV reports it AFTER each read).
        batch_frames: List[Any] = []
        batch_pts: List[float] = []
        source_pts: List[float] = []
        for _ in range(DETECT_BATCH_SIZE):
            frame_pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            ret, frame = cap.read()
            if not ret:
                break
            batch_frames.append(frame)
            batch_pts.append(frame_pts)
            source_pts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
        if not batch_frames:
            break

        # One GPU call for the whole batch. Ultralytics accepts a list of
        # BGR numpy frames and returns a list of Results in input order.
        detection_results_batch = detection_model(
            batch_frames, verbose=False, half=yolo_half,
            conf=.09 if shuttle_tracker is not None else .25,
        )

        # Post-process each frame sequentially: static-cluster state and
        # prev_shuttle_pos are stateful across frames, so order matters.
        for batch_idx, det_result in enumerate(detection_results_batch):
            raw_shuttles = []
            frame_pts = batch_pts[batch_idx]
            frame_count += 1
            processed_count += 1

            badminton_detections = {
                "frame": frame_count,
                "players": [],
                "shuttlecocks": [],
                "rackets": [],
                "other": [],
            }

            if det_result.boxes is not None and len(det_result.boxes) > 0:
                boxes = det_result.boxes
                # Pull all box tensors to CPU once per frame instead of per-box
                # (avoids N small device→host copies).
                cls_arr = boxes.cls.cpu().numpy()
                conf_arr = boxes.conf.cpu().numpy()
                xyxy_arr = boxes.xyxy.cpu().numpy()
                for i in range(len(boxes)):
                    cls_id = int(cls_arr[i])
                    conf = float(conf_arr[i])
                    xyxy = xyxy_arr[i]
                    x_center = (xyxy[0] + xyxy[2]) / 2
                    y_center = (xyxy[1] + xyxy[3]) / 2
                    box_width = xyxy[2] - xyxy[0]
                    box_height = xyxy[3] - xyxy[1]
                    class_name = detection_model.names.get(cls_id, f"class_{cls_id}")
                    det_entry = {
                        "class": class_name,
                        "confidence": conf,
                        "x": float(x_center),
                        "y": float(y_center),
                        "width": float(box_width),
                        "height": float(box_height),
                        "class_id": cls_id,
                        "detection_id": None,
                    }
                    class_lower = class_name.lower()
                    if class_lower in ["shuttle", "shuttlecock", "birdie", "ball"] or \
                       any(s in class_lower for s in ["shuttle", "birdie", "ball"]):
                        raw_shuttles.append(det_entry)
                        if conf >= .25:
                            badminton_detections["shuttlecocks"].append(det_entry)
                    elif conf >= .25 and ("racket" in class_lower or "racquet" in class_lower):
                        badminton_detections["rackets"].append(det_entry)

            if shuttle_tracker is not None:
                shuttle_tracker.observe(
                    frame_count-1, source_pts[batch_idx], batch_frames[batch_idx], raw_shuttles,
                )

            # Pick best shuttle position: TrackNet preferred, YOLO fallback.
            shuttle_position: Optional[Dict[str, Any]] = None

            if tracknet_available and frame_count in tracknet_positions:
                tn_pos = tracknet_positions[frame_count]
                if tn_pos.get("visible"):
                    tx, ty = tn_pos["x"], tn_pos["y"]
                    if not _shuttle_in_court(tx, ty):
                        pass
                    else:
                        is_static = False
                        for cluster in shuttle_static_clusters:
                            if math.sqrt((tx - cluster["x"]) ** 2 + (ty - cluster["y"]) ** 2) < SHUTTLE_STATIC_DIST:
                                cluster["count"] += 1
                                cluster["x"] = (cluster["x"] * (cluster["count"] - 1) + tx) / cluster["count"]
                                cluster["y"] = (cluster["y"] * (cluster["count"] - 1) + ty) / cluster["count"]
                                is_static = True
                                break
                        if is_static:
                            pass
                        elif prev_shuttle_pos is not None:
                            movement = math.sqrt((tx - prev_shuttle_pos["x"]) ** 2 + (ty - prev_shuttle_pos["y"]) ** 2)
                            if movement < SHUTTLE_MIN_MOVE:
                                shuttle_static_clusters.append({"x": tx, "y": ty, "count": 1})
                            else:
                                shuttle_position = {"x": tx, "y": ty, "source": tn_pos.get("source", "tracknet")}
                        else:
                            shuttle_position = {"x": tx, "y": ty, "source": tn_pos.get("source", "tracknet")}

            if shuttle_position is None and badminton_detections["shuttlecocks"]:
                candidates = sorted(
                    badminton_detections["shuttlecocks"],
                    key=lambda s: s["confidence"],
                    reverse=True,
                )
                for candidate in candidates:
                    cx, cy = candidate["x"], candidate["y"]
                    if not _shuttle_in_court(cx, cy):
                        continue
                    is_static = False
                    for cluster in shuttle_static_clusters:
                        if math.sqrt((cx - cluster["x"]) ** 2 + (cy - cluster["y"]) ** 2) < SHUTTLE_STATIC_DIST:
                            cluster["count"] += 1
                            is_static = True
                            break
                    if is_static:
                        continue
                    if prev_shuttle_pos is not None:
                        movement = math.sqrt((cx - prev_shuttle_pos["x"]) ** 2 + (cy - prev_shuttle_pos["y"]) ** 2)
                        if movement < SHUTTLE_MIN_MOVE:
                            shuttle_static_clusters.append({"x": cx, "y": cy, "count": 1})
                            continue
                    shuttle_position = {"x": cx, "y": cy, "source": "yolo"}
                    break

            if shuttle_position is not None:
                prev_shuttle_pos = shuttle_position

            # Prune static clusters down to confirmed ones.
            shuttle_static_clusters = [
                c for c in shuttle_static_clusters if c["count"] >= SHUTTLE_STATIC_COUNT
            ]

            # Filter raw shuttlecock detections so the slim frame echoes only valid hits.
            if badminton_detections["shuttlecocks"]:
                filtered = []
                for det in badminton_detections["shuttlecocks"]:
                    dx, dy = det["x"], det["y"]
                    if not _shuttle_in_court(dx, dy):
                        continue
                    is_known_static = False
                    for cluster in shuttle_static_clusters:
                        if math.sqrt((dx - cluster["x"]) ** 2 + (dy - cluster["y"]) ** 2) < SHUTTLE_STATIC_DIST:
                            is_known_static = True
                            break
                    if is_known_static:
                        continue
                    filtered.append(det)
                badminton_detections["shuttlecocks"] = filtered

            skeleton_frames.append({
                "frame": frame_count,
                "timestamp": frame_pts,
                "badminton_detections": badminton_detections,
                "shuttle_position": shuttle_position,
            })

            now = time.time()
            if now - last_progress >= 2.0:
                progress = (frame_count / total_frames) * 100 if total_frames else 0
                await send_status_update("processing_phase1", progress, frame_count, total_frames)
                elapsed = now - phase_start
                fps_actual = processed_count / elapsed if elapsed > 0 else 0
                print(f"[MODAL] [phase1] Frame {frame_count}/{total_frames} "
                      f"({progress:.1f}%) | {fps_actual:.1f} fps")
                last_progress = now

    cap.release()
    return skeleton_frames


def _build_shuttle_positions_dict(
    tracknet_positions: Dict[int, Dict[str, Any]],
    tracknet_available: bool,
    skeleton_frames: List[Dict[str, Any]],
    fps: float,
    width: int,
    height: int,
    court_polygon=None,
) -> Dict[int, Dict[str, Any]]:
    """
    Build the {frame_num: {x, y, visible}} shuttle-positions dict consumed by
    the gradient-based rally detector. Applies court ROI + static-position
    filtering identical to the legacy worker so false positives (e.g., a white
    object on the ground) don't corrupt rally segmentation.

    Falls back to skeleton_frames' `shuttle_position` field if TrackNet was
    unavailable.
    """
    import cv2
    import numpy as np

    rally_shuttle_positions: Dict[int, Dict[str, Any]] = {}

    if tracknet_available and tracknet_positions:
        _rally_static_clusters: List[Dict[str, Any]] = []
        _rally_prev_pos: Optional[Dict[str, float]] = None
        _fps_scale = 30.0 / fps if fps > 0 else 1.0
        _RALLY_STATIC_DIST = max(4, int(0.013 * max(width, height) * _fps_scale))
        _RALLY_MIN_MOVE = max(2, int(0.007 * max(width, height) * _fps_scale))
        _RALLY_STATIC_COUNT = 3

        _rally_court_polygon = None
        if court_polygon is not None:
            _rc = court_polygon.astype(np.float32).mean(axis=0)
            _rally_court_polygon = (_rc + (court_polygon.astype(np.float32) - _rc) * 1.15).astype(np.int32)

        for fn in sorted(tracknet_positions.keys()):
            pos = tracknet_positions[fn]
            if not pos.get("visible"):
                rally_shuttle_positions[fn] = {"x": 0, "y": 0, "visible": False}
                continue

            px, py = pos["x"], pos["y"]

            if _rally_court_polygon is not None:
                if cv2.pointPolygonTest(_rally_court_polygon, (float(px), float(py)), measureDist=False) < 0:
                    rally_shuttle_positions[fn] = {"x": 0, "y": 0, "visible": False}
                    continue

            is_static = False
            for cl in _rally_static_clusters:
                if math.sqrt((px - cl["x"]) ** 2 + (py - cl["y"]) ** 2) < _RALLY_STATIC_DIST:
                    cl["count"] += 1
                    cl["x"] = (cl["x"] * (cl["count"] - 1) + px) / cl["count"]
                    cl["y"] = (cl["y"] * (cl["count"] - 1) + py) / cl["count"]
                    is_static = True
                    break

            if is_static:
                rally_shuttle_positions[fn] = {"x": 0, "y": 0, "visible": False}
                continue

            if _rally_prev_pos is not None:
                movement = math.sqrt((px - _rally_prev_pos["x"]) ** 2 + (py - _rally_prev_pos["y"]) ** 2)
                if movement < _RALLY_MIN_MOVE:
                    found = False
                    for cl in _rally_static_clusters:
                        if math.sqrt((px - cl["x"]) ** 2 + (py - cl["y"]) ** 2) < _RALLY_STATIC_DIST * 2:
                            cl["count"] += 1
                            found = True
                            break
                    if not found:
                        _rally_static_clusters.append({"x": px, "y": py, "count": 1})
                    rally_shuttle_positions[fn] = {"x": 0, "y": 0, "visible": False}
                    continue

            _rally_static_clusters = [c for c in _rally_static_clusters if c["count"] >= _RALLY_STATIC_COUNT]

            rally_shuttle_positions[fn] = {"x": px, "y": py, "visible": True}
            _rally_prev_pos = {"x": px, "y": py}
    else:
        for sf in skeleton_frames:
            fn = sf["frame"]
            sp = sf.get("shuttle_position")
            if sp and sp.get("x") is not None:
                rally_shuttle_positions[fn] = {"x": sp["x"], "y": sp["y"], "visible": True}
            else:
                rally_shuttle_positions[fn] = {"x": 0, "y": 0, "visible": False}

    return rally_shuttle_positions


def _compute_court_polygon(
    manual_court_keypoints: Optional[Dict],
):
    """Build the 4-corner court polygon from manual keypoints (with a 2% margin).

    Returns the numpy polygon (int32, shape (4, 2)) or None if keypoints are
    missing/incomplete. Shared by the detection-only loop and the rally
    position builder for consistent ROI filtering.
    """
    import numpy as np

    if not manual_court_keypoints:
        return None
    try:
        corners = []
        for key in ["top_left", "top_right", "bottom_right", "bottom_left"]:
            if key in manual_court_keypoints and manual_court_keypoints[key]:
                pt = manual_court_keypoints[key]
                corners.append([float(pt[0]), float(pt[1])])
        if len(corners) != 4:
            return None
        corners_np = np.array(corners, dtype=np.float32)
        center = corners_np.mean(axis=0)
        expanded = center + (corners_np - center) * 1.02
        return expanded.astype(np.int32)
    except Exception:
        return None


def _to_marking_frame(frame_to_marking, points):
    """Map (N, 2) frame pixels into marking-frame pixels.

    `frame_to_marking` is the inverse of the camera's M for this frame (M
    maps the marking frame's pixels to this frame's; badminton-rally-mobile
    docs/plans/2026-09-27-camera-motion-design.md section 3). Float64
    throughout, so an identity M returns every coordinate bit for bit.
    """
    import numpy as np

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homogeneous = np.hstack([pts, np.ones((pts.shape[0], 1))]) @ frame_to_marking.T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def stabilised_skeleton(skeleton: Dict, frame_to_marking) -> Dict:
    """The shadow of one detected skeleton, in the marking frame's pixels.

    "Stabilise early, emit late" (the camera-motion design doc, section 6):
    everything Phase 2 decides (the court area filter, the sitting filter,
    cumulative movement, candidate ranking, the identity tracker, speed) runs
    on shadows, against the court geometry exactly as it was marked, so every
    pixel threshold and the identity tracker's own net-line calibration mean
    what they meant on a still camera. What is emitted is `shadow["_orig"]`,
    the skeleton as detected, in the frame's own pixels: the phone maps
    those itself, through the camera written into the pose file.

    A shallow copy with `center`, `bbox`, `kpts` and `area` replaced; the
    confidences and track id are shared. `kpts` is always a new array when
    the camera is known, so matching a shadow back by `is` never finds
    another skeleton's keypoints. A keypoint at the (0, 0) "not detected"
    sentinel stays there rather than being mapped to a plausible-looking
    point. `frame_to_marking` None means no camera is known here (before
    the marking frame, or no tracker): the shadow carries the original
    values unchanged, which is today's behaviour.
    """
    import numpy as np

    shadow = dict(skeleton)
    shadow["_orig"] = skeleton
    if frame_to_marking is None:
        return shadow

    cx, cy = skeleton["center"]
    mapped_center = _to_marking_frame(frame_to_marking, [(cx, cy)])[0]
    shadow["center"] = (float(mapped_center[0]), float(mapped_center[1]))

    kpts = np.asarray(skeleton["kpts"])
    mapped_kpts = kpts.copy()
    present = (kpts[:, 0] > 0) & (kpts[:, 1] > 0)
    if present.any():
        mapped_kpts[present, :2] = _to_marking_frame(frame_to_marking, kpts[present, :2])
    shadow["kpts"] = mapped_kpts

    bbox = skeleton.get("bbox")
    if bbox is not None:
        corners = _to_marking_frame(frame_to_marking, [
            (bbox["x1"], bbox["y1"]), (bbox["x2"], bbox["y1"]),
            (bbox["x2"], bbox["y2"]), (bbox["x1"], bbox["y2"]),
        ])
        x1, y1 = corners.min(axis=0)
        x2, y2 = corners.max(axis=0)
        shadow["bbox"] = {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)}
        shadow["area"] = float((x2 - x1) * (y2 - y1))
    return shadow


def distinct_people(kpts_data, boxes) -> List[int]:
    """Indices of the tracked results that are distinct people.

    In track mode ultralytics can report one detection twice: two track ids
    carry bit-identical keypoints, and one of the two boxes is a stale track's
    box somewhere else in the frame (IMG_5892 frame 1730: the near player's
    keypoints under her own box and again under a box by the left-hand
    stands, the second track having "moved" 200,000 px in 58 s). The copy
    counts as a second candidate, and after the movement warm-up the two
    copies of one player can outrank the real player on the other side and
    push her out of the top two.

    Only exact keypoint equality groups results, so two real people are
    never merged. Within a group the copy kept is the one whose box agrees
    best with its keypoints (intersection over union with the keypoints'
    own bounds), ties and a missing box going to the first: the copies
    differ only in their box, the box feeds the court test, the area
    ranking and the emitted player box, and nothing orders the real one
    first. In every double report inspected on the corpus (IMG_5892,
    2eabfc01) the real one came first, so this and "keep the first" chose
    alike there.

    Not gated on the camera: the double report is ultralytics', whatever
    the camera did.
    """
    import numpy as np

    groups: Dict[bytes, List[int]] = {}
    for index in range(len(kpts_data)):
        key = np.ascontiguousarray(kpts_data[index], dtype=np.float32).tobytes()
        groups.setdefault(key, []).append(index)

    kept: List[int] = []
    for members in groups.values():
        if len(members) == 1 or boxes is None:
            kept.append(members[0])
            continue
        extent = skeleton_bbox_from_keypoints(kpts_data[members[0]])

        def agreement(index: int) -> float:
            if extent is None or index >= len(boxes):
                return 0.0
            box = boxes[index]
            return calculate_iou(
                {"x1": float(box[0]), "y1": float(box[1]), "x2": float(box[2]), "y2": float(box[3])},
                extent,
            )

        kept.append(max(members, key=lambda index: (agreement(index), -index)))
    return sorted(kept)


def is_sitting_pose(kpts, bbox, conf=None, min_conf=0.2) -> bool:
    """Whether a skeleton reads as seated or crouched: most often a line judge.

    Lifted unchanged from Phase 2's per-frame loop so it can be tested on its
    own (scripts/verify_phase2_filters.py). Two kinds of evidence: a box less
    than 1.2 times as tall as it is wide, or hips close to the knees or ankles
    in the vertical. The shadows the loop passes carry (x, y) keypoints only,
    so `conf` and `min_conf` never apply there; a keypoint at the (0, 0)
    "not detected" sentinel is skipped.
    """
    if bbox is None:
        return False

    bbox_height = bbox["y2"] - bbox["y1"]
    bbox_width = bbox["x2"] - bbox["x1"]
    if bbox_width > 0:
        aspect_ratio = bbox_height / bbox_width
        if aspect_ratio < 1.2:
            return True

    if len(kpts) >= 15:
        def _valid(idx):
            if idx >= len(kpts):
                return None
            pt = kpts[idx]
            if pt[0] <= 0:
                return None
            if len(pt) > 2 and pt[2] <= min_conf:
                return None
            return pt

        left_hip = _valid(11)
        right_hip = _valid(12)
        left_knee = _valid(13)
        right_knee = _valid(14)
        left_ankle = _valid(15)
        right_ankle = _valid(16)

        if left_hip is not None and left_knee is not None:
            hip_knee_diff = left_knee[1] - left_hip[1]
            if hip_knee_diff < bbox_height * 0.15:
                return True

        if right_hip is not None and right_knee is not None:
            hip_knee_diff = right_knee[1] - right_hip[1]
            if hip_knee_diff < bbox_height * 0.15:
                return True

        if left_hip is not None and left_ankle is not None:
            hip_ankle_diff = left_ankle[1] - left_hip[1]
            if hip_ankle_diff < bbox_height * 0.3:
                return True

        if right_hip is not None and right_ankle is not None:
            hip_ankle_diff = right_ankle[1] - right_hip[1]
            if hip_ankle_diff < bbox_height * 0.3:
                return True

    return False


def merge_zoom_picks(kpts_xy, kpts_conf, boxes, track_ids, picks):
    """The full-frame pass's people, de-duplicated, with the zoom pass's picks merged in.

    Order matters. `distinct_people` finds ultralytics' double reports by
    their bit-identical keypoints; a zoom pick merged first replaces the
    keypoints of one copy (player_zoom.merge), the two stop matching, and the
    stale copy survives as a second candidate with a box elsewhere and a
    cumulative movement in the thousands of pixels. On aSASa that stale copy
    of the near player outranked the far player in the top-two movement cut
    for most of a rally (2026-09-29, a trigger-120 run). So the copies go
    first, and the picks are merged into what is left.
    """
    import numpy as np
    from player_zoom import merge

    if kpts_xy is not None and len(kpts_xy):
        n = len(kpts_xy)
        box_rows = boxes if boxes is not None and len(boxes) == n else None
        keep = distinct_people(kpts_xy, box_rows)
        kpts_xy = np.asarray(kpts_xy)[keep]
        kpts_conf = None if kpts_conf is None else np.asarray(kpts_conf)[keep]
        boxes = None if box_rows is None else np.asarray(box_rows)[keep]
        if track_ids is not None:
            track_ids = [track_ids[i] if i < len(track_ids) else -1 for i in keep]
    return merge(kpts_xy, kpts_conf, boxes, track_ids, picks)


# The phone's ground-point confidence (NearPlayer.kt, MIN_KEYPOINT_CONFIDENCE):
# both ankles at least this sure, or there is no ground point.
GROUND_ANKLE_MIN_CONFIDENCE = 0.5


def court_area_admits(skeleton: Dict, court_polygon, camera_following: bool) -> bool:
    """Whether Phase 2's court area filter keeps this skeleton.

    Kept when EITHER the box bottom below the centre (the test this filter
    always made) OR, while the camera is being followed, the ankle midpoint
    lies inside `court_polygon`, both in the same pixel space (a shadow's:
    the marking frame's). The box bottom sits below the ankles, often by far
    more than the polygon's 2% margin: a player at the near baseline can
    have her ankles inside and her box bottom 0.25 to 1.3 m further back in
    court terms, so the box bottom alone dropped her before the pose file
    was ever written (IMG_5892, 2026-09-27). The phone's own on-court gate
    stands on the ankles (NearPlayer.kt `groundPoint`), so this lets through
    whoever the phone would judge, and it only ever adds: everyone the box
    bottom admits is still admitted.

    The ankle point counts only when both ankles are at least
    GROUND_ANKLE_MIN_CONFIDENCE sure, the phone's rule, so a guessed ankle
    cannot pull a spectator onto the court, and only when
    `camera_following` (the tracker accepted its most recent sample,
    `CameraMotionTracker.following`). On a broadcast's close-ups and
    replays the tracker has lost the camera and the marked court is not in
    view; the polygon then lies over whatever that shot shows, and ankles
    admitted a seated official and a photographer (743d7fb1 frames 1988 to
    2016 and 5230) where the box bottom admitted neither. With no camera
    tracker at all the ankle clause is off, which is the filter as it was.
    """
    import cv2

    bbox = skeleton.get("bbox")
    feet_y = bbox["y2"] if bbox else skeleton["center"][1]
    box_point = (float(skeleton["center"][0]), float(feet_y))
    if cv2.pointPolygonTest(court_polygon, box_point, measureDist=False) >= 0:
        return True
    if not camera_following:
        return False

    kpts = skeleton.get("kpts")
    conf = skeleton.get("conf")
    if kpts is None or conf is None or len(kpts) <= 16 or len(conf) <= 16:
        return False
    if conf[15] < GROUND_ANKLE_MIN_CONFIDENCE or conf[16] < GROUND_ANKLE_MIN_CONFIDENCE:
        return False
    ankle_point = (
        (float(kpts[15][0]) + float(kpts[16][0])) / 2.0,
        (float(kpts[15][1]) + float(kpts[16][1])) / 2.0,
    )
    return cv2.pointPolygonTest(court_polygon, ankle_point, measureDist=False) >= 0


# =============================================================================
# PHASE 2 HELPERS — STUBS FOR TASK 5
# =============================================================================
# The legacy full YOLO loop (pose + detection + BoT-SORT tracking + skeleton
# accumulation + identity tracking) and the analytics computation (player
# summaries, court detection, zone analytics, speed/distance metrics) live
# below as named module-level helpers. Task 5 (`_process_analytics_worker`)
# will call these. They are NOT invoked by Phase 1.
#
# Implementation note: the pre-refactor bodies were inline inside
# `_process_video_worker` at the SHA before this commit. Task 5 will lift
# them into these stubs verbatim — the signatures below are the stable
# contract Task 5 depends on, so Phase 2 can be added without further
# refactoring of the Phase 1 worker.
# =============================================================================


async def _run_full_yolo_loop(
    video_path: "Path",
    total_frames: int,
    fps: float,
    width: int,
    height: int,
    video_id: str,
    manual_court_keypoints: Optional[Dict],
    tracknet_positions: Dict[int, Dict[str, Any]],
    tracknet_available: bool,
    send_log,
    send_status_update,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Phase 2: full per-frame YOLO loop — pose + detection + BoT-SORT tracking +
    skeleton accumulation + PlayerIdentityTracker.

    Returns `(skeleton_frames, tracking_state)` where `tracking_state` carries
    aggregated per-player state needed by `_compute_analytics` (positions,
    distances, speeds, identity-tracker stats, plus the in-memory
    `tracker_metrics` accumulator), and `camera_motion`: where the camera
    was over the pass (a `CameraMotion`), or None when it was not followed.

    The camera (badminton-rally-mobile
    docs/plans/2026-09-27-camera-motion-design.md sections 3 and 6): the
    phone that filmed may pan and tilt, while the marks come from one still.
    A `CameraMotionTracker` is fed the sampled frames as they are processed,
    and each frame uses the latest accepted camera (causal: a later sample
    may sit in a batch not read yet). Detected skeletons are mapped by that
    camera's inverse into the marking frame's pixels as shadows
    (`stabilised_skeleton`), every decision below runs on the shadows
    against the geometry as marked, and what is emitted (skeleton_frames,
    results.json, the pose file) is the skeletons as detected, in frame
    pixels. The Phase 2 shuttle court area maps each candidate point the
    same way.

    Body lifted from the pre-refactor `_process_video_worker` (commit 9a46170)
    — the per-frame YOLO loop + identity tracking. The TrackNet pass itself
    runs upstream in the worker; this helper accepts the already-computed
    `tracknet_positions` for shuttle-priority selection.
    """
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO

    # Phase-2 inference batch size. yolo26m-pose at imgsz=960 is much heavier
    # than the Phase-1 nano detection model, so 8 frames/batch keeps GPU
    # memory comfortable on A10G (24 GB) while still recovering most of the
    # kernel-launch savings vs. per-frame inference. Bumping further only
    # helps on a larger GPU.
    POSE_BATCH_SIZE = 8
    yolo_half = torch.cuda.is_available()

    # Load YOLO26 pose model (latest version)
    await send_log("Loading YOLO26m pose model (medium)...", "info", "model")
    pose_model = YOLO("yolo26m-pose.pt")

    # Load badminton detection model (for shuttlecock, racket detection)
    await send_log("Loading badminton detection model...", "info", "model")
    badminton_model_path = f"{MODELS_PATH}/badminton/best.pt"
    if os.path.exists(badminton_model_path):
        detection_model = YOLO(badminton_model_path)
        await send_log("Custom badminton model loaded", "success", "model")
    else:
        detection_model = YOLO("yolo11n.pt")
        await send_log("Using COCO model (custom model not found)", "info", "model")

    # =========================================================
    # TRACKER SETUP — BoT-SORT (Ultralytics built-in)
    # =========================================================
    effective_fps = float(fps) if fps and fps > 0 else 30.0
    lost_buffer_frames = max(int(round(3.0 * effective_fps)), 30)

    tracker_config_path = Path(f"/cache/{video_id}_botsort.yaml")
    tracker_config_path.parent.mkdir(parents=True, exist_ok=True)
    tracker_config_content = f"""# BoT-SORT tracker config optimized for badminton (2 players)
tracker_type: botsort
track_high_thresh: 0.3
track_low_thresh: 0.1
new_track_thresh: 0.4
track_buffer: {lost_buffer_frames}
match_thresh: 0.9
fuse_score: True
# GMC (Global Motion Compensation) for camera movement
gmc_method: sparseOptFlow
# Proximity and appearance thresholds
proximity_thresh: 0.5
appearance_thresh: 0.25
with_reid: False
"""
    tracker_config_path.write_text(tracker_config_content)
    await send_log(
        f"BoT-SORT config written (track_buffer={lost_buffer_frames}f / 3.0s, track_high=0.3)",
        "info", "model"
    )

    # Tracking diagnostics accumulator
    tracker_metrics = TrackerMetricsAccumulator(
        video_id=video_id,
        tracker_type="botsort",
        fps=fps,
        width=width,
        height=height,
        total_frames=total_frames,
    )
    await send_log(
        f"Tracker metrics accumulator armed (writing to /cache/tracker_metrics/{video_id}_botsort_*)",
        "info", "model"
    )

    # Warmup both models at the actual batch size + precision so the first
    # real batch doesn't pay the cudnn autotune cost. Pose uses imgsz=960
    # in the real track call; match that here.
    dummy_batch = [np.zeros((640, 640, 3), dtype=np.uint8) for _ in range(POSE_BATCH_SIZE)]
    _ = pose_model(dummy_batch, verbose=False, half=yolo_half, imgsz=960)
    _ = detection_model(dummy_batch, verbose=False, half=yolo_half)
    await send_log(
        f"Models ready (GPU accelerated, {'fp16' if yolo_half else 'fp32'}, "
        f"batch={POSE_BATCH_SIZE})",
        "success", "model",
    )

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise Exception("Failed to open video file")

    sample_rate = 1  # Process every frame for full accuracy

    await send_log("Starting frame-by-frame analysis...", "info", "processing")

    # Extract net-line endpoints from manual keypoints
    tracker_net_left: Optional[Tuple[float, float]] = None
    tracker_net_right: Optional[Tuple[float, float]] = None
    if manual_court_keypoints:
        nl = manual_court_keypoints.get("net_left")
        nr = manual_court_keypoints.get("net_right")
        if (
            isinstance(nl, (list, tuple)) and len(nl) >= 2 and
            isinstance(nr, (list, tuple)) and len(nr) >= 2
        ):
            cand_l: Optional[Tuple[float, float]] = None
            cand_r: Optional[Tuple[float, float]] = None
            try:
                cand_l = (float(nl[0]), float(nl[1]))
                cand_r = (float(nr[0]), float(nr[1]))
            except (TypeError, ValueError):
                cand_l = cand_r = None

            if valid_net_line(cand_l, cand_r, float(width), float(height)):
                tracker_net_left = cand_l
                tracker_net_right = cand_r
            else:
                # Never accept a degenerate net line — see valid_net_line().
                # The midline fallback is far from perfect on a tilted camera,
                # but it is honest and it is logged; a zero-length net line
                # would classify every position as "bottom" in silence.
                await send_log(
                    f"Net keypoints present but unusable ({cand_l} -> {cand_r}); "
                    "falling back to the video midline for court sides. "
                    "Re-run court setup to restore net-accurate player identity.",
                    "warning", "court",
                )

    # Initialize robust player identity tracker
    identity_tracker = PlayerIdentityTracker(
        video_height=float(height),
        fps=fps,
        video_width=float(width),
        net_left=tracker_net_left,
        net_right=tracker_net_right,
    )
    net_src = "manual net keypoints" if tracker_net_left is not None else "video-midline fallback"
    await send_log(
        f"Player identity tracker initialized ({net_src}; calibration phase: first 15 frames)",
        "info", "processing",
    )

    # The zoom pass (player_zoom.py; badminton-rally-mobile
    # docs/plans/2026-09-29-two-player-tracking-design.md section 4.1): a
    # player too small for the 960 px pass is followed with a window around
    # them, and a lost one is searched for in their half of the court. None
    # without marks, which leaves this loop exactly as it was.
    from player_zoom import CourtFrame, Detection as ZoomDetection, PlayerZoom, ZoomSwitch, zoom_enabled_from_env

    # SHUTTL_ZOOM_PASS=0 turns the pass off without a code change; an error
    # inside it turns it off for the rest of the run (ZoomSwitch), never the run.
    zoom_switch = ZoomSwitch(zoom_enabled_from_env(os.environ))
    _zoom_court = CourtFrame.from_marks(manual_court_keypoints) if zoom_switch.on else None
    player_zoom = PlayerZoom(_zoom_court, int(width), int(height), float(effective_fps)) if _zoom_court else None
    zoom_stats = {"follow_calls": 0, "follow_picks": 0, "search_calls": 0, "search_picks": 0}
    zoom_failure_logged = False
    if not zoom_switch.on:
        await send_log("Zoom pass off (SHUTTL_ZOOM_PASS)", "info", "processing")
    elif manual_court_keypoints and player_zoom is None:
        await send_log("Zoom pass off: the marks give no usable court or net line", "warning", "processing")
    # The zoom pass's own instance of the same weights, loaded only when the
    # pass will run: predict() on it never touches the BoT-SORT state
    # pose_model.track(persist=True) keeps.
    zoom_model = YOLO(POSE_MODEL_NAME) if player_zoom is not None else None

    def _zoom_detections(result, dx: int, dy: int):
        """One zoom result's people, in frame pixels."""
        if result.keypoints is None or result.keypoints.xy is None or result.boxes is None or len(result.boxes) == 0:
            return []
        xy = result.keypoints.xy.cpu().numpy()
        kc = (result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None
              else np.full(xy.shape[:2], 0.5))
        bx = result.boxes.xyxy.cpu().numpy()
        people = []
        for n in range(len(bx)):
            k = xy[n].astype(np.float64).copy()
            k[:, 0] += dx
            k[:, 1] += dy
            b = bx[n]
            people.append(ZoomDetection(
                box=(float(b[0]) + dx, float(b[1]) + dy, float(b[2]) + dx, float(b[3]) + dy),
                kpts=k, conf=kc[n].astype(np.float64),
            ))
        return people

    def _zoom_pass(frame, frame_to_marking, camera_now, marks_describe_frame):
        """This frame's zoom picks, each with the track id it is appended under."""
        requests = player_zoom.plan(identity_tracker.court_sides, camera_now, marks_describe_frame)
        follows = [q for q in requests if q.kind == "follow"]
        # Follow windows share one call; each search runs at its own size.
        batches = ([follows] if follows else []) + [[q] for q in requests if q.kind == "search"]
        picks = []
        for batch in batches:
            crops = [frame[q.rect.y0:q.rect.y1, q.rect.x0:q.rect.x1] for q in batch]
            results = zoom_model.predict(crops, conf=0.15, iou=0.5, imgsz=batch[0].imgsz,
                                         half=yolo_half, verbose=False)
            for q, r in zip(batch, results):
                zoom_stats[f"{q.kind}_calls"] += 1
                found = player_zoom.pick(q, _zoom_detections(r, q.rect.x0, q.rect.y0), frame_to_marking)
                if found is not None:
                    zoom_stats[f"{q.kind}_picks"] += 1
                    picks.append((found, player_zoom.track_id(q.pid)))
        return picks

    # Write skeleton frames incrementally to a temp file
    skeleton_frames_path = Path(f"/cache/{video_id}_skeleton.jsonl")
    skeleton_frames_file = open(skeleton_frames_path, "w")
    skeleton_frame_count = 0

    player_tracks: Dict[int, Dict] = {}
    player_positions: Dict[int, list] = {0: [], 1: []}
    player_distances: Dict[int, float] = {0: 0.0, 1: 0.0}
    player_speeds: Dict[int, list] = {0: [], 1: []}
    player_speed_windows: Dict[int, list] = {0: [], 1: []}
    # This loop divides by fps (per-frame dt for speed), so never trust a
    # caller-supplied rate. Both callers normalize already; this is the
    # boundary guard so the helper is safe on its own terms.
    fps, _fps_substituted = normalize_fps(fps)
    if _fps_substituted:
        print(f"[MODAL] [phase2] Invalid fps passed to the YOLO loop; using {fps:.0f}")

    # Speed/distance filter thresholds — imported so this loop and
    # `recalculate_speeds` (speed_calc.calculate_speeds_from_skeleton) apply
    # identical filtering. They used to differ, so results.json disagreed with
    # what the browser displayed. speed_calc.py is mounted at /root in the image.
    sys.path.insert(0, "/root")
    from speed_calc import (
        MAX_REALISTIC_SPEED_MPS,
        SPEED_MEDIAN_WINDOW as SPEED_WINDOW_SIZE,
        max_frame_jump_pixels,
        median_speed_rejects,
    )

    # The camera tracker, mounted at /root like speed_calc. Imported here, not
    # at module level, so run_phase2_locally.py can observe the instance the
    # loop builds. It is built from the first decoded frame's own shape (not
    # the probed width and height, which a container can misreport), and only
    # when there are marks to follow the camera from (design doc section 4.2).
    from camera_motion import CameraMotionTracker, marking_time_from

    camera_tracker = None
    camera_tracking = bool(manual_court_keypoints)
    # Whether a camera tracker was armed at all. `camera_tracking` itself flips
    # off when the tracker fails, and a frame after that failure is exactly one
    # the marks may no longer describe: the zoom's Find search needs this one.
    camera_armed = camera_tracking
    camera_stopped_at: Optional[int] = None
    marking_time_s = marking_time_from(manual_court_keypoints)
    if camera_tracking:
        await send_log(
            f"Camera tracking armed (marking frame at {marking_time_s:.2f}s)",
            "info", "court",
        )

    # Hoisted out of the per-frame path — depends only on video geometry.
    MAX_PX_PER_FRAME = max_frame_jump_pixels(float(width), float(height), fps)
    frame_count = 0
    processed_count = 0

    track_positions: Dict[int, Dict] = {}
    track_cumulative_movement: Dict[int, float] = {}
    MIN_CUMULATIVE_MOVEMENT = 100

    court_polygon = None
    court_roi_active = False
    manual_court_corners = []

    if manual_court_keypoints:
        try:
            corners = []
            for key in ["top_left", "top_right", "bottom_right", "bottom_left"]:
                if key in manual_court_keypoints and manual_court_keypoints[key]:
                    pt = manual_court_keypoints[key]
                    corners.append([float(pt[0]), float(pt[1])])

            if len(corners) == 4:
                manual_court_corners = corners
                corners_np = np.array(corners, dtype=np.float32)
                center = corners_np.mean(axis=0)
                MARGIN_FACTOR = 1.02
                expanded = center + (corners_np - center) * MARGIN_FACTOR
                court_polygon = expanded.astype(np.int32)
                court_roi_active = True
                await send_log("Court ROI filter active (4-corner polygon + 2% margin)", "success", "court")
                print(f"[MODAL] Court ROI polygon: {court_polygon.tolist()}")
            else:
                await send_log(f"Manual keypoints incomplete ({len(corners)}/4 corners), using position filter", "warning", "court")
        except Exception as e:
            await send_log(f"Failed to initialize court ROI: {e}", "warning", "court")
            print(f"[MODAL] Court ROI init error: {e}")
    MOVEMENT_WARMUP_FRAMES = 45

    homography_matrix = None
    if manual_court_corners and len(manual_court_corners) >= 4:
        homography_matrix = compute_homography_matrix(manual_court_corners[:4])

    shuttle_static_clusters = []
    _shuttle_fps_scale = 30.0 / fps if fps > 0 else 1.0
    SHUTTLE_STATIC_DIST_THRESHOLD = max(4, int(0.013 * max(width, height) * _shuttle_fps_scale))
    SHUTTLE_STATIC_COUNT_THRESHOLD = 3
    prev_shuttle_pos = None
    SHUTTLE_MIN_MOVEMENT = max(2, int(0.007 * max(width, height) * _shuttle_fps_scale))

    # Court ROI for shuttle filtering
    shuttle_court_polygon = None
    if court_polygon is not None:
        court_center = court_polygon.astype(np.float32).mean(axis=0)
        expanded = court_polygon.astype(np.float32).copy()
        for i in range(len(expanded)):
            expanded[i][0] = court_center[0] + (expanded[i][0] - court_center[0]) * 1.40
            if expanded[i][1] < court_center[1]:
                expanded[i][1] = 0
            else:
                expanded[i][1] = court_center[1] + (expanded[i][1] - court_center[1]) * 1.40
        shuttle_court_polygon = expanded.astype(np.int32)
        await send_log("Shuttle court ROI filter active (40% horizontal, full vertical upward)", "success", "court")

    def _shuttle_in_court(sx, sy, frame_to_marking):
        # The polygon is in the marking frame's pixels, so the candidate is
        # taken there too, by this frame's inverse camera (None: the camera
        # is not known here and the point is used as detected).
        if shuttle_court_polygon is None:
            return True
        if frame_to_marking is not None:
            sx, sy = _to_marking_frame(frame_to_marking, [(sx, sy)])[0]
            # The polygon says "unbounded upward" with vertices at y = 0, the
            # top of the marking frame. Under an upward tilt a real high
            # shuttle maps above that edge (negative y, up to 49 px on
            # IMG_5892), so it is held at the edge rather than rejected.
            sy = max(sy, 0.0)
        result = cv2.pointPolygonTest(shuttle_court_polygon, (float(sx), float(sy)), measureDist=False)
        return result >= 0

    def _is_static_cluster(sx, sy):
        for cluster in shuttle_static_clusters:
            if math.sqrt((sx - cluster["x"])**2 + (sy - cluster["y"])**2) < SHUTTLE_STATIC_DIST_THRESHOLD:
                cluster["count"] += 1
                cluster["x"] = (cluster["x"] * (cluster["count"] - 1) + sx) / cluster["count"]
                cluster["y"] = (cluster["y"] * (cluster["count"] - 1) + sy) / cluster["count"]
                return True
        return False

    def _add_to_static(sx, sy):
        for cluster in shuttle_static_clusters:
            if math.sqrt((sx - cluster["x"])**2 + (sy - cluster["y"])**2) < SHUTTLE_STATIC_DIST_THRESHOLD * 2:
                cluster["count"] += 1
                return
        shuttle_static_clusters.append({"x": sx, "y": sy, "count": 1})

    last_progress_update = time.time()
    phase_start = time.time()

    keypoint_names = [
        "nose", "left_eye", "right_eye", "left_ear", "right_ear",
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle"
    ]

    # Buffered batch state. We pre-fetch POSE_BATCH_SIZE frames at a time
    # and issue ONE batched pose.track() and ONE batched detection_model()
    # call per refill, then iterate through the results frame-by-frame using
    # the existing per-frame post-processing code unchanged.
    #
    # BoT-SORT state is preserved across batches because (a) persist=True
    # skips tracker re-initialization, and (b) in non-stream mode ultralytics
    # uses a single tracker instance that is updated once per result inside
    # its on_predict_postprocess_end callback, in input order. Since the
    # batch list is in temporal order, the tracker sees consecutive frames
    # exactly as it would in the single-frame path.
    _batch_frames: List[Any] = []
    _batch_pts: List[float] = []
    replay_boxes: Dict[int, List[Dict[str, Any]]] = {}
    _batch_pose_results: List[Any] = []
    _batch_det_results: List[Any] = []
    _batch_pos = 0

    while True:
        # Refill the batch from the video when the current one is exhausted.
        if _batch_pos >= len(_batch_frames):
            _new_frames: List[Any] = []
            _new_pts: List[float] = []
            for _ in range(POSE_BATCH_SIZE):
                _ret, _frame = cap.read()
                if not _ret:
                    break
                # OpenCV reports the PTS of the image it just decoded.
                _pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                _new_frames.append(_frame)
                _new_pts.append(_pts)
            if not _new_frames:
                break  # end of video

            # One GPU call for pose+tracking, one for badminton detection.
            _batch_pose_results = pose_model.track(
                _new_frames,
                persist=True,
                verbose=False,
                tracker=str(tracker_config_path),
                conf=0.15,
                iou=0.5,
                imgsz=960,
                half=yolo_half,
            )
            _batch_det_results = detection_model(
                _new_frames, verbose=False, half=yolo_half
            )
            _batch_frames = _new_frames
            _batch_pts = _new_pts
            _batch_pos = 0

        # Pull the next frame's data from the current batch. Wrapping each
        # single Results object in a length-1 list lets the rest of this
        # loop body keep using the `pose_results[0]` / `detection_results[0]`
        # access pattern from the pre-batching code unchanged.
        frame = _batch_frames[_batch_pos]
        frame_pts = _batch_pts[_batch_pos]
        pose_results = [_batch_pose_results[_batch_pos]]
        detection_results = [_batch_det_results[_batch_pos]]
        _batch_pos += 1

        frame_count += 1

        # Follow the camera. Offered here, frame by frame in decode order, so
        # the camera this frame uses was accepted at or before its own
        # timestamp whatever the batch boundaries; the timestamp is the one
        # the frame record carries, so the pose file's frames and camera
        # samples share one clock (design doc section 3). A tracker failure
        # never fails the run (section 5.5): it is logged once and no more
        # frames are offered. The frames after it keep the last accepted
        # camera, the nearest thing to where the camera still is; the pose
        # file then has no samples past the failure, and the phone treats
        # those frames as camera-lost.
        if camera_tracking:
            try:
                if camera_tracker is None:
                    camera_tracker = CameraMotionTracker(
                        marking_time_s, frame.shape[1], frame.shape[0],
                    )
                if camera_tracker.wants(frame_pts):
                    camera_tracker.offer(frame_pts, frame)
            except Exception as camera_err:
                camera_tracking = False
                camera_stopped_at = frame_count
                print(f"[MODAL] [phase2] Camera tracker failed at frame {frame_count}: {camera_err!r}")
                await send_log(
                    f"Camera tracking stopped at frame {frame_count} ({camera_err}); "
                    "later frames keep the last known camera",
                    "warning", "court",
                )
        camera_now = camera_tracker.latest() if camera_tracker is not None else None
        # Inverse of M (marking frame -> this frame): frame pixels -> marking
        # frame pixels. None while no camera is known (before the marking
        # frame, or a tracker that gave up), which leaves every shadow and
        # shuttle point exactly as detected: the fixed marks, as before. An
        # accepted M is never singular (its gate holds the 2x2 determinant to
        # 0.5..2), but a camera must not be able to fail the run.
        # Whether the tracker accepted its most recent sample, so this frame's
        # camera is a live estimate rather than the last one held through a
        # cut; court_area_admits trusts ankles only then.
        camera_following = camera_tracking and camera_tracker is not None and camera_tracker.following
        frame_to_marking = None
        if camera_now is not None:
            try:
                frame_to_marking = np.linalg.inv(camera_now)
            except np.linalg.LinAlgError:
                frame_to_marking = None

        if frame_count % sample_rate != 0:
            # Note: with sample_rate > 1 we'd be wasting GPU work on frames
            # we then skip. sample_rate=1 in this codebase, so it's moot.
            continue

        processed_count += 1

        badminton_detections = {
            "frame": frame_count,
            "players": [],
            "shuttlecocks": [],
            "rackets": [],
            "other": []
        }

        if detection_results and len(detection_results) > 0:
            det_result = detection_results[0]
            if det_result.boxes is not None and len(det_result.boxes) > 0:
                boxes = det_result.boxes
                for i in range(len(boxes)):
                    box = boxes[i]
                    cls_id = int(box.cls.cpu().numpy()[0])
                    conf = float(box.conf.cpu().numpy()[0])
                    xyxy = box.xyxy.cpu().numpy()[0]

                    x_center = (xyxy[0] + xyxy[2]) / 2
                    y_center = (xyxy[1] + xyxy[3]) / 2
                    box_width = xyxy[2] - xyxy[0]
                    box_height = xyxy[3] - xyxy[1]

                    class_name = detection_model.names.get(cls_id, f"class_{cls_id}")

                    det_entry = {
                        "class": class_name,
                        "confidence": conf,
                        "x": float(x_center),
                        "y": float(y_center),
                        "width": float(box_width),
                        "height": float(box_height),
                        "class_id": cls_id,
                        "detection_id": None
                    }

                    class_lower = class_name.lower()
                    if class_lower in ["shuttle", "shuttlecock", "birdie", "ball"] or \
                       any(s in class_lower for s in ["shuttle", "birdie", "ball"]):
                        badminton_detections["shuttlecocks"].append(det_entry)
                    elif class_lower in ["racket", "racquet"] or "racket" in class_lower or "racquet" in class_lower:
                        badminton_detections["rackets"].append(det_entry)

        # Preserve raw candidates for replay before the rally ROI rejects
        # above-court positions. The legacy loop below replaces this list.
        if badminton_detections["shuttlecocks"]:
            replay_boxes[frame_count] = badminton_detections["shuttlecocks"]

        # Extract best shuttle position
        shuttle_position = None

        if tracknet_available and frame_count in tracknet_positions:
            tn_pos = tracknet_positions[frame_count]
            if tn_pos.get("visible"):
                tx, ty = tn_pos["x"], tn_pos["y"]
                if not _shuttle_in_court(tx, ty, frame_to_marking):
                    pass
                elif _is_static_cluster(tx, ty):
                    pass
                elif prev_shuttle_pos is not None:
                    movement = math.sqrt((tx - prev_shuttle_pos["x"])**2 + (ty - prev_shuttle_pos["y"])**2)
                    if movement < SHUTTLE_MIN_MOVEMENT:
                        _add_to_static(tx, ty)
                    else:
                        shuttle_position = {"x": tx, "y": ty, "source": "tracknet"}
                else:
                    shuttle_position = {"x": tx, "y": ty, "source": "tracknet"}

        if shuttle_position is None and badminton_detections["shuttlecocks"]:
            candidates = sorted(badminton_detections["shuttlecocks"], key=lambda s: s["confidence"], reverse=True)

            for candidate in candidates:
                cx, cy = candidate["x"], candidate["y"]

                if not _shuttle_in_court(cx, cy, frame_to_marking):
                    continue

                is_static = False
                for cluster in shuttle_static_clusters:
                    if math.sqrt((cx - cluster["x"])**2 + (cy - cluster["y"])**2) < SHUTTLE_STATIC_DIST_THRESHOLD:
                        cluster["count"] += 1
                        cluster["x"] = (cluster["x"] * (cluster["count"] - 1) + cx) / cluster["count"]
                        cluster["y"] = (cluster["y"] * (cluster["count"] - 1) + cy) / cluster["count"]
                        is_static = True
                        break

                if is_static:
                    continue

                if prev_shuttle_pos is not None:
                    movement = math.sqrt((cx - prev_shuttle_pos["x"])**2 + (cy - prev_shuttle_pos["y"])**2)
                    if movement < SHUTTLE_MIN_MOVEMENT:
                        found_cluster = False
                        for cluster in shuttle_static_clusters:
                            if math.sqrt((cx - cluster["x"])**2 + (cy - cluster["y"])**2) < SHUTTLE_STATIC_DIST_THRESHOLD * 2:
                                cluster["count"] += 1
                                found_cluster = True
                                break
                        if not found_cluster:
                            shuttle_static_clusters.append({"x": cx, "y": cy, "count": 1})
                        continue

                shuttle_position = {"x": cx, "y": cy, "source": "yolo"}
                break

            if shuttle_position:
                prev_shuttle_pos = shuttle_position

        if shuttle_position and shuttle_position.get("source") == "tracknet":
            prev_shuttle_pos = shuttle_position

        shuttle_static_clusters = [
            c for c in shuttle_static_clusters
            if c["count"] >= SHUTTLE_STATIC_COUNT_THRESHOLD
        ]

        if badminton_detections["shuttlecocks"]:
            filtered_shuttles = []
            for det in badminton_detections["shuttlecocks"]:
                dx, dy = det["x"], det["y"]
                if not _shuttle_in_court(dx, dy, frame_to_marking):
                    continue
                is_known_static = False
                for cluster in shuttle_static_clusters:
                    if math.sqrt((dx - cluster["x"])**2 + (dy - cluster["y"])**2) < SHUTTLE_STATIC_DIST_THRESHOLD:
                        is_known_static = True
                        break
                if is_known_static:
                    continue
                filtered_shuttles.append(det)
            badminton_detections["shuttlecocks"] = filtered_shuttles

        frame_data = {
            "frame": frame_count,
            "timestamp": frame_pts,
            "players": [],
            "badminton_detections": badminton_detections,
            "shuttle_position": shuttle_position,
        }

        _zoom_observed = False
        if pose_results and len(pose_results) > 0:
            result = pose_results[0]

            has_tracking = result.boxes is not None and result.boxes.is_track
            track_ids = result.boxes.id.int().cpu().tolist() if has_tracking and result.boxes.id is not None else None
            boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None and len(result.boxes) > 0 else None

            _mx_kp_xy = (result.keypoints.xy.cpu().numpy()
                         if result.keypoints is not None
                         and result.keypoints.xy is not None else None)
            _mx_kp_conf = (result.keypoints.conf.cpu().numpy()
                           if result.keypoints is not None
                           and result.keypoints.conf is not None else None)
            tracker_metrics.update(
                frame_idx=frame_count,
                frame_pts=frame_pts,
                track_ids=track_ids,
                boxes=boxes,
                kpts_xy=_mx_kp_xy,
                kpts_conf=_mx_kp_conf,
            )

            # The zoom's picks join the full-frame pass's people here, before
            # every filter below: the court area, sitting and movement filters
            # and the identity tracker still decide who is who.
            _full_xy = (result.keypoints.xy.cpu().numpy()
                        if result.keypoints is not None and result.keypoints.xy is not None else None)
            _full_conf = (result.keypoints.conf.cpu().numpy()
                          if result.keypoints is not None and result.keypoints.conf is not None else None)
            if player_zoom is not None and zoom_switch.on:
                def _zoomed():
                    picks = _zoom_pass(frame, frame_to_marking, camera_now,
                                       camera_following if camera_armed else True)
                    return merge_zoom_picks(_full_xy, _full_conf, boxes, track_ids, picks) if picks else None

                _merged = zoom_switch.run(_zoomed, None)
                if _merged is not None:
                    _full_xy, _full_conf, boxes, track_ids = _merged
                if not zoom_switch.on and not zoom_failure_logged:
                    zoom_failure_logged = True
                    await send_log(
                        f"Zoom pass stopped at frame {frame_count} ({zoom_switch.failure}); "
                        "later frames use the full-frame pass alone",
                        "warning", "processing",
                    )

            if _full_xy is not None:
                kpts_data = _full_xy
                kpts_conf = _full_conf

                skeleton_data = []

                # One detection reported under two track ids is one person;
                # see distinct_people.
                for person_idx in distinct_people(kpts_data, boxes):
                    kpts = kpts_data[person_idx]
                    conf = kpts_conf[person_idx] if kpts_conf is not None else None

                    track_id = track_ids[person_idx] if track_ids and person_idx < len(track_ids) else -1

                    center = skeleton_center_from_keypoints(kpts)
                    if center is None:
                        continue

                    bbox = None
                    area = 0
                    if boxes is not None and person_idx < len(boxes):
                        box = boxes[person_idx]
                        bbox = {"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3]}
                        area = (box[2] - box[0]) * (box[3] - box[1])
                    else:
                        bbox = skeleton_bbox_from_keypoints(kpts)
                        if bbox:
                            area = (bbox["x2"] - bbox["x1"]) * (bbox["y2"] - bbox["y1"])

                    if bbox is None:
                        continue

                    # From here on the loop decides on the shadow (marking
                    # frame pixels) and emits shadow["_orig"] (frame pixels).
                    # Cumulative movement is measured on the shadow so a pan
                    # does not count as a spectator walking.
                    skeleton = stabilised_skeleton({
                        "track_id": track_id,
                        "center": center,
                        "kpts": kpts,
                        "conf": conf,
                        "bbox": bbox,
                        "area": area,
                    }, frame_to_marking)
                    center = skeleton["center"]

                    if track_id >= 0:
                        if track_id in track_positions:
                            prev = track_positions[track_id]
                            dx = center[0] - prev["x"]
                            dy = center[1] - prev["y"]
                            movement = (dx**2 + dy**2)**0.5
                            track_cumulative_movement[track_id] = track_cumulative_movement.get(track_id, 0.0) + movement

                        track_positions[track_id] = {"x": center[0], "y": center[1], "frame": frame_count}

                    skeleton["cumulative_movement"] = (
                        track_cumulative_movement.get(track_id, 0.0) if track_id >= 0 else 0.0
                    )
                    skeleton_data.append(skeleton)

                if court_roi_active and court_polygon is not None:
                    in_court_skeletons = []
                    for s in skeleton_data:
                        bbox = s["bbox"]
                        # Box bottom, or ankles while the camera is followed:
                        # see court_area_admits for why each half is there.
                        if court_area_admits(s, court_polygon, camera_following):
                            if is_sitting_pose(s["kpts"], bbox, s.get("conf")):
                                s["is_sitting"] = True
                            else:
                                s["is_sitting"] = False
                            in_court_skeletons.append(s)
                else:
                    COURT_X_MIN = width * 0.12
                    COURT_X_MAX = width * 0.88
                    COURT_Y_MIN = height * 0.05
                    COURT_Y_MAX = height * 0.95

                    in_court_skeletons = []
                    for s in skeleton_data:
                        if COURT_X_MIN <= s["center"][0] <= COURT_X_MAX and COURT_Y_MIN <= s["center"][1] <= COURT_Y_MAX:
                            s["is_sitting"] = is_sitting_pose(s["kpts"], s["bbox"], s.get("conf"))
                            in_court_skeletons.append(s)

                standing_skeletons = [s for s in in_court_skeletons if not s.get("is_sitting", False)]
                sitting_skeletons = [s for s in in_court_skeletons if s.get("is_sitting", False)]

                if sitting_skeletons and processed_count <= 10:
                    print(f"[MODAL] Frame {frame_count}: Filtered {len(sitting_skeletons)} sitting person(s) (likely judges)")

                if len(standing_skeletons) >= 2:
                    candidate_skeletons = standing_skeletons
                elif len(standing_skeletons) == 1 and len(sitting_skeletons) >= 1:
                    high_movement_sitting = [
                        s for s in sitting_skeletons
                        if s.get("cumulative_movement", 0) >= MIN_CUMULATIVE_MOVEMENT
                    ]
                    candidate_skeletons = standing_skeletons + high_movement_sitting
                else:
                    candidate_skeletons = in_court_skeletons

                if len(candidate_skeletons) <= 2:
                    active_skeletons = sorted(
                        candidate_skeletons,
                        key=lambda s: s["area"],
                        reverse=True
                    )
                elif frame_count > MOVEMENT_WARMUP_FRAMES:
                    active_skeletons = sorted(
                        candidate_skeletons,
                        key=lambda s: s["cumulative_movement"],
                        reverse=True
                    )
                    active_skeletons = [
                        s for s in active_skeletons
                        if s["cumulative_movement"] >= MIN_CUMULATIVE_MOVEMENT
                    ][:2]
                else:
                    active_skeletons = sorted(
                        candidate_skeletons,
                        key=lambda s: s["area"],
                        reverse=True
                    )[:2]

                for skel in active_skeletons:
                    bbox = skel["_orig"]["bbox"]
                    badminton_detections["players"].append({
                        "class": "player",
                        "confidence": 0.9,
                        "x": float((bbox["x1"] + bbox["x2"]) / 2),
                        "y": float((bbox["y1"] + bbox["y2"]) / 2),
                        "width": float(bbox["x2"] - bbox["x1"]),
                        "height": float(bbox["y2"] - bbox["y1"]),
                        "class_id": 0,
                        "detection_id": skel["track_id"],
                    })

                # =========================================================
                # ROBUST PLAYER-SKELETON MATCHING via PlayerIdentityTracker
                # =========================================================
                matched_players = identity_tracker.match_skeletons(
                    active_skeletons, frame_count
                )

                # Attach canonical player_id to each emitted player bbox
                track_id_to_pid: Dict[Any, int] = {}
                for _pid, _kpts, _ in matched_players:
                    for _skel in active_skeletons:
                        if _skel["kpts"] is _kpts:
                            _tid = _skel.get("track_id")
                            if _tid is not None and _tid >= 0:
                                track_id_to_pid[_tid] = _pid
                            break
                for _bbox in badminton_detections["players"]:
                    _tid = _bbox.get("detection_id")
                    if _tid is not None and _tid in track_id_to_pid:
                        _bbox["player_id"] = track_id_to_pid[_tid]

                if frame_count == identity_tracker.CALIBRATION_FRAMES + 1:
                    stats = identity_tracker.get_stats()
                    await send_log(
                        f"Player identity calibration complete: "
                        f"midline_y={stats['court_midline_y']:.0f}, "
                        f"P0={stats['player_0_side']}, P1={stats['player_1_side']}",
                        "success", "processing"
                    )
                if identity_tracker.frames_unsplittable > 0 and frame_count % 500 == 0:
                    pct = 100.0 * identity_tracker.frames_unsplittable / max(frame_count, 1)
                    await send_log(
                        f"Identity tracker: {identity_tracker.frames_unsplittable} frame(s) "
                        f"({pct:.1f}%) had two skeletons that could not be split "
                        "one-per-side of the net",
                        "info", "processing"
                    )

                # The identity tracker matched shadows; each is found again
                # by its own keypoint array, and its original is what is
                # emitted below.
                shadow_by_kpts = {id(s["kpts"]): s for s in active_skeletons}
                if player_zoom is not None and zoom_switch.on:
                    _emitted = {}
                    for _pid, _shadow_kpts, _ in matched_players:
                        _ob = shadow_by_kpts[id(_shadow_kpts)]["_orig"].get("bbox")
                        if _ob:
                            _emitted[_pid] = (_ob["x1"], _ob["y1"], _ob["x2"], _ob["y2"])
                    zoom_switch.run(lambda: player_zoom.observe(_emitted), None)
                    _zoom_observed = True
                for player_id, shadow_kpts, conf in matched_players:
                    matched_shadow = shadow_by_kpts[id(shadow_kpts)]
                    kpts = matched_shadow["_orig"]["kpts"]
                    player_data = {
                        "player_id": player_id,
                        "keypoints": [],
                        "center": {"x": 0.0, "y": 0.0},
                        "current_speed": 0.0,
                    }

                    for kp_idx, (pt, c) in enumerate(zip(kpts, conf if conf is not None else [0.5] * len(kpts))):
                        if kp_idx < len(keypoint_names):
                            player_data["keypoints"].append({
                                "name": keypoint_names[kp_idx],
                                "x": float(pt[0]),
                                "y": float(pt[1]),
                                "confidence": float(c),
                            })

                    left_ankle = next((k for k in player_data["keypoints"] if k["name"] == "left_ankle"), None)
                    right_ankle = next((k for k in player_data["keypoints"] if k["name"] == "right_ankle"), None)
                    left_hip = next((k for k in player_data["keypoints"] if k["name"] == "left_hip"), None)
                    right_hip = next((k for k in player_data["keypoints"] if k["name"] == "right_hip"), None)

                    center_x = None
                    center_y = None

                    if left_ankle and right_ankle and left_ankle.get("x", 0) > 0 and right_ankle.get("x", 0) > 0:
                        center_x = (left_ankle["x"] + right_ankle["x"]) / 2
                        center_y = (left_ankle["y"] + right_ankle["y"]) / 2
                    elif left_hip and right_hip and left_hip.get("x", 0) > 0 and right_hip.get("x", 0) > 0:
                        center_x = (left_hip["x"] + right_hip["x"]) / 2
                        center_y = (left_hip["y"] + right_hip["y"]) / 2

                    if center_x is not None and center_y is not None:
                        player_data["position"] = {"x": center_x, "y": center_y}
                        player_data["center"] = {"x": center_x, "y": center_y}

                        # Emitted: results.json's players[].positions, in
                        # frame pixels like every other emitted coordinate.
                        if player_id in player_positions:
                            player_positions[player_id].append({
                                "frame": frame_count,
                                "x": center_x,
                                "y": center_y,
                            })

                        # Decided: speed and distance read the same point in
                        # the marking frame's pixels, where the jump gate's
                        # pixels mean what they say and the court homography
                        # (fitted on the marking frame) maps it to metres.
                        if frame_to_marking is not None:
                            speed_x, speed_y = (
                                float(v) for v in _to_marking_frame(frame_to_marking, [(center_x, center_y)])[0]
                            )
                        else:
                            speed_x, speed_y = center_x, center_y

                        track_id = player_id
                        current_speed = 0.0
                        is_valid_tracking = True

                        if track_id in player_tracks:
                            prev = player_tracks[track_id]
                            dt = (frame_count - prev["frame"]) / fps

                            if dt > 0:
                                    dx = speed_x - prev["x"]
                                    dy = speed_y - prev["y"]
                                    distance_px = np.sqrt(dx**2 + dy**2)

                                    frames_elapsed = max(1, frame_count - prev["frame"])
                                    px_per_frame = distance_px / frames_elapsed

                                    if px_per_frame > MAX_PX_PER_FRAME:
                                        current_speed = 0.0
                                        is_valid_tracking = False
                                    else:
                                        if homography_matrix is not None:
                                            pt_cur = cv2.perspectiveTransform(
                                                np.array([[[speed_x, speed_y]]], dtype=np.float32),
                                                homography_matrix
                                            )
                                            pt_prev = cv2.perspectiveTransform(
                                                np.array([[[prev["x"], prev["y"]]]], dtype=np.float32),
                                                homography_matrix
                                            )
                                            dm_x = pt_cur[0][0][0] - pt_prev[0][0][0]
                                            dm_y = pt_cur[0][0][1] - pt_prev[0][0][1]
                                            distance_m = float(np.sqrt(dm_x**2 + dm_y**2))
                                        else:
                                            reference_dimension = max(width, height)
                                            meters_per_pixel = 13.4 / (reference_dimension * 0.8)
                                            distance_m = distance_px * meters_per_pixel
                                        speed_mps = distance_m / dt

                                        # Thresholds come from speed_calc so this
                                        # loop and `recalculate_speeds` cannot
                                        # disagree. The old metres-per-frame gate
                                        # is gone: it was the same gate as the
                                        # speed cap expressed per frame, which
                                        # made it fps-dependent (binding at 25fps,
                                        # inert at 60fps).
                                        is_valid_measurement = True

                                        if speed_mps > MAX_REALISTIC_SPEED_MPS:
                                            is_valid_measurement = False
                                            is_valid_tracking = False
                                            print(f"[MODAL] Player {track_id} frame {frame_count}: Rejected - speed {speed_mps*3.6:.1f} km/h > {MAX_REALISTIC_SPEED_MPS*3.6:.1f} km/h limit")

                                        if is_valid_measurement:
                                            current_speed = speed_mps * 3.6

                                            if track_id in player_speed_windows:
                                                window = player_speed_windows[track_id]

                                                if median_speed_rejects(window, current_speed):
                                                    is_valid_measurement = False
                                                    is_valid_tracking = False
                                                    print(f"[MODAL] Player {track_id} frame {frame_count}: Rejected by median filter - {current_speed:.1f} km/h vs running median")
                                                    current_speed = 0.0
                                                else:
                                                    window.append(current_speed)
                                                    if len(window) > SPEED_WINDOW_SIZE:
                                                        window.pop(0)
                                        else:
                                            current_speed = 0.0

                                        if is_valid_measurement and current_speed > 0:
                                            if track_id in player_distances:
                                                player_distances[track_id] += distance_m

                                            if track_id in player_speeds:
                                                player_speeds[track_id].append(current_speed)

                        player_data["current_speed"] = current_speed

                        if is_valid_tracking:
                            player_tracks[track_id] = {
                                "x": speed_x,
                                "y": speed_y,
                                "frame": frame_count,
                            }

                    if player_data["keypoints"]:
                        pose_result = classify_pose(player_data["keypoints"])
                        player_data["pose"] = {
                            "pose_type": pose_result["pose_type"],
                            "confidence": pose_result["confidence"],
                            "body_angles": pose_result.get("body_angles"),
                        }
                    else:
                        player_data["pose"] = {
                            "pose_type": "unknown",
                            "confidence": 0.0,
                            "body_angles": None,
                        }

                    frame_data["players"].append(player_data)

        if player_zoom is not None and zoom_switch.on and not _zoom_observed:
            zoom_switch.run(lambda: player_zoom.observe({}), None)
        frame_data["players"].sort(key=lambda p: p["player_id"])

        skeleton_frames_file.write(json.dumps(frame_data) + "\n")
        skeleton_frame_count += 1

        # Send progress updates every 2 seconds
        now = time.time()
        if now - last_progress_update >= 2.0:
            progress = (frame_count / total_frames) * 100
            elapsed = now - phase_start
            fps_actual = processed_count / elapsed if elapsed > 0 else 0
            await send_status_update("processing_phase2", progress, frame_count, total_frames)
            if int(elapsed) % 10 < 3:
                print(f"[MODAL] [phase2] Frame {frame_count}/{total_frames} ({progress:.1f}%) | "
                      f"{fps_actual:.1f} fps")
            last_progress_update = now

    cap.release()
    skeleton_frames_file.close()

    # Read skeleton frames back from disk
    await send_log("Loading skeleton data for post-processing...", "info", "processing")
    skeleton_frames: List[Dict[str, Any]] = []
    with open(skeleton_frames_path, "r") as f:
        for line in f:
            skeleton_frames.append(json.loads(line))
    print(f"[MODAL] [phase2] Loaded {len(skeleton_frames)} skeleton frames from disk")

    await send_log(f"Processed {processed_count} frames", "success", "processing")

    # Identity tracker summary
    if player_zoom is not None:
        await send_log(
            f"Zoom pass: {zoom_stats['follow_calls']} follow windows ({zoom_stats['follow_picks']} kept), "
            f"{zoom_stats['search_calls']} half-court searches ({zoom_stats['search_picks']} found)",
            "info", "processing",
        )
    tracker_stats = identity_tracker.get_stats()
    await send_log(
        f"Identity tracker: calibrated={tracker_stats['calibration_complete']}, "
        f"sides=P0:{tracker_stats['player_0_side']}/P1:{tracker_stats['player_1_side']} "
        f"(net_line={'yes' if tracker_stats['net_line_used'] else 'midline fallback'}), "
        f"P0_positions={tracker_stats['player_0_positions']}, "
        f"P1_positions={tracker_stats['player_1_positions']}",
        "info", "processing"
    )
    # Court side is a hard constraint, so identity swaps cannot occur. Two
    # separate coverage signals replace the old swap counter.
    if processed_count:
        unsplittable = tracker_stats["frames_unsplittable"]
        single = tracker_stats["frames_single_skeleton"]
        # The constraint's own failure mode: both players were detected but both
        # landed on one side, so one was dropped. This is what sizes NET_BAND_PX
        # — it should be near zero on healthy footage.
        if unsplittable:
            pct = 100.0 * unsplittable / processed_count
            await send_log(
                f"{unsplittable} frame(s) ({pct:.1f}%) had two skeletons that could not "
                f"be split one-per-side of the net (NET_BAND_PX="
                f"{identity_tracker.NET_BAND_PX:.0f}px). Consistently high means the "
                "band is too narrow for this camera angle.",
                "warning" if pct > 5 else "info", "processing"
            )
        # Upstream pose coverage, not identity: only one player was detected at
        # all. Common on real footage; informational only.
        if single:
            await send_log(
                f"{single} frame(s) ({100.0 * single / processed_count:.1f}%) had only "
                "one player detected; the other carries no data on those frames",
                "info", "processing"
            )

    # Finalize raw-tracker metrics
    try:
        metrics_summary = tracker_metrics.finalize(identity_tracker_stats=tracker_stats)
        await send_log(
            f"Tracker metrics: id_switches={metrics_summary['id_switches']} "
            f"({metrics_summary['id_switches_per_min']}/min), "
            f"coverage_2p={metrics_summary['coverage_both_players']}, "
            f"unique_tids={metrics_summary['unique_track_ids']}, "
            f"teleports={metrics_summary['teleport_events']}",
            "info", "processing"
        )
    except Exception as _mex:
        print(f"[tracker-metrics] finalize failed: {_mex}")

    # Where the camera was over the pass, for the pose file. None when there
    # were no marks, the video ended before the marking frame, or the marking
    # frame had too little texture to follow: the phone then selects with the
    # fixed marks, as for a file that never had a camera section.
    camera_motion = None
    if camera_tracker is not None:
        try:
            camera_motion = camera_tracker.finish()
        except Exception as camera_err:
            print(f"[MODAL] [phase2] Camera tracker finish failed: {camera_err!r}")
        if camera_stopped_at is not None:
            kept = len(camera_motion.samples) if camera_motion is not None else 0
            await send_log(
                f"Camera tracking stopped at frame {camera_stopped_at} after an error; "
                f"{kept} samples kept; the pose file has no camera after it",
                "warning", "court",
            )
        elif camera_motion is not None:
            await send_log(
                f"Camera followed: {camera_tracker.accepted} samples accepted, "
                f"{camera_tracker.dropped} dropped",
                "success" if camera_tracker.dropped == 0 else "info", "court",
            )
        else:
            await send_log(
                "Camera not followed; the pose file carries no camera and "
                "the phone selects with the fixed marks",
                "warning", "court",
            )

    tracking_state: Dict[str, Any] = {
        "replay_boxes": replay_boxes,
        "player_positions": player_positions,
        "player_distances": player_distances,
        "player_speeds": player_speeds,
        "processed_count": processed_count,
        "player_zoom": (
            dict(zoom_stats, failure=zoom_switch.failure) if player_zoom is not None else None
        ),
        "skeleton_frame_count": skeleton_frame_count,
        "tracker_stats": tracker_stats,
        "camera_motion": camera_motion,
    }

    return skeleton_frames, tracking_state


async def _compute_analytics(
    skeleton_frames: List[Dict[str, Any]],
    manual_court_keypoints: Optional[Dict],
    shuttle_positions: Dict[int, Dict[str, Any]],
    tracking_state: Dict[str, Any],
    fps: float,
    total_frames: int,
    width: int,
    height: int,
    send_log,
) -> Dict[str, Any]:
    """
    Phase 2: aggregate player summaries, court detection, zone analytics,
    shuttle metrics from the full skeleton_frames produced by
    `_run_full_yolo_loop`.

    Returns a dict with the legacy `results_data` analytics keys:
      - `players` (players_summary list)
      - `processed_frames`
      - `video_width`, `video_height`
      - `shuttle`, `court_detection`, `player_zone_analytics`
        (None placeholders — the pre-refactor worker also produced None here)
      - `skeleton_data` is NOT returned by this function (the worker merges
        skeleton_frames into the final payload directly).
    """
    player_positions = tracking_state["player_positions"]
    player_distances = tracking_state["player_distances"]
    player_speeds = tracking_state["player_speeds"]
    processed_count = tracking_state["processed_count"]

    # Build player summary data from tracked positions
    # Use physiological limits based on badminton research:
    # - Typical footwork: 1-4 m/s (4-15 km/h)
    # - Quick lunges/recoveries: 4-7 m/s (15-25 km/h)
    # - Maximum burst (extremely rare): up to 7 m/s (25 km/h)
    MAX_VALID_SPEED_KMH = 25.0
    TYPICAL_MAX_SPEED_KMH = 15.0
    SUSPICIOUS_SPEED_KMH = 20.0

    players_summary = []
    for player_id in range(2):
        speeds = player_speeds.get(player_id, [])
        positions = player_positions.get(player_id, [])
        distance = player_distances.get(player_id, 0.0)

        # Stage 1: Hard filter
        filtered_speeds = [s for s in speeds if s <= MAX_VALID_SPEED_KMH]

        # Stage 2: IQR-based outlier removal
        if len(filtered_speeds) >= 5:
            sorted_speeds = sorted(filtered_speeds)
            q1_idx = len(sorted_speeds) // 4
            q3_idx = 3 * len(sorted_speeds) // 4
            q1 = sorted_speeds[q1_idx]
            q3 = sorted_speeds[q3_idx]
            iqr = q3 - q1
            upper_bound = min(q3 + 1.5 * iqr, SUSPICIOUS_SPEED_KMH)
            filtered_speeds = [s for s in filtered_speeds if s <= upper_bound]

        # Stage 3: Remove top 5%
        if len(filtered_speeds) >= 5:
            sorted_filtered = sorted(filtered_speeds)
            cutoff_idx = int(len(sorted_filtered) * 0.95)
            if cutoff_idx > 0:
                filtered_speeds = sorted_filtered[:cutoff_idx]

        avg_speed = sum(filtered_speeds) / len(filtered_speeds) if filtered_speeds else 0.0
        max_speed = max(filtered_speeds) if filtered_speeds else 0.0

        avg_speed = min(avg_speed, TYPICAL_MAX_SPEED_KMH)
        max_speed = min(max_speed, MAX_VALID_SPEED_KMH)

        players_summary.append({
            "player_id": player_id,
            "avg_speed": round(avg_speed, 2),
            "max_speed": round(max_speed, 2),
            "total_distance": round(distance, 2),
            "positions": positions,
            "keypoints_history": [],
        })

    await send_log(f"Player 1: {len(player_positions[0])} positions, {player_distances[0]:.1f}m", "info", "processing")
    await send_log(f"Player 2: {len(player_positions[1])} positions, {player_distances[1]:.1f}m", "info", "processing")

    return {
        "players": players_summary,
        "processed_frames": processed_count,
        "video_width": width,
        "video_height": height,
        "shuttle": None,
        "court_detection": None,
        "player_zone_analytics": None,
    }


# Modal app configuration
app = modal.App("badminton-supabase-processor")

# Volume for temporary storage and model caching
vol = modal.Volume.from_name("badminton-processor-cache", create_if_missing=True)

# Volume for trained models (shared with modal_inference.py)
models_vol = modal.Volume.from_name("badminton-tracker-models", create_if_missing=True)
# MODELS_PATH is defined near the top of the file (see comment there) so that
# module-level constants built from it, e.g. GB_BALL_MODEL_PATH, resolve at
# import time.

# Image with all dependencies
# Add local backend modules (tracknet, rally_detection) to the container
_backend_dir = Path(__file__).parent
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "ffmpeg",
        "libgl1-mesa-glx",
        "libglib2.0-0",
        "libsm6",
        "libxext6",
        "libxrender-dev",
    )
    .pip_install(
        "fastapi[standard]",
        "opencv-python-headless",
        "numpy",
        "ultralytics>=8.2.0",
        "httpx",
        "python-dotenv",
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "supabase>=2.5.0",
    )
    .add_local_dir(str(_backend_dir / "tracknet"), remote_path="/root/tracknet")
    .add_local_dir(str(_backend_dir / "shuttle_tracking"), remote_path="/root/shuttle_tracking")
    .add_local_file(str(_backend_dir / "rally_detection.py"), remote_path="/root/rally_detection.py")
    .add_local_file(str(_backend_dir / "shot_detection.py"), remote_path="/root/shot_detection.py")
    .add_local_file(str(_backend_dir / "rally_detection_shot_gap.py"), remote_path="/root/rally_detection_shot_gap.py")
    .add_local_file(str(_backend_dir / "speed_calc.py"), remote_path="/root/speed_calc.py")
    .add_local_file(str(_backend_dir / "supabase_helpers.py"), remote_path="/root/supabase_helpers.py")
    .add_local_file(str(_backend_dir / "raw_inference_codec.py"), remote_path="/root/raw_inference_codec.py")
    .add_local_file(str(_backend_dir / "camera_motion.py"), remote_path="/root/camera_motion.py")
    .add_local_file(str(_backend_dir / "player_zoom.py"), remote_path="/root/player_zoom.py")
)


@app.function(
    image=image,
    secrets=[
        modal.Secret.from_name("supabase-secrets"),
        modal.Secret.from_name("modal-shared-secret"),
    ],
)
@modal.fastapi_endpoint(method="POST")
async def process_video(request: Request) -> Dict[str, Any]:
    """
    Lightweight endpoint that validates the request and spawns GPU
    processing in the background. Returns immediately so the Edge Function
    caller doesn't time out.

    Authenticates the caller via HMAC-SHA256 over the raw request body
    using MODAL_SHARED_SECRET (loaded from the 'modal-shared-secret'
    Modal Secret) and expects the hex digest in the X-Signature header.
    """
    from fastapi.responses import JSONResponse

    raw_body = await request.body()
    signature = request.headers.get("X-Signature")
    secret = os.environ.get("MODAL_SHARED_SECRET", "")
    if not verify_hmac(raw_body, signature, secret):
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    payload = json.loads(raw_body)
    video_id = payload.get("video_id")
    owner_id = payload.get("owner_id")
    video_url = payload.get("video_url")
    manual_court_keypoints = payload.get("manual_court_keypoints")
    analysis_mode = payload.get("analysis_mode", "full")

    if not all([video_id, owner_id, video_url]):
        return JSONResponse(
            {"error": "Missing required fields: video_id, owner_id, video_url"},
            status_code=400,
        )

    # Spawn the GPU worker in the background — returns immediately.
    # The worker writes progress/logs/results directly to Supabase via
    # supabase_client(); no callback URL is needed.
    _process_video_worker.spawn(
        video_id=video_id,
        owner_id=owner_id,
        video_url=video_url,
        manual_court_keypoints=manual_court_keypoints,
        analysis_mode=analysis_mode,
    )

    return {"status": "accepted", "video_id": video_id, "owner_id": owner_id}


@app.function(
    image=image,
    secrets=[
        modal.Secret.from_name("supabase-secrets"),
        modal.Secret.from_name("modal-shared-secret"),
    ],
    timeout=120,
)
@modal.fastapi_endpoint(method="POST")
async def recalculate_speeds(request: Request) -> Any:
    """
    Recompute player speeds from stored skeleton data, optionally with
    user-supplied manual court keypoints. HMAC-verified against
    MODAL_SHARED_SECRET (same scheme as `process_video`).

    Request body (JSON):
      {
        "video_id": str,
        "owner_id": str,
        "results_storage_path": str,
        "manual_court_keypoints": Optional[dict],
      }

    Response (JSON):
      {
        "video_id": str,
        "speed_data": <speed_calc result>,
        "manual_keypoints_used": bool,
        "detection_source": "modal",
        "status": "success",
      }
    """
    from fastapi.responses import JSONResponse

    raw_body = await request.body()
    signature = request.headers.get("X-Signature")
    secret = os.environ.get("MODAL_SHARED_SECRET", "")
    if not verify_hmac(raw_body, signature, secret):
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError:
        return JSONResponse({"error": "invalid json"}, status_code=400)

    video_id = payload.get("video_id")
    owner_id = payload.get("owner_id")
    results_storage_path = payload.get("results_storage_path")
    manual_keypoints = payload.get("manual_court_keypoints")

    if not all([video_id, owner_id, results_storage_path]):
        return JSONResponse(
            {
                "error": "Missing required fields: "
                         "video_id, owner_id, results_storage_path"
            },
            status_code=400,
        )

    # Download results.json from Supabase Storage. supabase-py is sync; run
    # in a worker thread to avoid blocking the event loop.
    sb = supabase_client()
    try:
        blob = await asyncio.to_thread(
            lambda: sb.storage.from_("results").download(results_storage_path)
        )
    except Exception as e:  # noqa: BLE001 — surface the underlying message
        return JSONResponse(
            {"error": f"failed to fetch results: {str(e)[:200]}"},
            status_code=404,
        )
    if not blob:
        return JSONResponse({"error": "results not found"}, status_code=404)

    try:
        results = json.loads(blob)
    except (json.JSONDecodeError, TypeError):
        return JSONResponse({"error": "results not valid JSON"}, status_code=500)

    # Late import — keeps cold-start cost out of unrelated function paths.
    from speed_calc import calculate_speeds_from_skeleton

    speed_data = calculate_speeds_from_skeleton(
        skeleton_data=results.get("skeleton_data", []),
        fps=float(results.get("fps", 30.0)),
        video_width=int(results.get("video_width", 1920)),
        video_height=int(results.get("video_height", 1080)),
        manual_court_keypoints=manual_keypoints,
    )

    return JSONResponse({
        "video_id": video_id,
        "speed_data": speed_data,
        "manual_keypoints_used": speed_data.get("manual_keypoints_used", False),
        "detection_source": "modal",
        "status": "success",
    })


@app.function(
    gpu="A10G",
    timeout=7200,  # 2 hours (long videos can exceed 60 min on T4; A10G should fit comfortably under 2 h)
    memory=8192,   # 8 GB RAM (skeleton data + JSON serialization for long videos)
    image=image,
    volumes={"/cache": vol, MODELS_PATH: models_vol},
    secrets=[modal.Secret.from_name("supabase-secrets")],
)
async def _process_video_worker(
    video_id: str,
    owner_id: str,
    video_url: str,
    manual_court_keypoints: Optional[Dict] = None,
    analysis_mode: str = "full",
) -> Dict[str, Any]:
    """
    Phase 1 GPU worker: rally segmentation + clip cutting only.

    Pipeline:
      1. Set status to 'processing_phase1'.
      2. Stream the video to /cache.
      3. Run TrackNetV3 shuttle tracking over the full video.
      4. Run a DETECTION-ONLY YOLO loop (no pose, no tracking, no skeleton
         accumulation) — produces a slim per-frame stream with shuttle
         positions + raw detections, sufficient input for the shot-gap
         rally detector.
      5. Run gradient (TrackNet) + shot-gap (YOLO) rally detection,
         union them (matches the Phase 0 benchmark decision).
      6. Serialize a SLIM Phase 1 results JSON and upload to the 'results'
         bucket. The richer per-frame skeleton/analytics payload is
         deferred to Phase 2 (_process_analytics_worker, Task 5).
      7. Cut and upload per-rally clips.
      8. Flip status to 'phase1_complete'.

    On any failure, status flips to 'failed_phase1'.
    """
    import cv2
    import resource

    print(f"[MODAL] [phase1] Starting processing for video: {video_id}")
    print(f"[MODAL] [phase1] Owner: {owner_id}")
    print(f"[MODAL] [phase1] Video URL: {video_url[:100]}...")

    def get_memory_mb() -> float:
        """Get current RSS memory usage in MB."""
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)

    status_update_failures = 0

    async def send_status_update(
        status: str = "processing_phase1",
        progress: float = 0,
        current_frame: int = 0,
        total_frames: int = 0,
        error: Optional[str] = None
    ):
        """Update the videos row with the current processing progress."""
        nonlocal status_update_failures
        update_payload: Dict[str, Any] = {
            "status": status,
            "progress": progress,
            "current_frame": current_frame,
            "total_frames": total_frames,
        }
        if error is not None:
            update_payload["error"] = error
        for attempt in range(3):
            try:
                await asyncio.to_thread(
                    lambda: supabase_client()
                    .table("videos")
                    .update(update_payload)
                    .eq("id", video_id)
                    .execute()
                )
                status_update_failures = 0
                return
            except Exception as e:
                if attempt < 2:
                    await asyncio.sleep(2.0 ** attempt)
                else:
                    status_update_failures += 1
                    print(f"[MODAL] [phase1] Warning: Status update failed after 3 attempts: {e} "
                          f"(total failures: {status_update_failures})")

    async def send_log(
        message: str,
        level: str = "info",
        category: str = "processing",
        phase: Optional[str] = "phase1",
    ):
        """Insert a row into processing_logs for this video.

        `phase` is included so the two-phase pipeline can route logs from
        Phase 1 vs Phase 2 distinctly. The processing_logs row schema may
        not yet have a `phase` column; we send it best-effort and fall back
        to the legacy shape if the insert is rejected.
        """
        log_row = {
            "video_id": video_id,
            "owner_id": owner_id,
            "message": message,
            "level": level,
            "category": category,
        }
        if phase is not None:
            log_row["phase"] = phase
        for attempt in range(2):
            try:
                await asyncio.to_thread(
                    lambda: supabase_client()
                    .table("processing_logs")
                    .insert(log_row)
                    .execute()
                )
                return
            except Exception as e:
                # Schema-mismatch fallback: drop the phase field and retry once.
                if attempt == 0 and "phase" in log_row:
                    log_row.pop("phase", None)
                    await asyncio.sleep(0.5)
                    continue
                if attempt == 0:
                    await asyncio.sleep(2.0)
                else:
                    print(f"[MODAL] [phase1] Warning: Failed to send log: {e}")

    pipeline_start = time.time()
    skeleton_frames: List[Dict[str, Any]] = []

    try:
        phase_start = time.time()

        # Defensive cache cleanup: remove any stale files for this video_id from
        # a previous partial/failed run on the same Modal container.
        stale_files = list(Path("/cache").glob(f"{video_id}*"))
        for stale_path in stale_files:
            try:
                stale_path.unlink()
            except Exception as cleanup_err:
                print(f"[MODAL] [phase1] Warn: failed to remove stale {stale_path}: {cleanup_err}")
        if stale_files:
            print(f"[MODAL] [phase1] Removed {len(stale_files)} stale cache file(s) for {video_id}")

        # Mark the video as entering Phase 1 BEFORE the long-running download
        # starts so the UI can render an accurate state.
        await send_status_update("processing_phase1", 0, 0, 0)
        await send_log("Phase 1: rally segmentation + clip cutting", "info", "processing")

        # Pipeline variant (migration 0006). Fetched from the row rather than
        # the request payload so re-runs and duplicates are self-describing.
        # A fetch failure fails the run — never silently run legacy.
        variant_row = await asyncio.to_thread(
            lambda: supabase_client()
            .table("videos")
            .select("pipeline_variant,manual_court_keypoints")
            .eq("id", video_id)
            .single()
            .execute()
        )
        pipeline_variant = (variant_row.data or {}).get("pipeline_variant") or "legacy"
        # The edge function sends the video ID but does not include the marks.
        # Keep the old shot detector's inputs independent of replay calibration.
        selector_marks = manual_court_keypoints or (variant_row.data or {}).get("manual_court_keypoints")
        await send_log(f"Pipeline variant: {pipeline_variant}", "info", "processing")

        # ------------------------------------------------------------------
        # 1. Download video
        # ------------------------------------------------------------------
        await send_log("Downloading video from storage...", "info", "processing")
        video_path = await _download_video_to_cache(video_id, video_url, send_log)
        file_size_mb = video_path.stat().st_size / (1024 * 1024)
        download_time = time.time() - phase_start
        await send_log(
            f"Video downloaded: {file_size_mb:.1f} MB in {download_time:.1f}s",
            "success", "processing",
        )
        print(f"[MODAL] [phase1] Video downloaded: {video_path} "
              f"({file_size_mb:.1f} MB) in {download_time:.1f}s")
        phase_start = time.time()

        # ------------------------------------------------------------------
        # 2. Probe video metadata
        # ------------------------------------------------------------------
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise Exception("Failed to open video file")
        probed_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        fps, fps_substituted = normalize_fps(probed_fps)
        if fps_substituted:
            await send_log(
                f"Could not read a valid frame rate (probe returned {probed_fps!r}); "
                f"assuming {fps:.0f}fps. Rally timings will be off if the source is "
                "not actually 30fps.",
                "warning", "processing",
            )
        duration = total_frames / fps

        await send_log(f"Video loaded: {width}x{height} @ {fps:.1f}fps", "success", "processing")
        await send_log(f"Total frames: {total_frames} ({duration:.1f}s duration)", "info", "processing")
        await send_status_update("processing_phase1", 0, 0, total_frames)

        # ------------------------------------------------------------------
        # 3. TrackNet shuttle tracking (full-video pass)
        # ------------------------------------------------------------------
        # Leave the separate GB A/B pipeline unchanged. The optional collector
        # sees only original heatmaps and detector results, never InpaintNet.
        shuttle_tracker = None
        if pipeline_variant == "legacy" and os.environ.get("SHUTTLE_TRACKING", "1") != "0":
            try:
                from shuttle_tracking import ShuttleTracker
                shuttle_tracker = ShuttleTracker(total_frames, width, height, fps)
            except Exception as exc:
                await send_log(f"Shuttle selector unavailable: {exc}", "warning", "model")
        tracknet_positions, tracknet_available = await _run_tracknet_pass(
            video_path, send_log, shuttle_tracker=shuttle_tracker,
        )
        if not tracknet_available:
            shuttle_tracker = None
        # Keep direct detections apart from optional gap filling and fusion.
        # This temporary field travels only from Phase 1 to the RAWI encoder.
        replay_shuttles = {
            str(i): [float(p["x"]), float(p["y"])]
            for i, p in tracknet_positions.items()
            if p.get("visible") and p.get("measured")
        }
        tracknet_time = time.time() - phase_start
        mem_mb = get_memory_mb()
        await send_log(
            f"TrackNet phase complete in {tracknet_time:.1f}s (RAM: {mem_mb:.0f} MB)",
            "info", "processing",
        )
        phase_start = time.time()

        # ------------------------------------------------------------------
        # 3b. Good-Badminton ball detector pass (gb_fusion variant only)
        # ------------------------------------------------------------------
        if pipeline_variant == "gb_fusion":
            gb_positions = await _run_gb_ball_pass(video_path, send_log)
            tracknet_positions = _merge_shuttle_sources(tracknet_positions, gb_positions)
            tracknet_available = tracknet_available or any(
                p.get("visible") for p in gb_positions.values()
            )
            from collections import Counter
            src_counts = Counter(
                p["source"]
                for p in tracknet_positions.values()
                if p.get("visible") and p.get("source")
            )
            await send_log(
                f"Fused shuttle coverage by source: {dict(src_counts)}",
                "info", "model",
            )
            gb_time = time.time() - phase_start
            await send_log(f"GB ball phase complete in {gb_time:.1f}s", "info", "processing")
            phase_start = time.time()

        # ------------------------------------------------------------------
        # 4. Detection-only YOLO frame loop (Phase 1's stripped loop)
        # ------------------------------------------------------------------
        await send_log(
            "Running detection-only YOLO loop (Phase 1: no pose, no tracking)...",
            "info", "processing",
        )
        skeleton_frames = await _run_detection_only_loop(
            video_path=video_path,
            total_frames=total_frames,
            fps=fps,
            width=width,
            height=height,
            video_id=video_id,
            tracknet_positions=tracknet_positions,
            tracknet_available=tracknet_available,
            manual_court_keypoints=manual_court_keypoints,
            send_log=send_log,
            send_status_update=send_status_update,
            shuttle_tracker=shuttle_tracker,
        )
        selected = None
        content_times = None
        if shuttle_tracker is not None:
            selected = await asyncio.to_thread(shuttle_tracker.finish, selector_marks)
            if selected is None:
                await send_log(
                    f"Using original shuttle track: {shuttle_tracker.error}", "warning", "model",
                )
            else:
                await send_log(
                    f"Selected measured shuttle positions in "
                    f"{sum(p['visible'] for p in selected.values())}/{len(selected)} frames",
                    "info", "model",
                )
                content_times = shuttle_tracker.content_times
            del shuttle_tracker
        loop_time = time.time() - phase_start
        mem_mb = get_memory_mb()
        await send_log(
            f"Detection loop complete: {len(skeleton_frames)} frames in {loop_time:.1f}s "
            f"(RAM: {mem_mb:.0f} MB)",
            "success", "processing",
        )
        phase_start = time.time()

        # ------------------------------------------------------------------
        # 5. Rally detection: gradient (TrackNet) + shot-gap (YOLO) union
        # ------------------------------------------------------------------
        await send_log("Starting rally detection...", "info", "processing")
        court_polygon = _compute_court_polygon(manual_court_keypoints)
        shuttle_positions = _build_shuttle_positions_dict(
            tracknet_positions=tracknet_positions,
            tracknet_available=tracknet_available,
            skeleton_frames=skeleton_frames,
            fps=fps,
            width=width,
            height=height,
            court_polygon=court_polygon,
        )

        detected_rallies: List[Dict[str, Any]] = []

        if shuttle_positions:
            try:
                sys.path.insert(0, "/root")
                from rally_detection import detect_rallies

                detected_rallies = detect_rallies(
                    shuttle_positions,
                    fps=fps,
                    total_frames=total_frames,
                )
                if detected_rallies:
                    await send_log(
                        f"Detected {len(detected_rallies)} rallies",
                        "success", "processing",
                    )
                else:
                    await send_log("No rallies detected from shuttle data", "warning", "processing")
            except Exception as e:
                await send_log(f"Rally detection error: {e}", "warning", "processing")
                print(f"[MODAL] [phase1] Rally detection error: {e}")

        # Shot-gap detector (Python port of the client-side detector in
        # useAdvancedAnalytics.ts), run on BOTH Phase 1 shuttle tracks:
        #   - raw per-frame fusion (skeleton_frames): accurate rally bounds,
        #     but noise fabricates rallies in replay/idle windows and can
        #     weld adjacent rallies into one;
        #   - filtered track (shuttle_positions, built above for the
        #     gradient detector): reliable rally list/splits, trimmed tails.
        # refine_rallies() keeps the filtered list and widens its bounds
        # toward the raw ones (capped) — accurate clips right after
        # Phase 1, no pose data needed. require_players=False throughout:
        # Phase 1 frames carry no player data.
        # Two rally sets leave this block:
        #   - detected_rallies: gradient ∪ raw shot-gap ("combined") — goes
        #     into results.json, so the web app keeps both timelines.
        #   - clip_rallies: the confirmed separation — drives the
        #     rally_clips cut. Falls back to the combined set. Phase 2
        #     re-cuts from the full skeleton stream with strict browser
        #     parity (require_players=True) and removes stale extras, so
        #     clips converge to the web app's client timeline.
        clip_rallies: List[Dict[str, Any]] = []
        try:
            sys.path.insert(0, "/root")
            from rally_detection_shot_gap import (
                detect_rallies_from_shots,
                refine_rallies,
                union_rallies,
            )
            raw_rallies = detect_rallies_from_shots(
                skeleton_frames, fps, require_players=False
            )
            filtered_frames = [
                {
                    "frame": f["frame"],
                    "timestamp": f["timestamp"],
                    "shuttle_position": (
                        pos
                        if (pos := shuttle_positions.get(f["frame"])) and pos.get("visible")
                        else None
                    ),
                }
                for f in skeleton_frames
            ]
            filtered_rallies = detect_rallies_from_shots(
                filtered_frames, fps, require_players=False
            )
            clip_rallies = refine_rallies(filtered_rallies, raw_rallies, fps=fps)
            if clip_rallies:
                await send_log(
                    f"Using client (shot-gap) rally separation for clips: "
                    f"{len(clip_rallies)} rallies",
                    "success", "processing",
                )
            union = union_rallies(detected_rallies, raw_rallies, fps=fps)
            if len(union) > len(detected_rallies):
                await send_log(
                    f"Combined detection: {len(detected_rallies)} (gradient) + "
                    f"{len(raw_rallies)} (shot-gap) -> {len(union)} (union)",
                    "success", "processing",
                )
            detected_rallies = union
        except Exception as e:
            await send_log(
                f"Shot-gap detector failed (continuing with gradient only): {e}",
                "warning", "processing",
            )
            print(f"[MODAL] [phase1] Shot-gap detector failed: {e}")
        if not clip_rallies:
            clip_rallies = detected_rallies

        rally_time = time.time() - phase_start
        mem_mb = get_memory_mb()
        await send_log(
            f"Rally detection complete in {rally_time:.1f}s (RAM: {mem_mb:.0f} MB)",
            "info", "processing",
        )
        phase_start = time.time()

        # ------------------------------------------------------------------
        # 6. Serialize the slim Phase 1 results JSON
        # ------------------------------------------------------------------
        # Match the Phase 1 payload contract from the design doc:
        #   phase, rallies, shuttle_positions, fps, total_frames, video_metadata.
        # Per-frame skeleton/analytics payload is deferred to Phase 2.
        phase1_results = {
            "phase": "phase1",
            "replay_shuttles": replay_shuttles,
            "pipeline_variant": pipeline_variant,
            "rallies": detected_rallies,
            "shuttle_positions": shuttle_positions,
            "fps": fps,
            "total_frames": total_frames,
            "video_metadata": {
                "duration_seconds": duration,
                "filename": Path(video_path).name,
            },
        }

        if selected is not None:
            from shuttle_tracking import VERSION
            # The public track stays identical across phases. Only the clip
            # splitter needs the original visible subset during Phase 2.
            phase1_results["shuttle_tracking"] = VERSION
            phase1_results["clip_shuttles"] = {
                str(i): point for i, point in shuttle_positions.items() if point["visible"]
            }
            phase1_results["shuttle_positions"] = selected
            if content_times is not None:
                # Repeated pictures, for the phones' flight solver.
                phase1_results["content_times"] = [round(float(t), 6) for t in content_times]
            del selected

        await send_log("Serializing Phase 1 results to JSON...", "info", "processing")
        serialize_start = time.time()
        results_json = json.dumps(phase1_results).encode("utf-8")
        serialize_time = time.time() - serialize_start
        results_mb = len(results_json) / (1024 * 1024)
        mem_mb = get_memory_mb()
        await send_log(
            f"Uploading Phase 1 results ({results_mb:.2f} MB, "
            f"serialized in {serialize_time:.2f}s, RAM: {mem_mb:.0f} MB)...",
            "info", "processing",
        )

        # Free the in-memory slim skeleton stream now we have the JSON blob.
        del skeleton_frames
        skeleton_frames = []

        results_storage_path = f"{owner_id}/{video_id}/results.json"
        await asyncio.to_thread(
            lambda: supabase_client()
            .storage
            .from_("results")
            .upload(
                path=results_storage_path,
                file=results_json,
                file_options={
                    "content-type": "application/json",
                    "upsert": "true",
                },
            )
        )
        print(f"[MODAL] [phase1] Results uploaded to storage: {results_storage_path}")

        # Write phase-1 metadata + storage path back into the videos row.
        results_meta = {
            "phase": "phase1",
            "duration": duration,
            "fps": fps,
            "total_frames": total_frames,
            "has_rally_detection": len(detected_rallies) > 0,
            "rally_count": len(detected_rallies),
            "tracknet_used": tracknet_available,
        }
        await asyncio.to_thread(
            lambda: supabase_client()
            .table("videos")
            .update({
                "results_meta": results_meta,
                "results_storage_path": results_storage_path,
            })
            .eq("id", video_id)
            .execute()
        )

        # ------------------------------------------------------------------
        # 7. Rally clip generation
        # ------------------------------------------------------------------
        if clip_rallies:
            await send_log(
                f"Cutting {len(clip_rallies)} rally clips...",
                "info", "processing",
            )
            try:
                await asyncio.to_thread(
                    lambda: cut_and_upload_rally_clips(
                        video_path=str(video_path),
                        rallies=clip_rallies,
                        video_id=video_id,
                        owner_id=owner_id,
                    )
                )
                await send_log(
                    f"Rally clips uploaded for {len(clip_rallies)} rallies",
                    "success", "processing",
                )
            except Exception as e:
                try:
                    await send_log(
                        f"clip generation pass failed: {str(e)[:200]}",
                        "warning", "processing",
                    )
                except Exception:
                    pass

        # ------------------------------------------------------------------
        # 8. Flip status to phase1_complete and clean up
        # ------------------------------------------------------------------
        total_time = time.time() - pipeline_start
        upload_time = time.time() - phase_start
        await send_log(
            f"Phase 1 complete! Final upload took {upload_time:.1f}s. "
            f"Total pipeline: {total_time:.1f}s ({total_time/60:.1f} min)",
            "success", "processing",
        )

        await send_status_update(
            "phase1_complete",
            # PERCENT, not a fraction. `videos.progress` is 0-100 everywhere
            # else — the in-loop updates above write (frame_count/total)*100 —
            # and AnalysisProgress.vue renders Math.round(progress) directly.
            # A 1.0 here made the bar snap from ~99% to 1% at the finish line,
            # and calculateETA() (which divides by progress/100) print a
            # ~100x-inflated "remaining" on the same tick.
            progress=100.0,
            current_frame=total_frames,
            total_frames=total_frames,
        )

        # Cleanup: remove every cache artifact written for this video_id.
        # Must run AFTER clip cutting (the clip cutter reads video_path).
        for artifact in Path("/cache").glob(f"{video_id}*"):
            artifact.unlink(missing_ok=True)
        vol.commit()

        print(f"[MODAL] [phase1] Phase 1 complete for video: {video_id} in {total_time:.1f}s")

        return {
            "status": "phase1_complete",
            "video_id": video_id,
            "total_frames": total_frames,
            "rally_count": len(detected_rallies),
        }

    except Exception as e:
        import traceback
        error_msg = str(e)
        tb = traceback.format_exc()
        elapsed = time.time() - pipeline_start if 'pipeline_start' in locals() else 0
        print(f"[MODAL] [phase1] Error processing video {video_id} after {elapsed:.1f}s: {error_msg}")
        print(f"[MODAL] [phase1] Traceback:\n{tb}")

        await send_status_update("failed_phase1", error=error_msg)
        await send_log(
            f"Phase 1 failed after {elapsed:.1f}s: {error_msg}",
            "error", "processing",
        )

        # Sweep cache artifacts so a retry starts from scratch.
        for artifact in Path("/cache").glob(f"{video_id}*"):
            artifact.unlink(missing_ok=True)

        try:
            vol.commit()
        except Exception:
            pass

        return {
            "status": "failed_phase1",
            "video_id": video_id,
            "error": error_msg,
        }


@app.function(
    image=image,
    secrets=[
        modal.Secret.from_name("supabase-secrets"),
        modal.Secret.from_name("modal-shared-secret"),
    ],
)
@modal.fastapi_endpoint(method="POST")
async def process_analytics(request: Request) -> Dict[str, Any]:
    """
    Phase 2 entry point: kicks off the analytics worker for a video whose
    Phase 1 (rally segmentation + clip cutting) has already completed.

    Mirrors the `process_video` endpoint: HMAC-authenticates the caller via
    `X-Signature` over the raw body using `MODAL_SHARED_SECRET`, then spawns
    `_process_analytics_worker` and returns 202 immediately so the Edge
    Function caller (`start-analytics`) doesn't time out on the long
    GPU run.

    Request body: `{"video_id": "<uuid>"}`. The worker looks up the
    `storage_path`, `owner_id`, `manual_court_keypoints`, and
    `results_storage_path` itself — Phase 2 only needs the video_id.
    """
    from fastapi.responses import JSONResponse

    raw_body = await request.body()
    signature = request.headers.get("X-Signature")
    secret = os.environ.get("MODAL_SHARED_SECRET", "")
    if not verify_hmac(raw_body, signature, secret):
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    payload = json.loads(raw_body)
    video_id = payload.get("video_id")
    if not video_id:
        return JSONResponse(
            {"error": "Missing required field: video_id"},
            status_code=400,
        )

    _process_analytics_worker.spawn(video_id=video_id)

    return {"status": "accepted", "video_id": video_id}


@app.function(
    gpu="A10G",
    timeout=7200,  # 2 hours - matches Phase 1 worker
    memory=8192,
    image=image,
    volumes={"/cache": vol, MODELS_PATH: models_vol},
    secrets=[modal.Secret.from_name("supabase-secrets")],
)
async def _process_analytics_worker(video_id: str) -> Dict[str, Any]:
    """
    Phase 2 GPU worker: full per-frame YOLO loop + analytics aggregation.

    Pipeline:
      1. Send_log "Phase 2 starting" (phase="phase2").
      2. Set status to 'processing_phase2', progress=0.
      3. Fetch the videos row. Require `results_storage_path` and
         `manual_court_keypoints`; raise if either is null.
      4. Download Phase 1 results JSON from `results_storage_path` and
         extract `rallies`, `shuttle_positions`, `fps`, `total_frames`,
         `video_metadata`.
      5. Re-download the source video to `/cache` (signed URL minted here
         via the service-role client; Phase 1's URL has expired by now).
      6. `_run_full_yolo_loop` -> `(skeleton_frames, tracking_state)`.
      7. `_compute_analytics` -> analytics dict.
      8. Merge analytics + skeleton_frames into the Phase 1 JSON. The
         merged payload spreads `analytics_dict` at the top level so the
         frontend dashboards see the same shape as the pre-refactor
         `results_data` (players, processed_frames, video_width/height,
         shuttle/court_detection/player_zone_analytics, skeleton_data).
         Sets `phase: 'completed'` and preserves Phase 1's
         `rallies`, `shuttle_positions`, `video_metadata`.
      9. Upload merged JSON back to the same `results_storage_path`.
     10. Flip status to 'completed'.
     11. On exception: status -> 'failed_phase2', error -> message,
         send_log at error level.
    """
    import cv2
    import resource

    print(f"[MODAL] [phase2] Starting Phase 2 for video: {video_id}")

    def get_memory_mb() -> float:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)

    status_update_failures = 0

    async def send_status_update(
        status: str = "processing_phase2",
        progress: float = 0,
        current_frame: int = 0,
        total_frames: int = 0,
        error: Optional[str] = None,
    ):
        """Update the videos row with the current Phase 2 progress."""
        nonlocal status_update_failures
        update_payload: Dict[str, Any] = {
            "status": status,
            "progress": progress,
            "current_frame": current_frame,
            "total_frames": total_frames,
        }
        if error is not None:
            update_payload["error"] = error
        for attempt in range(3):
            try:
                await asyncio.to_thread(
                    lambda: supabase_client()
                    .table("videos")
                    .update(update_payload)
                    .eq("id", video_id)
                    .execute()
                )
                status_update_failures = 0
                return
            except Exception as e:
                if attempt < 2:
                    await asyncio.sleep(2.0 ** attempt)
                else:
                    status_update_failures += 1
                    print(f"[MODAL] [phase2] Warning: Status update failed after 3 attempts: {e}")

    # Resolve owner_id lazily — needed for processing_logs rows. Populated
    # once we fetch the videos row in step 3 below.
    owner_id_holder: Dict[str, Optional[str]] = {"owner_id": None}

    async def send_log(
        message: str,
        level: str = "info",
        category: str = "processing",
        phase: Optional[str] = "phase2",
    ):
        """Insert a row into processing_logs for this video, tagged phase=phase2."""
        log_row: Dict[str, Any] = {
            "video_id": video_id,
            "message": message,
            "level": level,
            "category": category,
        }
        if owner_id_holder["owner_id"] is not None:
            log_row["owner_id"] = owner_id_holder["owner_id"]
        if phase is not None:
            log_row["phase"] = phase
        for attempt in range(2):
            try:
                await asyncio.to_thread(
                    lambda: supabase_client()
                    .table("processing_logs")
                    .insert(log_row)
                    .execute()
                )
                return
            except Exception as e:
                # Schema-mismatch fallback: drop the phase field once.
                if attempt == 0 and "phase" in log_row:
                    log_row.pop("phase", None)
                    await asyncio.sleep(0.5)
                    continue
                if attempt == 0:
                    await asyncio.sleep(2.0)
                else:
                    print(f"[MODAL] [phase2] Warning: Failed to send log: {e}")

    pipeline_start = time.time()

    try:
        # 1. Announce start.
        await send_log("Phase 2 starting: full analytics pipeline", "info", "processing")

        # 2. Set status to processing_phase2 (idempotent — the Edge Function
        #    already flipped it, but this clears any stale progress/frame
        #    counters from a prior failed Phase 2 attempt).
        await send_status_update("processing_phase2", 0, 0, 0)

        # Defensive cache cleanup for retries on the same container.
        stale_files = list(Path("/cache").glob(f"{video_id}*"))
        for stale_path in stale_files:
            try:
                stale_path.unlink()
            except Exception as cleanup_err:
                print(f"[MODAL] [phase2] Warn: failed to remove stale {stale_path}: {cleanup_err}")
        if stale_files:
            print(f"[MODAL] [phase2] Removed {len(stale_files)} stale cache file(s) for {video_id}")

        # 3. Fetch videos row.
        sb = supabase_client()
        video_row = await asyncio.to_thread(
            lambda: sb.table("videos").select("*").eq("id", video_id).single().execute()
        )
        if not video_row.data:
            raise Exception(f"Video row not found: {video_id}")
        v = video_row.data
        owner_id_holder["owner_id"] = v.get("owner_id")

        results_storage_path = v.get("results_storage_path")
        if not results_storage_path:
            raise Exception("results_storage_path is null — Phase 1 must complete first")

        manual_court_keypoints = v.get("manual_court_keypoints")
        if not manual_court_keypoints:
            raise Exception("manual_court_keypoints is null — court setup required for Phase 2")

        storage_path = v.get("storage_path")
        if not storage_path:
            raise Exception("storage_path is null — source video reference missing")

        # 4. Download Phase 1 results JSON.
        await send_log("Loading Phase 1 results...", "info", "processing")
        phase1_blob = await asyncio.to_thread(
            lambda: sb.storage.from_("results").download(results_storage_path)
        )
        if not phase1_blob:
            raise Exception(f"Phase 1 results not found at {results_storage_path}")
        phase1_results = json.loads(phase1_blob)

        rallies = phase1_results.get("rallies", [])
        shuttle_positions = phase1_results.get("shuttle_positions", {})
        fps = float(phase1_results.get("fps", 30.0))
        total_frames = int(phase1_results.get("total_frames", 0))
        video_metadata = phase1_results.get("video_metadata", {})

        # shuttle_positions keys may have come back as strings after JSON
        # round-trip; the YOLO loop indexes by int frame numbers.
        if shuttle_positions and isinstance(next(iter(shuttle_positions)), str):
            shuttle_positions = {int(k): v for k, v in shuttle_positions.items()}

        await send_log(
            f"Phase 1 results loaded: {len(rallies)} rallies, fps={fps:.1f}, "
            f"total_frames={total_frames}",
            "success", "processing",
        )

        # 5. Mint a signed URL for the source video and download to /cache.
        await send_log("Downloading source video...", "info", "processing")
        signed = await asyncio.to_thread(
            lambda: sb.storage.from_("videos").create_signed_url(storage_path, 3600)
        )
        video_url = signed.get("signedURL") if isinstance(signed, dict) else None
        if not video_url:
            # supabase-py occasionally returns `signedURL` vs `signed_url` —
            # accept either.
            video_url = signed.get("signed_url") if isinstance(signed, dict) else None
        if not video_url:
            raise Exception(f"Failed to mint signed URL for storage_path={storage_path}")

        video_path = await _download_video_to_cache(video_id, video_url, send_log)
        file_size_mb = video_path.stat().st_size / (1024 * 1024)
        await send_log(
            f"Video downloaded: {file_size_mb:.1f} MB",
            "success", "processing",
        )

        # Probe video dimensions (cheap; needed for the YOLO loop helper).
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise Exception("Failed to open video file for dimension probe")
        probe_fps = cap.get(cv2.CAP_PROP_FPS)
        probe_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        # Prefer Phase 1's fps/total_frames (authoritative) but fall back to
        # the probe if Phase 1 was missing them. The probe can ALSO return 0 on
        # the same containers Phase 1 struggled with, so normalize rather than
        # trusting it: the Phase 2 speed loop divides by fps.
        if not fps or fps <= 0:
            fps = probe_fps
        fps, fps_substituted = normalize_fps(fps)
        if fps_substituted:
            await send_log(
                f"No valid frame rate from Phase 1 results or the video probe "
                f"({probe_fps!r}); assuming {fps:.0f}fps for analytics.",
                "warning", "processing",
            )
        if not total_frames or total_frames <= 0:
            total_frames = probe_total

        await send_status_update("processing_phase2", 0, 0, total_frames)

        # 6. Keep the detector signal separate from the measured replay.
        #    The web app computes shot gaps from this exact skeleton stream.
        clip_track = shuttle_positions
        if phase1_results.get("shuttle_tracking") and "clip_shuttles" in phase1_results:
            clip_track = {int(i): p for i, p in phase1_results["clip_shuttles"].items()}
        tracknet_available = bool(clip_track)
        skeleton_frames, tracking_state = await _run_full_yolo_loop(
            video_path=video_path,
            total_frames=total_frames,
            fps=fps,
            width=width,
            height=height,
            video_id=video_id,
            manual_court_keypoints=manual_court_keypoints,
            tracknet_positions=clip_track,
            tracknet_available=tracknet_available,
            send_log=send_log,
            send_status_update=send_status_update,
        )

        # 7. Analytics aggregation.
        analytics_dict = await _compute_analytics(
            skeleton_frames=skeleton_frames,
            manual_court_keypoints=manual_court_keypoints,
            shuttle_positions=shuttle_positions,
            tracking_state=tracking_state,
            fps=fps,
            total_frames=total_frames,
            width=width,
            height=height,
            send_log=send_log,
        )

        # 8. Merge into the final payload.
        #    Spread analytics_dict at the top level so the frontend sees the
        #    legacy `results_data` shape (players, processed_frames,
        #    video_width/height, shuttle, court_detection,
        #    player_zone_analytics) alongside Phase 1's slim keys.
        duration = float(video_metadata.get("duration_seconds", total_frames / fps if fps > 0 else 0))
        # `skeleton_data` is the legacy key consumed by ResultsDashboard /
        # useAdvancedAnalytics; `skeleton_frames` mirrors it so the
        # backend verification script (verify_phase2.py) and any new
        # consumer that uses the Phase-2 name both see the data without
        # duplicating it across two list copies (assignment is a reference).
        # `analytics` exposes a nested copy of the Phase-2-only fields so
        # consumers don't have to re-derive them from the spread keys.
        merged_results: Dict[str, Any] = {
            "phase": "completed",
            "video_id": video_id,
            "duration": duration,
            "fps": fps,
            "total_frames": total_frames,
            "rallies": rallies,
            "shuttle_positions": shuttle_positions,
            "video_metadata": video_metadata,
            "pipeline_variant": phase1_results.get("pipeline_variant", "legacy"),
            "skeleton_data": skeleton_frames,
            "skeleton_frames": skeleton_frames,
            "analytics": analytics_dict,
            **analytics_dict,  # players, processed_frames, video_width/height, shuttle, court_detection, player_zone_analytics
        }

        if phase1_results.get("shuttle_tracking"):
            merged_results["shuttle_tracking"] = phase1_results["shuttle_tracking"]
            if "clip_shuttles" in phase1_results:
                # Retain the original input for an analytics retry.
                merged_results["clip_shuttles"] = phase1_results["clip_shuttles"]

        # 9. Upload merged JSON back to the same storage path.
        await send_log("Serializing merged results to JSON...", "info", "processing")
        serialize_start = time.time()
        results_json = json.dumps(merged_results).encode("utf-8")
        serialize_time = time.time() - serialize_start
        results_mb = len(results_json) / (1024 * 1024)
        mem_mb = get_memory_mb()
        await send_log(
            f"Uploading merged results ({results_mb:.2f} MB, "
            f"serialized in {serialize_time:.2f}s, RAM: {mem_mb:.0f} MB)...",
            "info", "processing",
        )

        # Player-identity thumbnails — best-effort. Cosmetic UI feature
        # consumed by PlayerIdentityPanel.vue; never block the main
        # analysis/results write on this. Must run BEFORE `del skeleton_frames`
        # so we still have the in-memory frame list to pick a representative
        # frame from. Matches the legacy monolithic-worker behavior that was
        # dropped in Task 4 and never re-added in Task 5.
        try:
            chosen_frame = _pick_best_two_player_frame(
                skeleton_frames,
                video_height=int(height),
                max_search_seconds=10.0,
                fps=fps,
            )
            if chosen_frame is None:
                await send_log(
                    "No qualifying 2-player frame for player thumbnails; skipping",
                    "info", "processing",
                )
            else:
                thumbs = _capture_player_thumbnails(
                    video_path,
                    frame_number=int(chosen_frame["frame"]),
                    players=chosen_frame["players"][:2],
                )
                if thumbs is None:
                    await send_log(
                        "Player thumbnail capture failed; skipping",
                        "warning", "processing",
                    )
                else:
                    owner_id = owner_id_holder["owner_id"]

                    def _upload_thumb(player_idx: int, jpeg_bytes: bytes) -> str:
                        path = f"{owner_id}/{video_id}/player_{player_idx}.jpg"
                        sb.storage.from_("thumbnails").upload(
                            path=path,
                            file=jpeg_bytes,
                            file_options={"content-type": "image/jpeg", "upsert": "true"},
                        )
                        return path

                    p0_path = await asyncio.to_thread(_upload_thumb, 0, thumbs[0])
                    p1_path = await asyncio.to_thread(_upload_thumb, 1, thumbs[1])

                    # Merge thumbnail paths into existing player_labels
                    # (preserve any user-set names/swaps already on the row).
                    def _merge_labels():
                        existing = (
                            sb.table("videos")
                            .select("player_labels")
                            .eq("id", video_id)
                            .single()
                            .execute()
                        )
                        labels = (existing.data.get("player_labels") if existing.data else None) or {}
                        labels["player_0_thumbnail_path"] = p0_path
                        labels["player_1_thumbnail_path"] = p1_path
                        sb.table("videos").update({"player_labels": labels}).eq("id", video_id).execute()

                    await asyncio.to_thread(_merge_labels)
                    await send_log("Player thumbnails uploaded", "success", "processing")
        except Exception as thumb_err:
            print(f"[MODAL] [phase2] Player thumbnail capture error: {thumb_err}")
            await send_log(
                f"Player thumbnail capture error (non-fatal): {thumb_err}",
                "warning", "processing",
            )

        # Re-cut rally clips from the CLIENT separation: the shot-gap
        # detector on the full skeleton stream with strict browser parity
        # (require_players=True). This is byte-for-byte the rally set the
        # web app's client timeline computes in-browser, so after Phase 2
        # the clips/thumbnails shown on web and mobile match it exactly.
        # Phase 1's provisional clips (detection-only data, no player gate)
        # are overwritten in place; extras beyond the new count are removed.
        try:
            sys.path.insert(0, "/root")
            from rally_detection_shot_gap import detect_rallies_from_shots
            client_rallies = detect_rallies_from_shots(skeleton_frames, fps)
            if client_rallies:
                await send_log(
                    f"Re-cutting clips from client rally separation: "
                    f"{len(client_rallies)} rallies",
                    "info", "processing",
                )
                await asyncio.to_thread(
                    cut_and_upload_rally_clips,
                    str(video_path),
                    client_rallies,
                    video_id,
                    owner_id_holder["owner_id"],
                )
                removed = await asyncio.to_thread(
                    delete_stale_rally_clips, video_id, len(client_rallies)
                )
                await send_log(
                    f"Rally clips updated to client separation: "
                    f"{len(client_rallies)} clips"
                    + (f" ({removed} stale removed)" if removed else ""),
                    "success", "processing",
                )
            else:
                await send_log(
                    "Client rally separation found no rallies; keeping Phase 1 clips",
                    "info", "processing",
                )
        except Exception as recut_err:
            print(f"[MODAL] [phase2] Client-separation clip re-cut failed: {recut_err}")
            await send_log(
                f"Clip re-cut failed (keeping Phase 1 clips): {recut_err}",
                "warning", "processing",
            )

        # The pose artifact: the same frames the merged JSON carries, in the
        # format the phones read. Written before `del skeleton_frames` because
        # it is projected from them, and non-fatal because a video with clips
        # and no heatmap is a worse result than a video with neither.
        poses_path = None
        poses_frame_count = 0
        # Pre-bound so the `finally` below can always `del` them, even when
        # the projection itself raises before either name is assigned a real
        # value - an unconditional `del` on a name that was never bound would
        # raise NameError inside `finally` and mask the original exception.
        pose_frames = None
        pose_blob = None
        # A failed or older handoff must not disable player analytics or
        # mutate the shot signal. Retain version metadata for a Phase 2 retry.
        replay_shuttles = phase1_results.get("replay_shuttles")
        replay_boxes = tracking_state.get("replay_boxes", {})
        content_times = None
        model_version = f"cloud:{POSE_MODEL_NAME}:{WORKER_REVISION}"
        if phase1_results.get("shuttle_tracking"):
            try:
                from shuttle_tracking import VERSION, restore_track, replay_sources
                selected_track = restore_track(phase1_results, skeleton_frames, width, height)
                if selected_track is not None:
                    replay_shuttles, replay_boxes = replay_sources(selected_track, replay_boxes, width, height)
                    model_version += f":{VERSION}"
                    content_times = phase1_results.get("content_times")
            except Exception as exc:
                await send_log(f"Using original replay observations: {exc}", "warning", "model")
        try:
            pose_header, pose_frames, pose_camera = raw_inference_from_skeleton_frames(
                skeleton_frames,
                fps=fps,
                total_frames=total_frames,
                video_width=width,
                video_height=height,
                model_version=model_version,
                camera=tracking_state.get("camera_motion"),
                replay_shuttles=replay_shuttles,
                replay_boxes=replay_boxes,
            )
            pose_blob = encode_raw_inference(
                pose_header, pose_frames, camera=pose_camera, content_times=content_times,
            )
            poses_frame_count = len(pose_frames)
            pose_blob_mb = len(pose_blob) / (1024 * 1024)
            pose_candidate = f"{owner_id_holder['owner_id']}/{video_id}/{POSES_ARTIFACT_NAME}"
            await asyncio.to_thread(
                lambda: supabase_client()
                .storage
                .from_("results")
                .upload(
                    path=pose_candidate,
                    file=pose_blob,
                    file_options={
                        "content-type": "application/octet-stream",
                        "upsert": "true",
                    },
                )
            )
            poses_path = pose_candidate
            await send_log(
                f"Pose artifact uploaded: {poses_frame_count} frames, "
                f"{pose_blob_mb:.1f} MB",
                "success", "processing",
            )
        except Exception as pose_err:
            print(f"[MODAL] [phase2] Pose artifact upload failed: {pose_err}")
            await send_log(
                f"Pose artifact upload failed (non-fatal): {pose_err}",
                "warning", "processing",
            )
        finally:
            # Both are potentially hundreds of MB on a 30-minute match -
            # `pose_frames` is a list of dataclass objects with Python's
            # per-object overhead, plausibly larger in memory than the
            # encoded `pose_blob` itself. Freed here rather than only on the
            # success path, so a transient upload failure doesn't leave both
            # alive alongside `skeleton_frames` and `merged_results` for the
            # rest of Phase 2.
            del pose_frames
            del pose_blob

        # Free large in-memory structures before the upload.
        del skeleton_frames
        del merged_results

        await asyncio.to_thread(
            lambda: supabase_client()
            .storage
            .from_("results")
            .upload(
                path=results_storage_path,
                file=results_json,
                file_options={
                    "content-type": "application/json",
                    "upsert": "true",
                },
            )
        )
        print(f"[MODAL] [phase2] Results uploaded to storage: {results_storage_path}")

        # Update results_meta with completed-phase fields.
        results_meta = {
            "phase": "completed",
            "duration": duration,
            "fps": fps,
            "total_frames": total_frames,
            "processed_frames": tracking_state.get("processed_count", 0),
            "player_count": 2,
            "has_court_detection": False,
            "has_rally_detection": len(rallies) > 0,
            "rally_count": len(rallies),
            "poses_artifact_path": poses_path,
            "poses_frame_count": poses_frame_count,
            "poses_codec_version": VERSION_RAW_INFERENCE,
        }
        await asyncio.to_thread(
            lambda: supabase_client()
            .table("videos")
            .update({"results_meta": results_meta})
            .eq("id", video_id)
            .execute()
        )

        # 10. Flip status to 'completed'.
        total_time = time.time() - pipeline_start
        await send_log(
            f"Phase 2 complete! Total: {total_time:.1f}s ({total_time/60:.1f} min)",
            "success", "processing",
        )
        await send_status_update(
            "completed",
            # PERCENT, not a fraction — see the note on the phase1_complete
            # call. `videos.progress` is 0-100 on every other write.
            progress=100.0,
            current_frame=total_frames,
            total_frames=total_frames,
        )

        # Cleanup cache artifacts.
        for artifact in Path("/cache").glob(f"{video_id}*"):
            artifact.unlink(missing_ok=True)
        try:
            vol.commit()
        except Exception:
            pass

        print(f"[MODAL] [phase2] Phase 2 complete for video: {video_id} in {total_time:.1f}s")

        return {
            "status": "completed",
            "video_id": video_id,
            "total_frames": total_frames,
            "processed_frames": tracking_state.get("processed_count", 0),
        }

    except Exception as e:
        import traceback
        error_msg = str(e)
        tb = traceback.format_exc()
        elapsed = time.time() - pipeline_start if 'pipeline_start' in locals() else 0
        print(f"[MODAL] [phase2] Error processing video {video_id} after {elapsed:.1f}s: {error_msg}")
        print(f"[MODAL] [phase2] Traceback:\n{tb}")

        await send_status_update("failed_phase2", error=error_msg)
        await send_log(
            f"Phase 2 failed after {elapsed:.1f}s: {error_msg}",
            "error", "processing",
        )

        # Sweep cache artifacts so a retry starts from scratch.
        for artifact in Path("/cache").glob(f"{video_id}*"):
            artifact.unlink(missing_ok=True)
        try:
            vol.commit()
        except Exception:
            pass

        return {
            "status": "failed_phase2",
            "video_id": video_id,
            "error": error_msg,
        }


if __name__ == "__main__":
    # Local testing
    print("Modal app ready for deployment")
    print("Deploy with: modal deploy backend/modal_supabase_processor.py")
