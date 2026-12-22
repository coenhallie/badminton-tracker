"""
TrackNetV3 Inference Pipeline

Handles the complete inference pipeline:
1. Frame extraction and preprocessing
2. Median background computation
3. Batch inference through TrackNet
4. Heatmap → coordinate conversion
5. Trajectory inpainting via InpaintNet
"""

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from .model import TrackNet, InpaintNet
from .repeats import Repeats, frame_change, small_grey

# TrackNetV3 constants (from original repo)
WIDTH = 512
HEIGHT = 288
SIGMA = 2.5
# Every frame is seen by up to four windows, each with different motion around it.
WINDOW_STRIDE = 2


class TrackNetInference:
    """
    Complete TrackNetV3 inference pipeline for shuttlecock tracking.

    Usage:
        tracker = TrackNetInference(device="cuda")
        tracker.load_weights("ckpts/TrackNet_best.pt", "ckpts/InpaintNet_best.pt")
        positions = tracker.track_video("/path/to/video.mp4")
        # positions: dict of {frame_number: {"x": float, "y": float, "visible": bool}}
    """

    def __init__(self, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.tracknet: Optional[TrackNet] = None
        self.inpaintnet: Optional[InpaintNet] = None
        self.seq_len = 8
        self.bg_mode = "concat"
        # Half-precision is enabled on CUDA for Tensor Core acceleration
        # (~2x over fp32 on A10G/L4/A100). CPU stays fp32.
        self.use_half = self.device.type == "cuda"

    def load_weights(
        self,
        tracknet_path: str,
        inpaintnet_path: Optional[str] = None,
    ):
        """
        Load TrackNet and optionally InpaintNet weights.

        The checkpoint format (from original TrackNetV3 repo):
        - ckpt["model"]: state dict
        - ckpt["param_dict"]: config with seq_len, bg_mode, etc.
        """
        # Load TrackNet checkpoint
        ckpt = torch.load(tracknet_path, map_location=self.device, weights_only=False)

        # Extract config from param_dict (TrackNetV3 checkpoint format)
        param_dict = ckpt.get("param_dict", {})
        self.seq_len = param_dict.get("seq_len", 8)
        self.bg_mode = param_dict.get("bg_mode", "concat")

        # Compute input channels based on config
        in_dim = self._compute_in_dim()
        # Output dim = seq_len (one heatmap per input frame)
        out_dim = self.seq_len

        self.tracknet = TrackNet(in_dim=in_dim, out_dim=out_dim)
        self.tracknet.load_state_dict(ckpt["model"])
        self.tracknet.to(self.device)
        if self.use_half:
            self.tracknet.half()
        self.tracknet.eval()

        print(f"[TrackNet] Loaded: seq_len={self.seq_len}, bg_mode='{self.bg_mode}', "
              f"in_dim={in_dim}, out_dim={out_dim}, device={self.device}, "
              f"dtype={'fp16' if self.use_half else 'fp32'}")

        # Load InpaintNet if provided
        if inpaintnet_path:
            inpaint_ckpt = torch.load(inpaintnet_path, map_location=self.device, weights_only=False)
            self.inpaintnet = InpaintNet()
            self.inpaintnet.load_state_dict(inpaint_ckpt["model"])
            self.inpaintnet.to(self.device)
            if self.use_half:
                self.inpaintnet.half()
            self.inpaintnet.eval()
            print("[TrackNet] InpaintNet loaded")

    def _compute_in_dim(self) -> int:
        """Compute input channel dimension based on config."""
        if self.bg_mode == "concat":
            return (self.seq_len + 1) * 3  # extra frame for background
        elif self.bg_mode == "subtract":
            return self.seq_len
        elif self.bg_mode == "subtract_concat":
            return self.seq_len * 4
        else:
            return self.seq_len * 3

    def track_video(
        self,
        video_path: str,
        batch_size: int = 16,
        max_bg_samples: int = 300,
        progress_callback=None,
        log_callback=None,
        heatmap_callback=None,
        repeats_callback=None,
    ) -> Dict[int, Dict]:
        """
        Run full TrackNetV3 pipeline on a video.

        Uses streaming frame extraction to avoid loading the entire video
        into memory at once — critical for large/long videos that would
        otherwise OOM on GPU workers.

        Args:
            video_path: Path to the video file.
            batch_size: Inference batch size.
            max_bg_samples: Max frames to sample for median background.
            progress_callback: Optional callable(progress_pct) for batch progress.
            log_callback: Optional callable(message) for step-level logging.
            heatmap_callback: Optional (zero-based index, unfilled heatmap) consumer.
                The consumer must not retain or mutate it. Called in order, once for
                every frame that is not a repeat of its predecessor.
            repeats_callback: Optional consumer of the `Repeats` found in the video,
                called once before the first heatmap.

        Returns:
            Dict mapping frame_number → {"x": float, "y": float, "visible": bool}
            Coordinates are in original video pixel space.
        """
        if self.tracknet is None:
            raise RuntimeError("Call load_weights() before track_video()")

        def log(msg: str):
            print(msg)
            if log_callback:
                try:
                    log_callback(msg)
                except Exception:
                    pass

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        # Scale factors for mapping back to original resolution
        w_scale = orig_w / WIDTH
        h_scale = orig_h / HEIGHT

        # Step 1: One pass for the background and the repeated frames
        log(f"[TrackNet] Step 1/3: Scanning background and repeated frames ({max_bg_samples} samples)...")
        bg_frame, repeats = self._scan(video_path, total_frames, max_bg_samples)
        repeated = int(repeats.mask.sum())
        log(f"[TrackNet] Step 1/3: Scan complete ({repeated}/{len(repeats.mask)} repeated frames)")
        if repeats_callback is not None:
            repeats_callback(repeats)

        # Step 2: Stream frames through TrackNet (no bulk memory allocation)
        log(f"[TrackNet] Step 2/3: Streaming GPU inference ({total_frames} frames)...")
        raw_coords = self._run_tracknet_streaming(
            video_path, bg_frame, total_frames, batch_size, progress_callback,
            log_callback=log, heatmap_callback=heatmap_callback, repeats=repeats,
        )

        del bg_frame

        # Only direct heatmap observations may constrain a physical flight.
        measured = {i for i, point in raw_coords.items() if point["visible"]}
        # Step 3: Run InpaintNet for gap filling
        if self.inpaintnet is not None:
            log("[TrackNet] Step 3/3: Running trajectory inpainting...")
            raw_coords = self._run_inpaintnet(raw_coords, total_frames, log_callback=log)

        # Scale coordinates back to original resolution
        positions = {}
        for frame_num, coord in raw_coords.items():
            if coord["visible"]:
                positions[frame_num] = {
                    "x": coord["x"] * w_scale,
                    "y": coord["y"] * h_scale,
                    "measured": frame_num in measured,
                    "visible": True,
                }
            else:
                positions[frame_num] = {"x": 0.0, "y": 0.0, "visible": False}

        visible_count = sum(1 for p in positions.values() if p["visible"])
        log(f"[TrackNet] Complete: shuttle detected in {visible_count}/{len(positions)} frames "
            f"({100*visible_count/max(len(positions),1):.1f}%)")

        return positions

    def _scan(self, video_path: str, total_frames: int, max_samples: int) -> Tuple[np.ndarray, Repeats]:
        """Median background and repeated frames, from one sequential decode.

        Seeking is neither cheaper for the usual few hundred samples nor exact
        on variable-frame-rate recordings.
        """
        wanted = set(np.linspace(0, total_frames - 1, min(total_frames, max_samples), dtype=int).tolist())
        cap = cv2.VideoCapture(video_path)
        sampled, changes = [], []
        last = None
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            grey = small_grey(frame)
            changes.append(0 if last is None else frame_change(last, grey))
            if len(changes) - 1 in wanted:
                sampled.append(self._to_input(frame))
            last = grey
        cap.release()

        repeats = Repeats.find(changes)
        if not sampled:
            return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8), repeats
        stacked = np.stack(sampled, axis=0)  # (N, H, W, 3)
        return np.median(stacked, axis=0).astype(np.uint8), repeats

    @staticmethod
    def _to_input(frame: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(cv2.resize(frame, (WIDTH, HEIGHT)), cv2.COLOR_BGR2RGB)

    def _run_tracknet_streaming(
        self,
        video_path: str,
        bg_frame: np.ndarray,
        total_frames: int,
        batch_size: int,
        progress_callback=None,
        log_callback=None,
        heatmap_callback=None,
        repeats: Optional[Repeats] = None,
    ) -> Dict[int, Dict]:
        """
        Run overlapping windows over the distinct frames of the video.

        A frame keeps the strongest response any window gave. An average dilutes
        a shuttle that only one window makes out, against a lamp or a banner, and
        lost more of them on phone footage than separate windows did.

        Only `heatmap_callback` gets that. The returned positions, which cut the
        rally clips, stay those of separate windows: more detections between
        rallies made the shot-gap detector merge and miss some.

        Holds one batch of windows at a time, so memory does not grow with the
        length of the video. A repeated frame takes its predecessor's position.
        """
        seq = self.seq_len
        repeated = repeats.mask if repeats is not None else np.zeros(total_frames, bool)
        real = np.flatnonzero(~repeated)
        count = len(real)
        starts = list(range(0, max(count - seq, 0) + 1, WINDOW_STRIDE))
        if starts[-1] + seq < count:
            starts.append(count - seq)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        source = -1

        def read(wanted: int) -> torch.Tensor:
            nonlocal source
            while True:
                ret, frame = cap.read()
                if not ret:
                    raise RuntimeError(f"Video ended at frame {source + 1}, expected {wanted}")
                source += 1
                if source == wanted:
                    tensor = self._frame_to_tensor(self._to_input(frame)).to(self.device)
                    return tensor.half() if self.use_half else tensor

        background = self._frame_to_tensor(bg_frame).to(self.device)
        if self.use_half:
            background = background.half()
        frames: Dict[int, torch.Tensor] = {}
        best: Dict[int, torch.Tensor] = {}
        separate: Dict[int, torch.Tensor] = {}
        tail = count - count % seq  # frames only the last window completes
        coords: Dict[int, Dict] = {}
        loaded = emitted = 0
        total_batches = math.ceil(len(starts) / batch_size)
        log_interval = max(1, total_batches // 10)

        for batch in range(total_batches if count else 0):
            windows = starts[batch * batch_size:(batch + 1) * batch_size]
            while loaded < min(windows[-1] + seq, count):
                frames[loaded] = read(int(real[loaded]))
                loaded += 1
            inputs = []
            for start in windows:
                # Only a video shorter than one window needs padding.
                parts = [frames[min(start + j, count - 1)] for j in range(seq)]
                if self.bg_mode == "concat":
                    parts.insert(0, background)
                inputs.append(torch.cat(parts, dim=0))
            with torch.no_grad():
                heatmaps = self.tracknet(torch.stack(inputs)).float()
            for k, start in enumerate(windows):
                for j in range(min(seq, count - start)):
                    known = best.get(start + j)
                    heat = heatmaps[k, j]
                    best[start + j] = heat if known is None else torch.maximum(known, heat)
                    if start % seq == 0 or start + j >= tail:
                        separate[start + j] = heat

            # Later windows start at the next batch: everything before that is final.
            done = starts[(batch + 1) * batch_size] if batch + 1 < total_batches else count
            if done > emitted:
                ready = torch.stack([best[i] for i in range(emitted, done)]).cpu().numpy()
                alone = torch.stack([separate[i] for i in range(emitted, done)]).cpu().numpy()
                for i, heat, single in zip(range(emitted, done), ready, alone):
                    coords[int(real[i])] = self._heatmap_to_coord(single)
                    if heatmap_callback is not None:
                        heatmap_callback(int(real[i]), heat)
                    del best[i], separate[i], frames[i]
                emitted = done

            pct = (batch + 1) / total_batches * 100
            if progress_callback and total_batches > 1:
                try:
                    progress_callback(pct)
                except Exception:
                    pass
            if log_callback and ((batch + 1) % log_interval == 0 or batch + 1 == total_batches):
                log_callback(f"[TrackNet] Step 2/3: Batch {batch + 1}/{total_batches} - "
                             f"{emitted}/{count} distinct frames ({pct:.0f}%)")
        cap.release()

        for i in np.flatnonzero(repeated):
            coords[int(i)] = dict(coords[int(i) - 1])
        for i in range(total_frames):
            coords.setdefault(i, {"x": 0.0, "y": 0.0, "visible": False})
        return coords

    def _run_inpaintnet(
        self, coords: Dict[int, Dict], total_frames: int, log_callback=None,
    ) -> Dict[int, Dict]:
        """
        Use InpaintNet to fill gaps in the trajectory.

        Processes the full trajectory in chunks, inpainting missing positions.
        """
        if self.inpaintnet is None:
            return coords

        # Build coordinate arrays
        xs = np.zeros(total_frames, dtype=np.float32)
        ys = np.zeros(total_frames, dtype=np.float32)
        vis = np.zeros(total_frames, dtype=np.float32)

        for i in range(total_frames):
            c = coords.get(i, {"x": 0, "y": 0, "visible": False})
            if c["visible"]:
                xs[i] = c["x"] / WIDTH   # normalize to 0-1
                ys[i] = c["y"] / HEIGHT
                vis[i] = 1.0

        # Only inpaint if we have some detections but also some gaps
        visible_count = int(vis.sum())
        if visible_count < 10 or visible_count >= total_frames * 0.99:
            return coords

        # Process in overlapping chunks to handle long videos
        chunk_size = 256
        stride = chunk_size // 2
        total_chunks = max(1, math.ceil(total_frames / stride))
        log_interval = max(1, total_chunks // 5)
        chunk_count = 0

        inpainted_xs = xs.copy()
        inpainted_ys = ys.copy()
        inpainted_vis = vis.copy()

        for start in range(0, total_frames, stride):
            end = min(start + chunk_size, total_frames)
            if end - start < 16:
                break

            chunk_x = xs[start:end]
            chunk_y = ys[start:end]
            chunk_v = vis[start:end]

            chunk_count += 1

            # Skip chunks that are entirely visible or entirely invisible
            chunk_vis_count = int(chunk_v.sum())
            if chunk_vis_count == 0 or chunk_vis_count == len(chunk_v):
                continue

            if log_callback and (chunk_count % log_interval == 0 or chunk_count == total_chunks):
                pct = min(100, chunk_count / total_chunks * 100)
                try:
                    log_callback(f"[TrackNet] Step 3/3: Inpainting chunk {chunk_count}/{total_chunks} ({pct:.0f}%)")
                except Exception:
                    pass

            # Pad to power of 8 for the 3-level U-Net pooling
            pad_len = ((len(chunk_x) + 7) // 8) * 8
            padded_x = np.zeros(pad_len, dtype=np.float32)
            padded_y = np.zeros(pad_len, dtype=np.float32)
            padded_v = np.zeros(pad_len, dtype=np.float32)
            padded_x[:len(chunk_x)] = chunk_x
            padded_y[:len(chunk_y)] = chunk_y
            padded_v[:len(chunk_v)] = chunk_v

            # Build input tensor: (1, 3, L) — [x, y, visibility]
            inp = np.stack([padded_x, padded_y, padded_v], axis=0)  # (3, L)
            inp_tensor = torch.from_numpy(inp).unsqueeze(0).to(self.device)
            if self.use_half:
                inp_tensor = inp_tensor.half()

            with torch.no_grad():
                out = self.inpaintnet(inp_tensor)  # (1, 2, L)

            out_np = out.float().cpu().numpy()[0]  # (2, L)
            pred_x = out_np[0, :len(chunk_x)]
            pred_y = out_np[1, :len(chunk_y)]

            for i in range(len(chunk_x)):
                frame_idx = start + i
                if vis[frame_idx] == 0 and pred_x[i] > 0.01 and pred_y[i] > 0.01:
                    if 0 < pred_x[i] < 1 and 0 < pred_y[i] < 1:
                        max_gap_dist = 0.15
                        is_continuous = True

                        for back in range(frame_idx - 1, max(0, frame_idx - 5) - 1, -1):
                            if inpainted_vis[back] > 0:
                                dx = abs(pred_x[i] - inpainted_xs[back])
                                dy = abs(pred_y[i] - inpainted_ys[back])
                                gap_frames = frame_idx - back
                                if dx > max_gap_dist * gap_frames or dy > max_gap_dist * gap_frames:
                                    is_continuous = False
                                break

                        if is_continuous:
                            for fwd in range(frame_idx + 1, min(total_frames, frame_idx + 5)):
                                if vis[fwd] > 0:
                                    dx = abs(pred_x[i] - xs[fwd])
                                    dy = abs(pred_y[i] - ys[fwd])
                                    gap_frames = fwd - frame_idx
                                    if dx > max_gap_dist * gap_frames or dy > max_gap_dist * gap_frames:
                                        is_continuous = False
                                    break

                        if is_continuous:
                            inpainted_xs[frame_idx] = pred_x[i]
                            inpainted_ys[frame_idx] = pred_y[i]
                            inpainted_vis[frame_idx] = 1.0

        # Build updated coords
        result = {}
        for i in range(total_frames):
            if inpainted_vis[i] > 0:
                result[i] = {
                    "x": float(inpainted_xs[i] * WIDTH),
                    "y": float(inpainted_ys[i] * HEIGHT),
                    "visible": True,
                }
            else:
                result[i] = {"x": 0.0, "y": 0.0, "visible": False}

        inpainted_count = int(inpainted_vis.sum()) - visible_count
        if inpainted_count > 0:
            print(f"[TrackNet] InpaintNet filled {inpainted_count} gap frames")

        return result

    @staticmethod
    def _frame_to_tensor(frame: np.ndarray) -> torch.Tensor:
        """Convert HWC uint8 RGB frame to CHW float32 tensor normalized to [0,1]."""
        return torch.from_numpy(frame.astype(np.float32) / 255.0).permute(2, 0, 1)

    @staticmethod
    def _heatmap_to_coord(heatmap: np.ndarray, threshold: float = 0.5,
                          max_area: int = 100) -> Dict:
        binary = (heatmap > threshold).astype(np.uint8)

        if binary.sum() == 0:
            return {"x": 0.0, "y": 0.0, "visible": False}

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)

        if num_labels <= 1:
            return {"x": 0.0, "y": 0.0, "visible": False}

        best_label = -1
        best_area = 0
        for label in range(1, num_labels):
            area = stats[label, cv2.CC_STAT_AREA]
            if area > max_area:
                continue
            if area > best_area:
                best_area = area
                best_label = label

        if best_label < 0:
            return {"x": 0.0, "y": 0.0, "visible": False}

        mask = (labels == best_label)
        ys_idx, xs_idx = np.where(mask)
        weights = heatmap[ys_idx, xs_idx]
        total_weight = weights.sum()
        if total_weight > 0:
            cx = float(np.sum(xs_idx * weights) / total_weight)
            cy = float(np.sum(ys_idx * weights) / total_weight)
        else:
            cx = float(centroids[best_label][0])
            cy = float(centroids[best_label][1])

        return {"x": cx, "y": cy, "visible": True}
