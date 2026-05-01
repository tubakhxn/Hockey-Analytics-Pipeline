#!/usr/bin/env python3

import argparse
import os
import sys
import time

import cv2
import numpy as np
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Hockey Analytics Pipeline")
    parser.add_argument("input", help="Path to input MP4 video")
    parser.add_argument("--output", default="outputs/annotated.mp4",
                        help="Output video path")
    parser.add_argument("--conf", type=float, default=0.35,
                        help="YOLO detection confidence threshold")
    parser.add_argument("--skip", type=int, default=1,
                        help="Process every N-th frame (1=all, 2=every other, etc.)")
    parser.add_argument("--no-ocr", action="store_true",
                        help="Disable jersey number OCR (faster)")
    parser.add_argument("--device", default=None,
                        help="Torch device: 'cpu', 'cuda', 'mps' (auto-detect if not set)")
    return parser.parse_args()


def detect_device(requested=None):
    import torch
    if requested:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_yolo(device):
    from ultralytics import YOLO
    print(f"[YOLO] Loading YOLOv8n on device: {device}")
    model = YOLO("yolov8n.pt")  # auto-downloads on first run
    return model


def run_pipeline(args):
    # ── Imports ────────────────────────────────────────────────────────────
    from tracker import ByteTracker
    from team_classifier import TeamClassifier, extract_jersey_color
    from jersey_ocr import JerseyOCR
    from rink_mapper import RinkMapper
    from visualizer import (draw_player_box, draw_trajectory,
                            draw_minimap, draw_hud)

    device = detect_device(args.device)
    print(f"[Pipeline] Device: {device}")

    # ── Load model ─────────────────────────────────────────────────────────
    model = load_yolo(device)

    # ── Open video ─────────────────────────────────────────────────────────
    if not os.path.isfile(args.input):
        print(f"[ERROR] Input file not found: {args.input}")
        sys.exit(1)

    cap = cv2.VideoCapture(args.input)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[Video] {fw}x{fh} @ {fps:.1f}fps  |  {total_frames} frames")

    # ── Output writer ──────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_fps = fps / max(1, args.skip)
    writer = cv2.VideoWriter(args.output, fourcc, out_fps, (fw, fh))

    # ── Components ─────────────────────────────────────────────────────────
    tracker = ByteTracker(max_age=30, min_hits=3, iou_threshold=0.3)
    team_clf = TeamClassifier(n_teams=2)
    jersey_ocr = JerseyOCR() if not args.no_ocr else None
    rink_mapper = RinkMapper(fw, fh)

    # ── Main loop ──────────────────────────────────────────────────────────
    frame_idx = 0
    classify_interval = 10   # Re-run team clustering every N frames
    pbar = tqdm(total=total_frames, desc="Processing", unit="fr", ncols=80)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        pbar.update(1)
        if frame_idx % args.skip != 0:
            frame_idx += 1
            continue

        # ── Detection ──────────────────────────────────────────────────────
        results = model(
            frame,
            conf=args.conf,
            classes=[0],       # class 0 = person
            device=device,
            verbose=False,
        )

        detections = []
        if results and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                x1, y1, x2, y2 = xyxy
                # Filter tiny boxes (likely not players)
                if (x2 - x1) > 15 and (y2 - y1) > 20:
                    detections.append([x1, y1, x2, y2, conf])

        # ── Tracking ───────────────────────────────────────────────────────
        active_tracks = tracker.update(detections)

        # ── Color extraction & team classification ─────────────────────────
        for track in active_tracks:
            bbox = track.get_bbox()
            color = extract_jersey_color(frame, bbox)
            team_clf.update_color_history(track.id, color)

        if frame_idx % classify_interval == 0 and active_tracks:
            team_clf.fit_and_assign()

        # Update track metadata
        for track in active_tracks:
            track.team = team_clf.get_team(track.id)
            track.color = team_clf.get_render_color(track.id)

            # Jersey OCR
            if jersey_ocr is not None:
                num, conf = jersey_ocr.read_number(frame, track.get_bbox(), track.id)
                if num and conf > 0.5:
                    track.jersey_number = num

        # ── Draw overlays ──────────────────────────────────────────────────
        for track in active_tracks:
            bbox = track.get_bbox()

            # Trajectory trail
            draw_trajectory(frame, track.trajectory, track.color)

            # Bounding box + label
            draw_player_box(
                frame, bbox,
                track_id=track.id,
                team_color=track.color,
                jersey_number=track.jersey_number,
                team_id=track.team,
            )

        # ── Mini-map ───────────────────────────────────────────────────────
        draw_minimap(frame, active_tracks, rink_mapper)

        # ── HUD ────────────────────────────────────────────────────────────
        draw_hud(frame, frame_idx, fps, len(active_tracks))

        writer.write(frame)
        frame_idx += 1

    pbar.close()
    cap.release()
    writer.release()

    print(f"\n[Done] Output saved to: {args.output}")
    print(f"[Stats] Processed {frame_idx} frames")


def main():
    args = parse_args()
    t0 = time.time()
    run_pipeline(args)
    elapsed = time.time() - t0
    print(f"[Time] Total: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
