"""
visualizer.py - Draw bounding boxes, labels, trajectories, and mini-map overlay.
"""

import cv2
import numpy as np


def draw_player_box(frame, bbox, track_id, team_color, jersey_number=None, team_id=0):
    """
    Draw a styled bounding box with player info label.
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    color = team_color

    # Main bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Corner accents for style
    corner_len = 8
    thickness = 2
    # Top-left
    cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, thickness + 1)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, thickness + 1)
    # Top-right
    cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, thickness + 1)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, thickness + 1)
    # Bottom-left
    cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, thickness + 1)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, thickness + 1)
    # Bottom-right
    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, thickness + 1)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, thickness + 1)

    # Label text
    label_parts = [f"#{jersey_number}" if jersey_number else f"P{track_id}"]
    label = " ".join(label_parts)

    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.45
    font_thickness = 1

    (tw, th), _ = cv2.getTextSize(label, font, font_scale, font_thickness)
    pad = 3

    # Label background
    lx1 = x1
    ly1 = y1 - th - 2 * pad - 1
    lx2 = x1 + tw + 2 * pad
    ly2 = y1

    if ly1 < 0:
        ly1 = y2
        ly2 = y2 + th + 2 * pad

    # Draw filled label background
    overlay = frame.copy()
    cv2.rectangle(overlay, (lx1, ly1), (lx2, ly2), color, -1)
    cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
    cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), color, 1)

    # Draw text
    cv2.putText(frame, label, (lx1 + pad, ly2 - pad),
                font, font_scale, (255, 255, 255), font_thickness, cv2.LINE_AA)


def draw_trajectory(frame, trajectory, color):
    """Draw fading trajectory trail behind player."""
    if len(trajectory) < 2:
        return
    n = len(trajectory)
    for i in range(1, n):
        alpha = i / n
        faded = tuple(int(c * alpha) for c in color)
        thickness = max(1, int(alpha * 3))
        cv2.line(frame, trajectory[i - 1], trajectory[i], faded, thickness, cv2.LINE_AA)


def draw_minimap(frame, tracks, rink_mapper, minimap_size=(320, 140)):
    """
    Draw the top-down rink mini-map in the top-right corner.
    Shows player dots based on their mapped positions.
    """
    mw, mh = minimap_size
    rink_base = rink_mapper.draw_rink_base()

    # Scale rink to minimap size
    minimap = cv2.resize(rink_base, (mw, mh), interpolation=cv2.INTER_AREA)

    rink_w = rink_mapper.rink_w
    rink_h = rink_mapper.rink_h

    # Plot each player
    for track in tracks:
        bbox = track.get_bbox()
        x1, y1, x2, y2 = bbox
        # Use bottom-center of box as ground position
        px = (x1 + x2) / 2
        py = y2

        mapped = rink_mapper.map_point(px, py)
        if mapped is None:
            continue

        rx, ry = mapped

        # Scale to minimap
        mx = int(rx * mw / rink_w)
        my = int(ry * mh / rink_h)
        mx = np.clip(mx, 3, mw - 4)
        my = np.clip(my, 3, mh - 4)

        color = track.color

        # Draw dot with team color
        cv2.circle(minimap, (mx, my), 5, color, -1)
        cv2.circle(minimap, (mx, my), 5, (255, 255, 255), 1)

        # Small ID label
        jn = track.jersey_number
        label = f"{jn}" if jn else f"{track.id}"
        cv2.putText(minimap, label, (mx + 6, my + 4),
                    cv2.FONT_HERSHEY_PLAIN, 0.65, (30, 30, 30), 1, cv2.LINE_AA)

    # Overlay border
    cv2.rectangle(minimap, (0, 0), (mw - 1, mh - 1), (80, 80, 80), 2)

    # Add title bar
    title_bar = np.zeros((18, mw, 3), dtype=np.uint8)
    title_bar[:] = (40, 40, 40)
    cv2.putText(title_bar, "PLAYER MAP", (4, 13),
                cv2.FONT_HERSHEY_PLAIN, 0.85, (200, 200, 200), 1, cv2.LINE_AA)

    minimap_with_title = np.vstack([title_bar, minimap])

    # Place in top-right of frame
    fh, fw = frame.shape[:2]
    total_h, total_w = minimap_with_title.shape[:2]

    margin = 8
    x_off = fw - total_w - margin
    y_off = margin

    # Semi-transparent backing
    roi = frame[y_off:y_off + total_h, x_off:x_off + total_w]
    if roi.shape == minimap_with_title.shape:
        overlay = frame.copy()
        overlay[y_off:y_off + total_h, x_off:x_off + total_w] = minimap_with_title
        cv2.addWeighted(overlay, 0.92, frame, 0.08, 0, frame)

    return frame


def draw_hud(frame, frame_idx, fps, n_players):
    """Draw a minimal heads-up display bar at the bottom."""
    fh, fw = frame.shape[:2]
    bar_h = 28
    bar = np.zeros((bar_h, fw, 3), dtype=np.uint8)
    bar[:] = (20, 20, 20)

    sec = frame_idx / max(fps, 1)
    m, s = divmod(int(sec), 60)
    time_str = f"{m:02d}:{s:02d}"

    cv2.putText(bar, f"HOCKEY ANALYTICS  |  {time_str}  |  Players Tracked: {n_players}",
                (10, 19), cv2.FONT_HERSHEY_PLAIN, 1.1, (180, 220, 255), 1, cv2.LINE_AA)

    # Insert bar at bottom
    frame[fh - bar_h:fh, :] = cv2.addWeighted(
        frame[fh - bar_h:fh, :], 0.3, bar, 0.7, 0
    )
    return frame
