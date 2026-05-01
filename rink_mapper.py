"""
rink_mapper.py - Maps broadcast view player positions to a 2D top-down rink view
using homography estimation.
"""

import cv2
import numpy as np


# Standard NHL rink dimensions (feet) - scaled to pixel canvas
RINK_WIDTH_FT = 200
RINK_HEIGHT_FT = 85
RINK_SCALE = 4  # pixels per foot


class RinkMapper:
    """
    Computes a homography from broadcast frame reference points to
    a canonical top-down rink representation.
    """

    def __init__(self, frame_width, frame_height):
        self.fw = frame_width
        self.fh = frame_height

        # Rink canvas size
        self.rink_w = RINK_WIDTH_FT * RINK_SCALE
        self.rink_h = RINK_HEIGHT_FT * RINK_SCALE

        self.H = None  # homography matrix
        self._build_default_homography()

    def _build_default_homography(self):
        """
        Build a default homography from heuristic broadcast reference points.
        These map approximate broadcast pixel positions → rink pixel positions.

        The broadcast view is typically an angled shot from one side/end.
        We pick 4 reference points:
          - Bottom-left corner of rink
          - Bottom-right corner of rink
          - Center ice left
          - Center ice right
        """
        fw, fh = self.fw, self.fh
        rw, rh = self.rink_w, self.rink_h

        # Source points in broadcast frame (approximate typical camera angle)
        src_pts = np.float32([
            [fw * 0.02, fh * 0.85],   # bottom-left of rink
            [fw * 0.98, fh * 0.75],   # bottom-right of rink
            [fw * 0.55, fh * 0.35],   # top-right of rink
            [fw * 0.05, fh * 0.40],   # top-left of rink
        ])

        # Destination points in top-down rink canvas
        dst_pts = np.float32([
            [0,    rh],       # bottom-left
            [rw,   rh],       # bottom-right
            [rw,   0],        # top-right
            [0,    0],        # top-left
        ])

        self.H, _ = cv2.findHomography(src_pts, dst_pts)

    def set_calibration_points(self, src_pts, dst_pts):
        """
        Optional: Set manual calibration points for better accuracy.
        src_pts: list of 4+ [x,y] in broadcast frame
        dst_pts: list of 4+ [x,y] in rink canvas
        """
        src = np.float32(src_pts)
        dst = np.float32(dst_pts)
        self.H, _ = cv2.findHomography(src, dst, cv2.RANSAC)

    def map_point(self, x, y):
        """
        Map a broadcast frame point to rink canvas coordinates.
        Returns (rx, ry) or None if failed.
        """
        if self.H is None:
            return None
        pt = np.float32([[[x, y]]])
        mapped = cv2.perspectiveTransform(pt, self.H)
        rx, ry = mapped[0][0]
        rx = int(np.clip(rx, 0, self.rink_w))
        ry = int(np.clip(ry, 0, self.rink_h))
        return rx, ry

    def draw_rink_base(self):
        """Create and return the base top-down rink image (white ice with markings)."""
        rink = np.ones((self.rink_h, self.rink_w, 3), dtype=np.uint8) * 245

        w, h = self.rink_w, self.rink_h
        s = RINK_SCALE

        # --- Ice boundary ---
        cv2.rectangle(rink, (0, 0), (w - 1, h - 1), (180, 180, 200), 2)

        # --- Center red line ---
        cx = w // 2
        cv2.line(rink, (cx, 0), (cx, h), (0, 0, 200), max(1, s // 2))

        # --- Blue lines (25ft from center = 100 px each side) ---
        bl1 = cx - 25 * s
        bl2 = cx + 25 * s
        cv2.line(rink, (bl1, 0), (bl1, h), (150, 80, 0), max(1, s // 2))
        cv2.line(rink, (bl2, 0), (bl2, h), (150, 80, 0), max(1, s // 2))

        # --- Center circle ---
        cv2.circle(rink, (cx, h // 2), 15 * s, (0, 0, 200), 1)
        cv2.circle(rink, (cx, h // 2), 1 * s, (0, 0, 200), -1)

        # --- Face-off circles (in each zone) ---
        for fx in [cx - 40 * s, cx + 40 * s]:
            for fy in [h // 4, 3 * h // 4]:
                cv2.circle(rink, (fx, fy), 15 * s, (0, 0, 180), 1)
                cv2.circle(rink, (fx, fy), 1 * s, (0, 0, 180), -1)

        # --- Goal creases ---
        for gx in [4 * s, w - 4 * s]:
            cv2.rectangle(rink,
                          (gx - 2 * s, h // 2 - 4 * s),
                          (gx + 2 * s, h // 2 + 4 * s),
                          (0, 0, 200), 1)

        return rink
