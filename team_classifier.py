

import cv2
import numpy as np
from sklearn.cluster import KMeans


def extract_jersey_color(frame, bbox, n_colors=1):
    """
    Extract dominant jersey color from the upper body of a player crop.
    Returns HSV mean color.
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h = y2 - y1
    w = x2 - x1

    # Focus on upper 40-70% (torso/jersey area)
    roi_y1 = y1 + int(h * 0.15)
    roi_y2 = y1 + int(h * 0.65)
    roi_x1 = x1 + int(w * 0.1)
    roi_x2 = x2 - int(w * 0.1)

    roi_y1 = max(0, roi_y1)
    roi_y2 = min(frame.shape[0], roi_y2)
    roi_x1 = max(0, roi_x1)
    roi_x2 = min(frame.shape[1], roi_x2)

    if roi_y2 <= roi_y1 or roi_x2 <= roi_x1:
        return np.array([0, 0, 128])

    crop = frame[roi_y1:roi_y2, roi_x1:roi_x2]
    if crop.size == 0:
        return np.array([0, 0, 128])

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    # Exclude white ice / near-white (low sat + high val)
    mask = ~((hsv[:, :, 1] < 40) & (hsv[:, :, 2] > 180))

    pixels = hsv[mask].reshape(-1, 3)
    if len(pixels) < 10:
        return np.array([0, 0, 128])

    # Take mean of remaining pixels
    return pixels.mean(axis=0)


class TeamClassifier:
    """
    Clusters players into N teams based on jersey HSV colors.
    """

    def __init__(self, n_teams=2):
        self.n_teams = n_teams
        self.kmeans = None
        self.team_colors_bgr = {}  # team_id → BGR color for rendering
        self.color_history = {}    # track_id → list of color observations
        self.team_assignments = {} # track_id → team_id

        # Rendering colors for up to 3 teams
        self._render_palette = [
            (0, 200, 255),    # Team 0 → yellow
            (255, 80, 20),    # Team 1 → blue-orange
            (50, 255, 50),    # Team 2 → green (goalies, etc.)
        ]

    def update_color_history(self, track_id, color):
        if track_id not in self.color_history:
            self.color_history[track_id] = []
        self.color_history[track_id].append(color)
        if len(self.color_history[track_id]) > 30:
            self.color_history[track_id].pop(0)

    def fit_and_assign(self):
        """Re-cluster all tracks based on accumulated color history."""
        if len(self.color_history) < self.n_teams:
            return

        track_ids = list(self.color_history.keys())
        avg_colors = []
        for tid in track_ids:
            hist = np.array(self.color_history[tid])
            avg_colors.append(hist.mean(axis=0))

        avg_colors = np.array(avg_colors)

        n_clusters = min(self.n_teams, len(avg_colors))
        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
        labels = km.fit_predict(avg_colors)

        for tid, label in zip(track_ids, labels):
            self.team_assignments[tid] = int(label)

    def get_team(self, track_id):
        return self.team_assignments.get(track_id, 0)

    def get_render_color(self, track_id):
        team = self.get_team(track_id)
        return self._render_palette[team % len(self._render_palette)]

    def get_minimap_color(self, track_id):
        return self.get_render_color(track_id)
