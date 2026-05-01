

import numpy as np
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment


def iou(box1, box2):
    """Compute IoU between two boxes [x1, y1, x2, y2]."""
    xi1 = max(box1[0], box2[0])
    yi1 = max(box1[1], box2[1])
    xi2 = min(box1[2], box2[2])
    yi2 = min(box1[3], box2[3])
    inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


class KalmanBoxTracker:
    """
    Individual track using a Kalman Filter for a single bounding box.
    State: [x, y, w, h, vx, vy, vw, vh]
    """
    count = 0

    def __init__(self, bbox):
        # bbox: [x1, y1, x2, y2]
        self.kf = KalmanFilter(dim_x=8, dim_z=4)
        # State transition
        self.kf.F = np.eye(8)
        for i in range(4):
            self.kf.F[i, i + 4] = 1.0
        # Measurement matrix
        self.kf.H = np.eye(4, 8)
        # Noise
        self.kf.R *= 10.0
        self.kf.P[4:, 4:] *= 1000.0
        self.kf.P *= 10.0
        self.kf.Q[-1, -1] *= 0.01
        self.kf.Q[4:, 4:] *= 0.01

        x1, y1, x2, y2 = bbox
        self.kf.x[:4] = np.array([[x1], [y1], [x2 - x1], [y2 - y1]])

        KalmanBoxTracker.count += 1
        self.id = KalmanBoxTracker.count
        self.hits = 1
        self.no_losses = 0
        self.age = 0

        # Team + jersey info (set externally)
        self.team = None
        self.jersey_number = None
        self.color = (0, 255, 0)

        # Trajectory
        self.trajectory = []

    def predict(self):
        self.kf.predict()
        self.age += 1
        self.no_losses += 1
        return self.get_bbox()

    def update(self, bbox):
        x1, y1, x2, y2 = bbox
        z = np.array([[x1], [y1], [x2 - x1], [y2 - y1]])
        self.kf.update(z)
        self.hits += 1
        self.no_losses = 0

        # Record center for trajectory
        cx = int(x1 + (x2 - x1) / 2)
        cy = int(y2)  # bottom center
        self.trajectory.append((cx, cy))
        if len(self.trajectory) > 60:
            self.trajectory.pop(0)

    def get_bbox(self):
        s = self.kf.x
        x1 = float(s[0])
        y1 = float(s[1])
        w = float(s[2])
        h = float(s[3])
        return [x1, y1, x1 + w, y1 + h]

    def get_center(self):
        b = self.get_bbox()
        return (int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2))


class ByteTracker:
    """
    Simplified ByteTrack-style multi-object tracker.
    """

    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        KalmanBoxTracker.count = 0

    def update(self, detections):
        """
        detections: list of [x1, y1, x2, y2, conf]
        Returns: list of active tracks
        """
        # Predict all existing trackers
        predicted_boxes = []
        for t in self.trackers:
            predicted_boxes.append(t.predict())

        if len(detections) == 0:
            # Age out lost tracks
            self.trackers = [t for t in self.trackers if t.no_losses <= self.max_age]
            return [t for t in self.trackers if t.hits >= self.min_hits]

        det_boxes = np.array([[d[0], d[1], d[2], d[3]] for d in detections])

        # Build IoU cost matrix
        if len(self.trackers) > 0:
            cost_matrix = np.zeros((len(self.trackers), len(det_boxes)))
            for i, t in enumerate(self.trackers):
                for j, d in enumerate(det_boxes):
                    cost_matrix[i, j] = 1 - iou(predicted_boxes[i], d)

            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            matched_t = set()
            matched_d = set()

            for r, c in zip(row_ind, col_ind):
                if cost_matrix[r, c] < (1 - self.iou_threshold):
                    self.trackers[r].update(det_boxes[c])
                    matched_t.add(r)
                    matched_d.add(c)

            # Unmatched detections → new trackers
            for j in range(len(det_boxes)):
                if j not in matched_d:
                    self.trackers.append(KalmanBoxTracker(det_boxes[j]))

            # Remove lost tracks
            new_trackers = []
            for i, t in enumerate(self.trackers):
                if i in matched_t or t.no_losses <= self.max_age:
                    new_trackers.append(t)
            self.trackers = new_trackers
        else:
            # No existing trackers → create all new
            for d in det_boxes:
                self.trackers.append(KalmanBoxTracker(d))

        return [t for t in self.trackers if t.hits >= self.min_hits]
