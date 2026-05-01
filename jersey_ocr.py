
import cv2
import numpy as np


class JerseyOCR:
 

    def __init__(self):
        self.reader = None
        self._cache = {}       # track_id → (number_str, confidence, ttl)
        self._frame_count = 0
        self._ocr_interval = 15  # Run OCR every N frames per track

    def _lazy_init(self):
        if self.reader is None:
            try:
                import easyocr
                self.reader = easyocr.Reader(['en'], gpu=False, verbose=False)
                print("[OCR] EasyOCR initialized (CPU mode)")
            except Exception as e:
                print(f"[OCR] EasyOCR init failed: {e}")
                self.reader = "DISABLED"

    def _preprocess_crop(self, crop):
        """Enhance the crop for better OCR accuracy."""
        # Resize to reasonable size
        h, w = crop.shape[:2]
        scale = max(1, 80 // max(h, 1))
        crop = cv2.resize(crop, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)

        # Convert to grayscale
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # Sharpen
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        sharp = cv2.filter2D(gray, -1, kernel)

        # Threshold
        _, thresh = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    def read_number(self, frame, bbox, track_id):
        """
        Attempt to read jersey number from a player bounding box.
        Returns (number_str or None, confidence)
        """
        self._lazy_init()
        self._frame_count += 1

        # Use cached result if still valid
        if track_id in self._cache:
            num, conf, ttl = self._cache[track_id]
            if ttl > 0:
                self._cache[track_id] = (num, conf, ttl - 1)
                return num, conf

        if self.reader == "DISABLED":
            return None, 0.0

        # Only run OCR every N frames
        if self._frame_count % self._ocr_interval != 0:
            return self._cache.get(track_id, (None, 0.0))[:2]

        x1, y1, x2, y2 = [int(v) for v in bbox]
        h = y2 - y1

        # Jersey number is typically in upper/mid torso
        ny1 = max(0, y1 + int(h * 0.1))
        ny2 = min(frame.shape[0], y1 + int(h * 0.6))
        nx1 = max(0, x1)
        nx2 = min(frame.shape[1], x2)

        if ny2 <= ny1 or nx2 <= nx1:
            return None, 0.0

        crop = frame[ny1:ny2, nx1:nx2]
        if crop.size == 0:
            return None, 0.0

        try:
            proc = self._preprocess_crop(crop)
            # Convert back to 3-channel for easyocr
            proc_3ch = cv2.cvtColor(proc, cv2.COLOR_GRAY2BGR)

            results = self.reader.readtext(
                proc_3ch,
                allowlist='0123456789',
                paragraph=False,
                min_size=8,
                text_threshold=0.6,
                low_text=0.3,
            )

            best_num = None
            best_conf = 0.0
            for (_, text, conf) in results:
                text = text.strip()
                if text.isdigit() and 1 <= len(text) <= 2 and conf > best_conf:
                    best_num = text
                    best_conf = conf

            self._cache[track_id] = (best_num, best_conf, self._ocr_interval * 3)
            return best_num, best_conf

        except Exception:
            return None, 0.0
