import cv2
import numpy as np
from sklearn.cluster import KMeans


class TeamAssigner:
    def __init__(self):
        self.team_colors = {}       # {1: center, 2: center}
        self.player_team_dict = {}  # {player_id: team_id}
        self.kmeans = None
        self._last_bboxes = []      # stored during _fit for use in predict
        self._grass_colors = []     # list of (hue, sat) — one per significant background peak

    # ------------------------------------------------------------------
    # Grass colour measurement
    # ------------------------------------------------------------------

    def _measure_grass_colors(self, hsv_frame, all_bboxes):
        """
        Sample a 10-px strip outside each of the four sides of every bbox.
        Build a hue histogram over all pooled pixels and return a list of
        (hue, sat) for every bin that holds >= 15% of the peak bin count.
        Saturation is the per-bin median so each stripe shade gets its own
        reference rather than sharing a single global median.
        """
        H, W = hsv_frame.shape[:2]
        strips = []

        for bbox in all_bboxes:
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])

            # top strip
            ty1, ty2 = max(y1 - 10, 0), max(y1, 0)
            if ty2 > ty1:
                cx1, cx2 = max(x1, 0), min(x2, W)
                if cx2 > cx1:
                    strips.append(hsv_frame[ty1:ty2, cx1:cx2].reshape(-1, 3))

            # bottom strip
            by1, by2 = min(y2, H), min(y2 + 10, H)
            if by2 > by1:
                cx1, cx2 = max(x1, 0), min(x2, W)
                if cx2 > cx1:
                    strips.append(hsv_frame[by1:by2, cx1:cx2].reshape(-1, 3))

            # left strip
            lx1, lx2 = max(x1 - 10, 0), max(x1, 0)
            if lx2 > lx1:
                cy1, cy2 = max(y1, 0), min(y2, H)
                if cy2 > cy1:
                    strips.append(hsv_frame[cy1:cy2, lx1:lx2].reshape(-1, 3))

            # right strip
            rx1, rx2 = min(x2, W), min(x2 + 10, W)
            if rx2 > rx1:
                cy1, cy2 = max(y1, 0), min(y2, H)
                if cy2 > cy1:
                    strips.append(hsv_frame[cy1:cy2, rx1:rx2].reshape(-1, 3))

        if not strips:
            return [(60.0, 128.0)]

        pool = np.concatenate(strips, axis=0).astype(np.float64)

        # --- hue peaks ---
        counts_h, edges_h = np.histogram(pool[:, 0], bins=18, range=(0, 180))
        threshold_h = 0.15 * counts_h.max()

        colors = []
        for b in np.where(counts_h >= threshold_h)[0]:
            hue_center = (edges_h[b] + edges_h[b + 1]) / 2.0
            bin_pixels = pool[(pool[:, 0] >= edges_h[b]) & (pool[:, 0] < edges_h[b + 1])]
            if len(bin_pixels) == 0:
                continue

            # --- saturation peaks within this hue bin ---
            counts_s, edges_s = np.histogram(bin_pixels[:, 1], bins=16, range=(0, 256))
            threshold_s = 0.15 * counts_s.max()
            for bs in np.where(counts_s >= threshold_s)[0]:
                sat_center = (edges_s[bs] + edges_s[bs + 1]) / 2.0
                colors.append((hue_center, sat_center))

        return colors if colors else [(60.0, 128.0)]

    # ------------------------------------------------------------------
    # Crop
    # ------------------------------------------------------------------

    def _get_jersey_crop(self, hsv_frame, bbox):
        """Centered torso region: rows 25-65%, cols 20-80% of the bounding box."""
        x1, y1, x2, y2 = map(int, bbox)
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, hsv_frame.shape[1]), min(y2, hsv_frame.shape[0])
        h, w = y2 - y1, x2 - x1

        ry1 = y1 + int(h * 0.25)
        ry2 = y1 + int(h * 0.65)
        rx1 = x1 + int(w * 0.20)
        rx2 = x1 + int(w * 0.80)

        crop = hsv_frame[ry1:ry2, rx1:rx2]
        if crop.size < 10:
            crop = hsv_frame[y1:y2, x1:x2]
        return crop

    # ------------------------------------------------------------------
    # Per-player colour extraction
    # ------------------------------------------------------------------

    def _get_player_color(self, hsv_crop, grass_colors):
        """
        Mask out pixels that match any of the background colors.
        Each entry in grass_colors is a (hue, sat) pair; a pixel is masked
        if it falls within ±15 hue and ±40 saturation of any of them.
        On the remaining pixels:
          - If mean saturation < 30: achromatic jersey → return [0, 0, mean_value].
          - Otherwise: return mean HSV of remaining pixels.
        Falls back to all crop pixels if fewer than 20 survive masking.
        """
        if hsv_crop.size == 0:
            return np.zeros(3)

        pixels = hsv_crop.reshape(-1, 3).astype(np.float64)

        grass_mask = np.zeros(len(pixels), dtype=bool)
        for grass_hue, grass_sat in grass_colors:
            hue_dist = np.abs(pixels[:, 0] - grass_hue)
            hue_dist = np.minimum(hue_dist, 180.0 - hue_dist)
            sat_dist = np.abs(pixels[:, 1] - grass_sat)
            grass_mask |= (hue_dist <= 15) & (sat_dist <= 40)

        remaining = pixels[~grass_mask]

        if len(remaining) < 20:
            remaining = pixels

        mean_sat = float(remaining[:, 1].mean())
        if mean_sat < 30:
            # achromatic: white, black, or grey
            return np.array([0.0, 0.0, float(remaining[:, 2].mean())])

        # Cluster remaining pixels by (hue, saturation) into k=3 groups,
        # then return the mean HSV of the largest cluster. This isolates
        # the dominant jersey colour from residual shorts, skin, and noise.
        k = min(3, len(remaining))
        features = remaining[:, :2] / np.array([180.0, 255.0])
        km = KMeans(n_clusters=k, init='k-means++', n_init=5, random_state=0)
        km.fit(features)
        labels, counts = np.unique(km.labels_, return_counts=True)
        dominant = remaining[km.labels_ == labels[np.argmax(counts)]]
        return dominant.mean(axis=0)

    # ------------------------------------------------------------------
    # Feature vector
    # ------------------------------------------------------------------

    @staticmethod
    def _to_feature(color):
        """
        3-element feature: [h/180, s/255, v/255].
        Normalises all three HSV channels equally so K-Means separates
        red-vs-white (by s), similar-hue pairs like dark-blue-vs-sky-blue
        (by h and v), and achromatic-vs-chromatic (by s).
        """
        h, s, v = color[0], color[1], color[2]
        return np.array([h / 180.0, s / 255.0, v / 255.0], dtype=np.float64)

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def _fit(self, hsv_frame, player_bboxes):
        self._last_bboxes = player_bboxes
        self._grass_colors = self._measure_grass_colors(hsv_frame, player_bboxes)

        colors, features = [], []
        for bbox in player_bboxes:
            crop  = self._get_jersey_crop(hsv_frame, bbox)
            color = self._get_player_color(crop, self._grass_colors)
            colors.append(color)
            features.append(self._to_feature(color))

        colors   = np.array(colors,   dtype=np.float64)
        features = np.array(features, dtype=np.float64)
        km = KMeans(n_clusters=2, init='k-means++', n_init=10, random_state=0)
        km.fit(features)
        self.kmeans = km
        self.team_colors = {
            1: colors[km.labels_ == 0].mean(axis=0) if np.any(km.labels_ == 0) else colors.mean(axis=0),
            2: colors[km.labels_ == 1].mean(axis=0) if np.any(km.labels_ == 1) else colors.mean(axis=0),
        }

    # ------------------------------------------------------------------
    # Per-player team prediction
    # ------------------------------------------------------------------

    def _get_player_team(self, hsv_frame, bbox, player_id):
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]

        crop    = self._get_jersey_crop(hsv_frame, bbox)
        color   = self._get_player_color(crop, self._grass_colors)
        feature = self._to_feature(color)

        team_id = int(self.kmeans.predict(
            feature.reshape(1, -1)
        )[0]) + 1

        self.player_team_dict[player_id] = team_id
        return team_id

    # ------------------------------------------------------------------
    # Goalkeeper — geometric proximity only
    # ------------------------------------------------------------------

    def _assign_goalkeeper(self, gk_bbox, player_bboxes, player_teams):
        x1, y1, x2, y2 = int(gk_bbox[0]), int(gk_bbox[1]), int(gk_bbox[2]), int(gk_bbox[3])
        gk_center = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])

        team_positions = {1: [], 2: []}
        for bbox, team in zip(player_bboxes, player_teams):
            px1, py1, px2, py2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            team_positions[team].append(
                np.array([(px1 + px2) / 2.0, (py1 + py2) / 2.0])
            )

        centroids = {
            t: np.mean(pos, axis=0)
            for t, pos in team_positions.items() if pos
        }

        if len(centroids) < 2:
            return 1

        return min(centroids, key=lambda t: np.linalg.norm(gk_center - centroids[t]))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def assign_teams(self, frame, player_bboxes, goalkeeper_bboxes):
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        self._fit(hsv_frame, player_bboxes)

        player_teams = [
            self._get_player_team(hsv_frame, bbox, idx)
            for idx, bbox in enumerate(player_bboxes)
        ]

        goalkeeper_teams = [
            self._assign_goalkeeper(gk_bbox, player_bboxes, player_teams)
            for gk_bbox in goalkeeper_bboxes
        ]

        return player_teams, goalkeeper_teams
