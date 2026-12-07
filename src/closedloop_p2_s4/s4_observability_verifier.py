#!/usr/bin/env python3
"""
Patent S4 Observability-Driven 4-State Verifier + Cross-Frame Feedback Queue (S4 -> S2):
  - Explicit sequential if / elif / else rules (zero condition overlap!)
  - Distinguishes: no_radar_data / out_of_fov / covered_unmatched / matched_echo
  - State 1: Physical-confirmed output
  - State 2: Interference rejection (high observability, covered unmatched, low visual+temporal)
  - State 3: Weak-echo candidate retained + projected into next frame's M_act feedback tiles
  - State 4: Gray-zone / conflicting evidence buffered in TrackQueue, projected into next frame's
             M_act ONLY to trigger P2 compute (confirmation score updated strictly by NEW observations!)
"""
import math
import numpy as np
import torch


def box_iou_np(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    a1 = np.maximum(0.0, box[2] - box[0]) * np.maximum(0.0, box[3] - box[1])
    a2 = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a1 + a2 - inter, 1e-6)


class ObservabilityClosedLoopVerifier:
    """
    Stateful per-sequence S4 verifier + cross-frame M_act feedback generator.
    Call reset() at the start of every video sequence.
    """
    def __init__(
        self,
        img_w: int,
        img_h: int,
        stride: int = 4,
        tile_size: int = 16,
        vis_high: float = 0.45,
        vis_med: float = 0.25,
        temp_high: float = 0.55,
        radar_obs_high: float = 0.55,
        max_misses: int = 3,
        confirm_hits: int = 2,
        wakeup_interval: int = 10,
    ):
        self.img_w = img_w
        self.img_h = img_h
        self.stride = stride
        self.tile_size = tile_size
        self.H4 = img_h // stride
        self.W4 = img_w // stride
        self.Gh = math.ceil(self.H4 / tile_size)
        self.Gw = math.ceil(self.W4 / tile_size)

        self.vis_high = vis_high
        self.vis_med = vis_med
        self.temp_high = temp_high
        self.radar_obs_high = radar_obs_high
        self.max_misses = max_misses
        self.confirm_hits = confirm_hits
        self.wakeup_interval = wakeup_interval
        self.reset()

    def reset(self):
        self.frame_idx = 0
        # Track entries: dict(id, box, vel, label, score, hits, misses, state, is_weak_echo)
        self.tracks = []
        self.next_id = 1

    def should_full_wakeup(self) -> bool:
        if self.wakeup_interval <= 0:
            return False
        return (self.frame_idx % self.wakeup_interval) == 0

    def get_feedback_tile_mask(self, device) -> torch.Tensor:
        """
        Project active State-3 weak-echo targets and State-4 buffered candidates
        forward by 1 frame velocity to generate forced S2 active tiles.
        """
        mask = torch.zeros((self.Gh, self.Gw), dtype=torch.bool, device=device)
        for tr in self.tracks:
            if tr["state"] not in ("weak_echo", "buffered"):
                continue
            bx = tr["box"].copy()
            vx, vy = tr["vel"]
            bx[0] += vx; bx[2] += vx
            bx[1] += vy; bx[3] += vy
            # Slight motion uncertainty expansion (12 px)
            x1 = max(0, int((bx[0] - 12.0) // (self.stride * self.tile_size)))
            y1 = max(0, int((bx[1] - 12.0) // (self.stride * self.tile_size)))
            x2 = min(self.Gw - 1, int((bx[2] + 12.0) // (self.stride * self.tile_size)))
            y2 = min(self.Gh - 1, int((bx[3] + 12.0) // (self.stride * self.tile_size)))
            if x2 >= x1 and y2 >= y1:
                mask[y1 : y2 + 1, x1 : x2 + 1] = True
        return mask

    def _radar_observability_and_match(self, box: np.ndarray, radar_pts: np.ndarray):
        """
        Evaluate radar observability O_radar and echo match C_radar for one candidate box.
        radar_pts: [N, 5] = (u_px, v_px, comp_height, comp_velocity, power), or None if vision-only.
        Returns: (o_radar, c_radar, status_str)
        """
        x1, y1, x2, y2 = box
        bw = max(x2 - x1, 1.0)
        bh = max(y2 - y1, 1.0)
        cy = 0.5 * (y1 + y2)
        cx = 0.5 * (x1 + x2)

        # Range/row observability proxy (nearer lower rows + larger pixel width -> higher radar observability)
        row_factor = np.clip(0.2 + 0.8 * (cy / max(self.img_h - 1, 1)), 0.1, 1.0)
        size_factor = np.clip(bw / 36.0, 0.15, 1.0)
        fov_margin = 1.0 if (0.05 * self.img_w <= cx <= 0.95 * self.img_w) else 0.3
        o_radar = float(np.clip(row_factor * size_factor * fov_margin, 0.0, 1.0))

        if radar_pts is None:
            return 0.0, 0.0, "no_device_data"
        if fov_margin < 0.5:
            return o_radar, 0.0, "out_of_fov"
        if len(radar_pts) == 0:
            return o_radar, 0.0, "covered_unmatched"

        # Expand box slightly (6 px) for radar projection tolerance
        u, v = radar_pts[:, 0], radar_pts[:, 1]
        in_box = (u >= x1 - 6) & (u <= x2 + 6) & (v >= y1 - 6) & (v <= y2 + 6)
        if not np.any(in_box):
            return o_radar, 0.0, "covered_unmatched"

        matched = radar_pts[in_box]
        # Score from count, power, and height elevation
        power_norm = float(np.clip(matched[:, 4].max() / 35.0, 0.0, 1.0))
        cnt_norm = float(np.clip(len(matched) / 3.0, 0.3, 1.0))
        c_radar = float(np.clip(0.6 * power_norm + 0.4 * cnt_norm, 0.0, 1.0))
        return o_radar, c_radar, "matched_echo"

    def step(self, boxes: np.ndarray, scores: np.ndarray, labels: np.ndarray, radar_pts: np.ndarray = None):
        """
        Execute strict non-overlapping sequential 4-state verification for frame t.
        Updates TrackQueue independently even when a buffered track gets NO new box in frame t.
        Returns confirmed (out_boxes, out_scores, out_labels, stats_dict).
        """
        self.frame_idx += 1
        pred_tracks_boxes = []
        for tr in self.tracks:
            bx = tr["box"].copy()
            bx[0] += tr["vel"][0]; bx[2] += tr["vel"][0]
            bx[1] += tr["vel"][1]; bx[3] += tr["vel"][1]
            pred_tracks_boxes.append(bx)
        pred_tracks_arr = np.array(pred_tracks_boxes, dtype=np.float32) if pred_tracks_boxes else np.zeros((0, 4), dtype=np.float32)

        matched_track_ids = set()
        out_boxes, out_scores, out_labels = [], [], []
        counts = {"state1_phys": 0, "state2_reject": 0, "state3_weak": 0, "state4_buf": 0}

        for i in range(len(boxes)):
            bx = boxes[i]
            c_vis = float(scores[i])
            lbl = int(labels[i])

            # Match against existing tracks to compute multi-frame temporal persistence C_temp
            matched_tr = None
            best_iou = 0.0
            if len(pred_tracks_arr) > 0:
                ious = box_iou_np(bx, pred_tracks_arr)
                # Also allow center-distance match for tiny objects (<20 px)
                best_j = int(np.argmax(ious))
                best_iou = float(ious[best_j])
                if best_iou >= 0.20:
                    matched_tr = self.tracks[best_j]
                else:
                    bcx, bcy = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])
                    tcx = 0.5 * (pred_tracks_arr[:, 0] + pred_tracks_arr[:, 2])
                    tcy = 0.5 * (pred_tracks_arr[:, 1] + pred_tracks_arr[:, 3])
                    dists = np.hypot(tcx - bcx, tcy - bcy)
                    min_j = int(np.argmin(dists))
                    if dists[min_j] <= 24.0:
                        matched_tr = self.tracks[min_j]

            prev_hits = matched_tr["hits"] if matched_tr is not None else 0
            c_temp = float(np.clip((prev_hits + 1) / 3.0, 0.0, 1.0))
            o_radar, c_radar, r_status = self._radar_observability_and_match(bx, radar_pts)

            # Strict sequential non-overlapping 4-state decision rules:
            # Rule 1: Physical radar confirmation
            if r_status == "matched_echo" and c_radar >= 0.35 and c_vis >= self.vis_med:
                state = "phys_confirmed"
                c_final = float(min(1.0, 0.50 * c_vis + 0.20 * c_temp + 0.30 * c_radar))
                counts["state1_phys"] += 1
            # Rule 2: Strong weak-echo retention (either low O_radar OR high O_radar with strong vis+temp)
            elif (
                (o_radar < self.radar_obs_high and c_vis >= self.vis_med and (c_vis >= self.vis_high or c_temp >= self.temp_high))
                or (o_radar >= self.radar_obs_high and c_vis >= self.vis_high and c_temp >= self.temp_high)
            ):
                state = "weak_echo"
                c_final = float(min(1.0, 0.70 * c_vis + 0.30 * c_temp))
                counts["state3_weak"] += 1
            # Rule 3: Interference rejection (high observability, covered unmatched, weak visual & weak temporal)
            elif r_status == "covered_unmatched" and o_radar >= self.radar_obs_high and c_vis < self.vis_high and c_temp < self.temp_high:
                state = "rejected"
                c_final = 0.0
                counts["state2_reject"] += 1
            # Rule 4 (default & conflict): Buffer for cross-frame re-check
            else:
                state = "buffered"
                c_final = c_vis
                counts["state4_buf"] += 1

            # Update track queue (score updated strictly from NEW observation!)
            if state != "rejected":
                if matched_tr is not None:
                    old_cx = 0.5 * (matched_tr["box"][0] + matched_tr["box"][2])
                    old_cy = 0.5 * (matched_tr["box"][1] + matched_tr["box"][3])
                    new_cx = 0.5 * (bx[0] + bx[2])
                    new_cy = 0.5 * (bx[1] + bx[3])
                    matched_tr["vel"] = (
                        0.5 * matched_tr["vel"][0] + 0.5 * (new_cx - old_cx),
                        0.5 * matched_tr["vel"][1] + 0.5 * (new_cy - old_cy),
                    )
                    matched_tr["box"] = bx.copy()
                    matched_tr["label"] = lbl
                    matched_tr["score"] = c_final
                    matched_tr["hits"] += 1
                    matched_tr["misses"] = 0
                    # Promote buffered track once hit count reaches confirm_hits on fresh observations
                    if state == "buffered" and matched_tr["hits"] >= self.confirm_hits:
                        state = "weak_echo"
                        counts["state3_weak"] += 1
                    matched_tr["state"] = state
                    matched_track_ids.add(matched_tr["id"])
                else:
                    tr_new = {
                        "id": self.next_id,
                        "box": bx.copy(),
                        "vel": (0.0, 0.0),
                        "label": lbl,
                        "score": c_final,
                        "hits": 1,
                        "misses": 0,
                        "state": state,
                    }
                    self.next_id += 1
                    self.tracks.append(tr_new)
                    matched_track_ids.add(tr_new["id"])

                if state in ("phys_confirmed", "weak_echo"):
                    out_boxes.append(bx)
                    out_scores.append(c_final)
                    out_labels.append(lbl)

        # Independently age unmatched tracks (even if S3 produced NO box on this frame!)
        alive = []
        for tr in self.tracks:
            if tr["id"] not in matched_track_ids:
                tr["misses"] += 1
                # Advance predicted position so next frame's M_act feedback keeps tracking through brief wave occlusion
                tr["box"][0] += tr["vel"][0]; tr["box"][2] += tr["vel"][0]
                tr["box"][1] += tr["vel"][1]; tr["box"][3] += tr["vel"][1]
                if tr["misses"] <= self.max_misses:
                    alive.append(tr)
            else:
                alive.append(tr)
        self.tracks = alive

        if out_boxes:
            return (
                np.array(out_boxes, dtype=np.float32),
                np.array(out_scores, dtype=np.float32),
                np.array(out_labels, dtype=np.int64),
                counts,
            )
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            counts,
        )
