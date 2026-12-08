import numpy as np
import os
from dataclasses import dataclass
from typing import List, Tuple, Optional

try:
    from . import obc_point_counter_vector as obc_utils
    from .serialization import fiedler_serialization
except ImportError:
    import obc_point_counter_vector as obc_utils
    from serialization import fiedler_serialization


@dataclass
class GraphBuildResult:
    adj: np.ndarray
    feat: np.ndarray
    stroke_points: List[np.ndarray]
    image_shape: tuple
    skeleton_nodes: np.ndarray
    order_pos: np.ndarray
    ink_components: int = -1
    stretched: bool = False  # built by the retry pass on the intensity-stretched input


def count_ink_components(thresh_image: np.ndarray, min_area: int = 20) -> int:
    """Number of 8-connected ink blobs (ink = 0) of at least ``min_area`` pixels."""
    import cv2

    ink = (np.asarray(thresh_image) == 0).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    return int(np.sum(stats[1:, cv2.CC_STAT_AREA] >= min_area))


class OracleStrokeGraphBuilder:
    def __init__(
        self,
        oraclefusion_code_dir: str = "", # deprecated, kept for signature compat
        resize_width: int = 512,
        control_point_sample_number: int = 5,
        line_width: int = 12,
        endpoint_dist_thresh: float = 18.0,
        bbox_expand: float = 3.0,
        thinning: str = "zhang_suen",
        retry_stretched: bool = False,
    ):
        self.resize_width = int(resize_width)
        self.control_point_sample_number = int(control_point_sample_number)
        self.line_width = int(line_width)
        self.endpoint_dist_thresh = float(endpoint_dist_thresh)
        self.bbox_expand = float(bbox_expand)
        self.thinning = thinning
        # Faded input: if the fixed threshold yields no strokes (an exception or an empty
        # graph), extract once more after stretching the grey levels to the full range
        # (obc_point_counter_vector.stretch_intensity). Input that extracts at the
        # threshold is never touched, so its graph is the same with or without the retry.
        self.retry_stretched = bool(retry_stretched)
        self._obc_cls = obc_utils.ObcVectorUtils
        self._empty_warned = False

    @staticmethod
    def _stroke_center(stroke: np.ndarray):
        p = stroke[:, 0, :].astype(np.float32)
        return np.mean(p, axis=0)

    @staticmethod
    def _stroke_orientation(stroke: np.ndarray):
        p = stroke[:, 0, :].astype(np.float32)
        if p.shape[0] < 2:
            return 0.0
        v = p[-1] - p[0]
        return float(np.arctan2(v[1], v[0]))

    def _extract_skeleton_and_order(self, stroke_points: List[np.ndarray], adj: np.ndarray):
        n = len(stroke_points)
        if n == 0:
            return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float32)

        centers = np.stack([self._stroke_center(s) for s in stroke_points], axis=0)
        ordered = fiedler_serialization(adj, centers)
        sk_mask = np.ones((n,), dtype=np.float32)
        order_pos = np.zeros((n,), dtype=np.float32)
        if len(ordered) > 0:
            for i, idx in enumerate(ordered):
                order_pos[idx] = float(i + 1) / float(len(ordered))

        return sk_mask.astype(np.float32), order_pos.astype(np.float32)

    @staticmethod
    def _safe_bbox(points: np.ndarray):
        x = points[:, 0, 0]
        y = points[:, 0, 1]
        return float(np.min(x)), float(np.min(y)), float(np.max(x)), float(np.max(y))

    def _compute_node_feature(self, stroke: np.ndarray, img_h: int, img_w: int):
        p = stroke[:, 0, :].astype(np.float32)
        start = p[0]
        end = p[-1]
        center = np.mean(p, axis=0)
        seg_len = np.linalg.norm(np.diff(p, axis=0), axis=1).sum() if len(p) > 1 else 0.0
        x0, y0, x1, y1 = self._safe_bbox(stroke)
        bw = x1 - x0
        bh = y1 - y0
        diag = float(np.sqrt(img_h * img_h + img_w * img_w) + 1e-6)
        
        # 8-dim feature: [start_x, start_y, end_x, end_y, center_x, center_y, len, area]
        # Normalized to [0, 1]
        feat = np.array(
            [
                start[0] / img_w,
                start[1] / img_h,
                end[0] / img_w,
                end[1] / img_h,
                center[0] / img_w,
                center[1] / img_h,
                seg_len / diag,
                (bw * bh) / float(max(img_h * img_w, 1)),
            ],
            dtype=np.float32,
        )
        return feat

    @staticmethod
    def _bbox_intersects(a, b):
        ax0, ay0, ax1, ay1 = a
        bx0, by0, bx1, by1 = b
        return not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0)

    def _endpoint_connected(self, s1: np.ndarray, s2: np.ndarray) -> bool:
        p1 = s1[:, 0, :].astype(np.float32)
        p2 = s2[:, 0, :].astype(np.float32)
        cands_1 = [p1[0], p1[-1]]
        cands_2 = [p2[0], p2[-1]]
        min_dist = min(float(np.linalg.norm(a - b)) for a in cands_1 for b in cands_2)
        return min_dist <= self.endpoint_dist_thresh

    def build_from_image(self, image_path: str) -> GraphBuildResult:
        if not self.retry_stretched:
            return self._build(image_path)
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"image not found: {image_path}")
        try:
            result = self._build(image_path)
        except Exception as exc:  # e.g. no pixel survives the threshold
            first_error = exc
        else:
            if len(result.stroke_points) > 0:
                return result
            first_error = None
        try:
            retry = self._build(image_path, stretch=True)
        except Exception as exc:
            raise exc from first_error
        retry.stretched = True
        return retry

    def _build(self, image_path: str, stretch: bool = False) -> GraphBuildResult:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"image not found: {image_path}")

        obc = self._obc_cls(
            image_path,
            resize_width=self.resize_width,
            control_point_sample_number=self.control_point_sample_number,
            line_width=self.line_width,
            thinning=self.thinning,
            stretch=stretch,
        )
        stroke_points = obc.sk_points
        if len(stroke_points) == 0:
            # Empty/failed extraction. For robustness, return a dummy 1-node graph.
            # (Dataset/Training can choose to skip these samples.)
            if not self._empty_warned:
                print(f"Warning: No strokes in {image_path}")
                self._empty_warned = True
            img_h, img_w = obc.src_image.shape[:2]
            dummy_feat = np.zeros((1, 8), dtype=np.float32)
            dummy_adj = np.eye(1, dtype=np.float32)
            return GraphBuildResult(
                adj=dummy_adj,
                feat=dummy_feat,
                stroke_points=[],
                image_shape=(img_h, img_w),
                skeleton_nodes=np.ones((1,), dtype=np.float32),
                order_pos=np.ones((1,), dtype=np.float32),
                ink_components=count_ink_components(obc.thresh_image),
            )

        img_h, img_w = obc.src_image.shape[:2]
        feat = np.stack([self._compute_node_feature(s, img_h, img_w) for s in stroke_points], axis=0)

        n = len(stroke_points)
        adj = np.zeros((n, n), dtype=np.float32)
        bboxes = []
        for s in stroke_points:
            x0, y0, x1, y1 = self._safe_bbox(s)
            bboxes.append((x0 - self.bbox_expand, y0 - self.bbox_expand, x1 + self.bbox_expand, y1 + self.bbox_expand))

        # Geometry graph: endpoint contact or expanded-box overlap.
        for i in range(n):
            adj[i, i] = 1.0
            for j in range(i + 1, n):
                linked = self._endpoint_connected(stroke_points[i], stroke_points[j]) or self._bbox_intersects(
                    bboxes[i], bboxes[j]
                )
                if linked:
                    adj[i, j] = 1.0
                    adj[j, i] = 1.0

        # The vectorizer returns traced maximal paths in deterministic traversal
        # order. Consecutive paths supply the explicit A_ord relation.
        for i in range(max(n - 1, 0)):
            adj[i, i + 1] = 1.0
            adj[i + 1, i] = 1.0

        # Normalized-Laplacian Fiedler serialization over the complete graph.
        skeleton_nodes, order_pos = self._extract_skeleton_and_order(stroke_points, adj)

        return GraphBuildResult(
            adj=adj,
            feat=feat,
            stroke_points=stroke_points,
            image_shape=(img_h, img_w),
            skeleton_nodes=skeleton_nodes,
            order_pos=order_pos,
            ink_components=count_ink_components(obc.thresh_image),
        )

    @staticmethod
    def mask_graph_for_repair(
        full_adj: np.ndarray,
        full_feat: np.ndarray,
        drop_ratio: float,
        rng: Optional[np.random.Generator] = None,
    ):
        """
        Simulates damage by masking out nodes (strokes).
        Returns dictionary suitable for model input.
        """
        if rng is None:
            rng = np.random.default_rng()

        n = full_adj.shape[0]
        drop_num = int(max(1, round(n * float(drop_ratio)))) if n > 1 else 0
        drop_num = min(drop_num, max(n - 1, 0)) # Ensure at least one node remains
        
        perm = rng.permutation(n)
        drop_nodes = perm[:drop_num]

        known_mask = np.ones((n, 1), dtype=np.float32)
        known_mask[drop_nodes] = 0.0

        masked_feat = full_feat.copy()
        masked_feat[drop_nodes] = 0.0 # Zero out features of missing strokes

        masked_adj = full_adj.copy()
        # Remove connections to/from dropped nodes, but keep self-loops so graph isn't disconnected entirely in GNN?
        # Actually usually we want to mask edges too.
        masked_adj[drop_nodes, :] = 0.0
        masked_adj[:, drop_nodes] = 0.0
        # Restore self-loops for stability
        for idx in drop_nodes:
            masked_adj[idx, idx] = 1.0 

        return {
            "input_adj": masked_adj.astype(np.float32),
            "input_feat": masked_feat.astype(np.float32),
            "target_adj": full_adj.astype(np.float32),
            "target_feat": full_feat.astype(np.float32),
            "known_mask": known_mask.astype(np.float32),
        }
