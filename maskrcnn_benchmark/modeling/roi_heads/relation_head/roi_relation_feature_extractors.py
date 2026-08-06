# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
import torch
from torch import nn
from torch.nn import functional as F
import cv2
from maskrcnn_benchmark.modeling import registry
from maskrcnn_benchmark.modeling.backbone import resnet
from maskrcnn_benchmark.modeling.poolers import Pooler
from maskrcnn_benchmark.modeling.make_layers import group_norm
from maskrcnn_benchmark.modeling.make_layers import make_fc
from maskrcnn_benchmark.structures.boxlist_ops import boxlist_union, boxlist_intersection
from maskrcnn_benchmark.structures.bounding_box import BoxList
from maskrcnn_benchmark.modeling.roi_heads.box_head.roi_box_feature_extractors import make_roi_box_feature_extractor
from maskrcnn_benchmark.modeling.roi_heads.attribute_head.roi_attribute_feature_extractors import \
    make_roi_attribute_feature_extractor
import numpy as np
import math
from maskrcnn_benchmark.modeling.utils import cat
from maskrcnn_benchmark.config import cfg


def cal_line_length(point1, point2):
    """Calculate the length of line.

    Args:
        point1 (List): [x,y]
        point2 (List): [x,y]

    Returns:
        length (float)
    """
    return math.sqrt(
        math.pow(point1[0] - point2[0], 2) +
        math.pow(point1[1] - point2[1], 2))


def get_best_begin_point_single(coordinate):
    """Get the best begin point of the single polygon.

    Args:
        coordinate (List): [x1, y1, x2, y2, x3, y3, x4, y4, score]

    Returns:
        reorder coordinate (List): [x1, y1, x2, y2, x3, y3, x4, y4, score]
    """
    x1, y1, x2, y2, x3, y3, x4, y4, score = coordinate
    xmin = min(x1, x2, x3, x4)
    ymin = min(y1, y2, y3, y4)
    xmax = max(x1, x2, x3, x4)
    ymax = max(y1, y2, y3, y4)
    combine = [[[x1, y1], [x2, y2], [x3, y3], [x4, y4]],
               [[x2, y2], [x3, y3], [x4, y4], [x1, y1]],
               [[x3, y3], [x4, y4], [x1, y1], [x2, y2]],
               [[x4, y4], [x1, y1], [x2, y2], [x3, y3]]]
    dst_coordinate = [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]]
    force = 100000000.0
    force_flag = 0
    for i in range(4):
        temp_force = cal_line_length(combine[i][0], dst_coordinate[0]) \
                     + cal_line_length(combine[i][1], dst_coordinate[1]) \
                     + cal_line_length(combine[i][2], dst_coordinate[2]) \
                     + cal_line_length(combine[i][3], dst_coordinate[3])
        if temp_force < force:
            force = temp_force
            force_flag = i
    if force_flag != 0:
        pass
    return np.hstack(
        (np.array(combine[force_flag]).reshape(8), np.array(score)))


def get_best_begin_point(coordinates):
    """Get the best begin points of polygons.

    Args:
        coordinate (ndarray): shape(n, 9).

    Returns:
        reorder coordinate (ndarray): shape(n, 9).
    """
    coordinates = list(map(get_best_begin_point_single, coordinates.tolist()))
    coordinates = np.array(coordinates)
    return coordinates


def obb2poly_np_le90(obboxes):
    """Convert oriented bounding boxes to polygons.

    Args:
        obbs (ndarray): [x_ctr,y_ctr,w,h,angle,score]

    Returns:
        polys (ndarray): [x0,y0,x1,y1,x2,y2,x3,y3,score]
    """

    center, w, h, theta = np.split(np.array(obboxes.cpu()), (2, 3, 4), axis=-1)
    Cos, Sin = np.cos(theta), np.sin(theta)
    vector1 = np.concatenate([w / 2 * Cos, w / 2 * Sin], axis=-1)
    vector2 = np.concatenate([-h / 2 * Sin, h / 2 * Cos], axis=-1)
    point1 = center - vector1 - vector2
    point2 = center + vector1 - vector2
    point3 = center + vector1 + vector2
    point4 = center - vector1 + vector2
    polys = np.concatenate([point1, point2, point3, point4], axis=-1)
    polys = get_best_begin_point(polys)
    return torch.tensor(polys).float().cpu()


def obb2poly_le90(rboxes):
    """Convert oriented bounding boxes to polygons.

    Args:
        obbs (torch.Tensor): [x_ctr,y_ctr,w,h,angle]

    Returns:
        polys (torch.Tensor): [x0,y0,x1,y1,x2,y2,x3,y3]
    """
    if len(rboxes.tolist()) == 5:
        rboxes = torch.Tensor([rboxes.tolist()])
    N = rboxes.shape[0]
    if N == 0:
        return rboxes.new_zeros((rboxes.size(0), 8))
    x_ctr, y_ctr, width, height, angle = rboxes.select(1, 0), rboxes.select(
        1, 1), rboxes.select(1, 2), rboxes.select(1, 3), rboxes.select(1, 4)
    tl_x, tl_y, br_x, br_y = \
        -width * 0.5, -height * 0.5, \
        width * 0.5, height * 0.5
    rects = torch.stack([tl_x, br_x, br_x, tl_x, tl_y, tl_y, br_y, br_y],
                        dim=0).reshape(2, 4, N).permute(2, 0, 1)
    sin, cos = torch.sin(angle), torch.cos(angle)
    M = torch.stack([cos, -sin, sin, cos], dim=0).reshape(2, 2,
                                                          N).permute(2, 0, 1)
    polys = M.matmul(rects).permute(2, 1, 0).reshape(-1, N).transpose(1, 0)
    polys[:, ::2] += x_ctr.unsqueeze(1)
    polys[:, 1::2] += y_ctr.unsqueeze(1)
    return polys.contiguous()


def obb2poly_le90_batch(rboxes):
    """Convert oriented bounding boxes to polygons for batch input.

    Args:
        rboxes (torch.Tensor): Shape (nums, 5) representing [x_ctr, y_ctr, w, h, angle].

    Returns:
        polys (torch.Tensor): Shape (nums, 4, 2) representing [x0, y0, x1, y1, x2, y2, x3, y3].
    """
    N = rboxes.shape[0]
    if N == 0:
        return rboxes.new_zeros((rboxes.size(0), 4, 2)).cpu().numpy()

    x_ctr, y_ctr, width, height, angle = rboxes[:, 0], rboxes[:, 1], rboxes[:, 2], rboxes[:, 3], rboxes[:, 4]
    tl_x, tl_y, br_x, br_y = -width * 0.5, -height * 0.5, width * 0.5, height * 0.5

    rects = torch.stack([tl_x, br_x, br_x, tl_x, tl_y, tl_y, br_y, br_y], dim=0).reshape(2, 4, N).permute(2, 0, 1)
    sin, cos = torch.sin(angle), torch.cos(angle)
    M = torch.stack([cos, -sin, sin, cos], dim=0).reshape(2, 2, N).permute(2, 0, 1)

    polys = M.matmul(rects).permute(2, 1, 0).reshape(-1, N).transpose(1, 0)
    polys[:, ::2] += x_ctr.unsqueeze(1)
    polys[:, 1::2] += y_ctr.unsqueeze(1)

    return polys.contiguous().view(N, 4, 2).cpu().numpy()


def bbox2roi_HBB(bbox_list):
    """Convert a list of bboxes to roi format.

    Args:
        bbox_list (list[Tensor]): a list of bboxes corresponding to a batch
            of images.

    Returns:
        Tensor: shape (n, 5), [batch_ind, x1, y1, x2, y2]
    """
    rois_list = []
    for img_id, bboxes in enumerate(bbox_list):
        if bboxes.size(0) > 0:
            img_inds = bboxes.new_full((bboxes.size(0), 1), img_id)
            rois = torch.cat([img_inds, bboxes[:, :4]], dim=-1)
        else:
            rois = bboxes.new_zeros((0, 5))
        rois_list.append(rois)
    rois = torch.cat(rois_list, 0)
    return rois


@registry.ROI_RELATION_FEATURE_EXTRACTORS.register("RelationFeatureExtractor")
class RelationFeatureExtractor(nn.Module):
    """
    Heads for Motifs for relation triplet classification
    """

    def __init__(self, cfg, in_channels):
        super(RelationFeatureExtractor, self).__init__()
        self.cfg = cfg.clone()
        # should corresponding to obj_feature_map function in neural-motifs
        resolution = cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION
        pool_all_levels = cfg.MODEL.ROI_RELATION_HEAD.POOLING_ALL_LEVELS

        if cfg.MODEL.ATTRIBUTE_ON:
            self.feature_extractor = make_roi_box_feature_extractor(cfg, in_channels, half_out=True,
                                                                    cat_all_levels=pool_all_levels)
            self.att_feature_extractor = make_roi_attribute_feature_extractor(cfg, in_channels, half_out=True,
                                                                              cat_all_levels=pool_all_levels)
            self.out_channels = self.feature_extractor.out_channels * 2
        else:
            self.feature_extractor = make_roi_box_feature_extractor(cfg, in_channels, cat_all_levels=pool_all_levels)
            self.out_channels = self.feature_extractor.out_channels

        # separete spatial
        self.separate_spatial = self.cfg.MODEL.ROI_RELATION_HEAD.CAUSAL.SEPARATE_SPATIAL
        if self.separate_spatial:
            input_size = self.feature_extractor.resize_channels
            out_dim = self.feature_extractor.out_channels
            self.spatial_fc = nn.Sequential(*[make_fc(input_size, out_dim // 2), nn.ReLU(inplace=True),
                                              make_fc(out_dim // 2, out_dim), nn.ReLU(inplace=True),
                                              ])

        # union rectangle size
        self.rect_size = resolution * 4 - 1
        self.rect_conv = nn.Sequential(*[
            nn.Conv2d(2, in_channels // 2, kernel_size=7, stride=2, padding=3, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(in_channels // 2, momentum=0.01),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(in_channels // 2, in_channels, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(in_channels, momentum=0.01),
        ])

        self.type = cfg.Type
        # self.RS_Leap = cfg.RS_Leap
        if "OBB" in self.type:
            from mmrotate.core.bbox.transforms import rbbox2roi
            self.rbbox2roi = rbbox2roi
        elif "HBB" in self.type:
            self.rbbox2roi = bbox2roi_HBB

        # -------- Multi-view corridor (bridge) features --------
        mv_cfg = getattr(getattr(getattr(self.cfg, "MODEL", object()), "ROI_RELATION_HEAD", object()), "MULTI_VIEW", object())
        corr_cfg = getattr(mv_cfg, "CORRIDOR", object())
        mv_enable = bool(getattr(mv_cfg, "ENABLE", False))
        self.corridor_enable = mv_enable and bool(getattr(corr_cfg, "ENABLE", False))
        # Corridor geometry is fixed to the final ORC rule:
        # pair-oriented axis + OBB-pair length extension + OBB-pair adaptive width.
        self.corridor_axis_mode = "pair_oriented"
        self.corridor_length_mode = "obb_pair"
        self.corridor_width_mode = "obb_pair"
        self.corridor_width_min = 8.0
        self.corridor_width_max = 64.0
        self.corridor_width_size_scale = 1.0
        self.corridor_extra_scale = 0.5
        self.corridor_weight = float(getattr(corr_cfg, "WEIGHT", 1.0))
        self.corridor_fusion_mode = str(getattr(corr_cfg, "FUSION_MODE", "add")).lower()
        if self.corridor_fusion_mode not in {"add", "gated"}:
            self.corridor_fusion_mode = "add"
        self.corridor_branch_region = "corridor"
        self.corridor_auto_head_routing = bool(getattr(corr_cfg, "AUTO_HEAD_ROUTING", True))
        self.corridor_predictor = str(
            getattr(
                getattr(getattr(self.cfg, "MODEL", object()), "ROI_RELATION_HEAD", object()),
                "PREDICTOR",
                "",
            )
        )
        self.corridor_motif_use_predictor = bool(
            getattr(corr_cfg, "MOTIF_USE_PREDICTOR_CORRIDOR", False)
        )
        self.corridor_penet_use_predictor = bool(
            getattr(corr_cfg, "PENET_USE_PREDICTOR_CORRIDOR", False)
        )
        penet_cfg = getattr(
            getattr(getattr(self.cfg, "MODEL", object()), "ROI_RELATION_HEAD", object()),
            "PENET",
            object(),
        )
        self.corridor_penet_branch_add_rect = bool(
            getattr(penet_cfg, "CORRIDOR_BRANCH_ADD_RECT", False)
        )
        self.corridor_hetsgg_use_predictor = bool(
            getattr(corr_cfg, "HETSGG_USE_PREDICTOR_CORRIDOR", False)
        )
        het_cfg = getattr(
            getattr(getattr(self.cfg, "MODEL", object()), "ROI_RELATION_HEAD", object()),
            "HETSGG",
            object(),
        )
        het_stage = str(getattr(het_cfg, "CORRIDOR_FUSE_STAGE", "post_logits")).lower()
        self.corridor_hetsgg_late_route = (
            self.corridor_predictor == "HetSGG_Predictor"
            and het_stage not in {"none", "off", "disable", "disabled"}
        )
        self.corridor_apply_alpha_to_predictor_side = bool(
            getattr(corr_cfg, "APPLY_ALPHA_TO_PREDICTOR_SIDE", False)
        )
        if self.corridor_predictor == "RPCM":
            self.corridor_fusion_mode = "add"
            self.corridor_apply_alpha_to_predictor_side = True
        self.corridor_disable_on_patch = bool(
            getattr(corr_cfg, "DISABLE_ON_PATCH", False)
        )
        self.corridor_disable_on_fallback = bool(
            getattr(corr_cfg, "DISABLE_ON_FALLBACK", False)
        )
        # Some heads consume corridor more naturally after visual->semantic
        # projection. For them, even legacy "add" mode should keep corridor as
        # a separate branch instead of hard-writing union features in extractor.
        self.corridor_predictor_side_add = (
            (
                self.corridor_auto_head_routing
                and self.corridor_predictor in {"RPCM", "PrototypeEmbeddingNetwork"}
            )
            or (self.corridor_predictor == "RPCM")
            or (
                self.corridor_predictor == "PrototypeEmbeddingNetwork"
                and self.corridor_penet_use_predictor
            )
            or (
                self.corridor_predictor == "MotifPredictor"
                and self.corridor_motif_use_predictor
            )
            or (
                self.corridor_predictor == "HetSGG_Predictor"
                and (self.corridor_hetsgg_use_predictor or self.corridor_hetsgg_late_route)
            )
        ) and self.corridor_fusion_mode == "add"
        self.corridor_add_alpha_mode = str(getattr(corr_cfg, "ADD_ALPHA_MODE", "constant")).lower()
        if self.corridor_add_alpha_mode not in {"constant", "pair_scalar"}:
            self.corridor_add_alpha_mode = "constant"
        if self.corridor_predictor == "RPCM":
            self.corridor_add_alpha_mode = "pair_scalar"
        self.corridor_add_alpha = float(getattr(corr_cfg, "ADD_ALPHA", 1.0))
        self.corridor_add_alpha_min = float(getattr(corr_cfg, "ADD_ALPHA_MIN", 0.0))
        self.corridor_add_alpha_max = float(getattr(corr_cfg, "ADD_ALPHA_MAX", 2.0))
        if self.corridor_add_alpha_max < self.corridor_add_alpha_min:
            self.corridor_add_alpha_min, self.corridor_add_alpha_max = (
                self.corridor_add_alpha_max,
                self.corridor_add_alpha_min,
            )
        pair_alpha_hidden = int(getattr(corr_cfg, "PAIR_ALPHA_HIDDEN_DIM", 32))
        if self.corridor_add_alpha_mode == "pair_scalar":
            self.corridor_pair_alpha = nn.Sequential(
                nn.Linear(8, pair_alpha_hidden),
                nn.ReLU(inplace=True),
                nn.Linear(pair_alpha_hidden, 1),
                nn.Sigmoid(),
            )
    @staticmethod
    def _wrap_le90(angle):
        pi = float(math.pi)
        return torch.remainder(angle + pi / 2.0, pi) - pi / 2.0

    def _compute_corridor_axis_geometry_obb(self, head_boxes, tail_boxes):
        cx1, cy1 = head_boxes[:, 0], head_boxes[:, 1]
        cx2, cy2 = tail_boxes[:, 0], tail_boxes[:, 1]
        dx = cx2 - cx1
        dy = cy2 - cy1

        dist = torch.sqrt(dx * dx + dy * dy + 1e-6)
        mid_x = (cx1 + cx2) * 0.5
        mid_y = (cy1 + cy2) * 0.5

        a = self._wrap_le90(torch.atan2(dy, dx))

        w1 = head_boxes[:, 2].abs()
        h1 = head_boxes[:, 3].abs()
        w2 = tail_boxes[:, 2].abs()
        h2 = tail_boxes[:, 3].abs()
        t1 = head_boxes[:, 4]
        t2 = tail_boxes[:, 4]

        rel1 = self._wrap_le90(t1 - a)
        rel2 = self._wrap_le90(t2 - a)

        along1 = w1 * torch.abs(torch.cos(rel1)) + h1 * torch.abs(torch.sin(rel1))
        along2 = w2 * torch.abs(torch.cos(rel2)) + h2 * torch.abs(torch.sin(rel2))
        perp1 = w1 * torch.abs(torch.sin(rel1)) + h1 * torch.abs(torch.cos(rel1))
        perp2 = w2 * torch.abs(torch.sin(rel2)) + h2 * torch.abs(torch.cos(rel2))

        return {
            "dist": dist,
            "mid_x": mid_x,
            "mid_y": mid_y,
            "angle": a,
            "w1": w1,
            "h1": h1,
            "w2": w2,
            "h2": h2,
            "theta1": t1,
            "theta2": t2,
            "along1": along1,
            "along2": along2,
            "perp1": perp1,
            "perp2": perp2,
        }

    def _compute_corridor_width_obb(self, geom):
        base_width = 0.5 * (geom["perp1"] + geom["perp2"]) * float(self.corridor_width_size_scale)
        return base_width.clamp(min=float(self.corridor_width_min), max=float(self.corridor_width_max))

    def _build_corridor_pair_features_obb(self, head_proposal, tail_proposal):
        head_boxes = head_proposal.bbox
        tail_boxes = tail_proposal.bbox
        if head_boxes.numel() == 0:
            return head_boxes.new_zeros((0, 8))

        geom = self._compute_corridor_axis_geometry_obb(head_boxes, tail_boxes)
        img_w, img_h = head_proposal.size
        diag = max(math.sqrt(float(img_w) ** 2 + float(img_h) ** 2), 1.0)

        s1 = torch.maximum(geom["w1"], geom["h1"])
        s2 = torch.maximum(geom["w2"], geom["h2"])
        avg_scale = 0.5 * (s1 + s2)
        max_scale = torch.maximum(s1, s2)
        min_scale = torch.minimum(s1, s2)

        angle_pair = torch.abs(self._wrap_le90(geom["theta1"] - geom["theta2"])) / (math.pi / 2.0)
        axis_gap1 = torch.abs(self._wrap_le90(geom["theta1"] - geom["angle"])) / (math.pi / 2.0)
        axis_gap2 = torch.abs(self._wrap_le90(geom["theta2"] - geom["angle"])) / (math.pi / 2.0)

        pair_feats = torch.stack(
            [
                geom["dist"] / diag,
                avg_scale / diag,
                min_scale / (max_scale + 1e-6),
                0.5 * (geom["along1"] + geom["along2"]) / diag,
                0.5 * (geom["perp1"] + geom["perp2"]) / diag,
                angle_pair,
                axis_gap1,
                axis_gap2,
            ],
            dim=1,
        )
        return pair_feats

    def _compute_corridor_add_alpha(self, pair_alpha_inputs, feature_device, feature_dtype):
        if pair_alpha_inputs is None:
            return None
        if self.corridor_add_alpha_mode == "constant":
            return torch.full(
                (pair_alpha_inputs.shape[0], 1),
                float(self.corridor_add_alpha),
                device=feature_device,
                dtype=feature_dtype,
            )
        if self.corridor_add_alpha_mode == "pair_scalar" and hasattr(self, "corridor_pair_alpha"):
            raw_alpha = self.corridor_pair_alpha(pair_alpha_inputs.to(feature_device, dtype=feature_dtype))
            alpha_span = float(self.corridor_add_alpha_max - self.corridor_add_alpha_min)
            return float(self.corridor_add_alpha_min) + alpha_span * raw_alpha
        return None

    @staticmethod
    def _reshape_pair_scalar_like(alpha, feature):
        if alpha is None or feature is None:
            return None
        view_shape = [alpha.shape[0]] + [1] * (feature.dim() - 1)
        return alpha.view(*view_shape)

    def _build_corridor_proposal_obb(self, head_proposal, tail_proposal):
        """
        Build a thin rotated "corridor" box between subject/object centers (OBB only).
        Output format: (cx, cy, w, h, a) in radians, le90.
        """
        head_boxes = head_proposal.bbox
        tail_boxes = tail_proposal.bbox
        if head_boxes.numel() == 0:
            return BoxList(head_boxes.new_zeros((0, 5)), head_proposal.size, mode="xywha")

        geom = self._compute_corridor_axis_geometry_obb(head_boxes, tail_boxes)
        pi = float(math.pi)

        extra = 0.5 * (geom["along1"] + geom["along2"]) * float(self.corridor_extra_scale)
        length = (geom["dist"] + extra).clamp(min=1.0)
        width = self._compute_corridor_width_obb(geom)

        w = length
        h = width

        # keep le90 convention roughly: enforce w >= h
        swap = w < h
        w2 = torch.where(swap, h, w)
        h2 = torch.where(swap, w, h)
        a2 = torch.where(swap, geom["angle"] + pi / 2.0, geom["angle"])
        a2 = torch.remainder(a2 + pi / 2.0, pi) - pi / 2.0

        corridor = torch.stack([geom["mid_x"], geom["mid_y"], w2, h2, a2], dim=1)
        return BoxList(corridor, head_proposal.size, mode="xywha")

    def _build_corridor_branch_proposal(self, head_proposal, tail_proposal, union_proposal):
        if "OBB" in self.type:
            return self._build_corridor_proposal_obb(head_proposal, tail_proposal)
        return union_proposal.copy()

    @staticmethod
    def _proposal_field_any_true(proposals, field_name):
        for proposal in proposals:
            if not proposal.has_field(field_name):
                continue
            try:
                field = proposal.get_field(field_name)
                if torch.is_tensor(field):
                    if field.numel() > 0 and bool(field.any().item()):
                        return True
                elif bool(field):
                    return True
            except Exception:
                continue
        return False

    def _is_fallback_branch(self, proposals):
        return self._proposal_field_any_true(proposals, "is_fallback_branch")

    def _corridor_enabled_for_branch(self, proposals):
        if not self.corridor_enable:
            return False
        is_fallback = self._is_fallback_branch(proposals)
        if is_fallback and self.corridor_disable_on_fallback:
            return False
        if (not is_fallback) and self.corridor_disable_on_patch:
            return False
        return True

    def encoder_box(self, head_proposal, tail_proposal):
        bsize = 27

        assert tail_proposal.bbox.shape[-1] == 5
        head_boxes = head_proposal.bbox
        tail_boxes = tail_proposal.bbox

        h_cx, h_cy = np.array(head_boxes[:, 0].cpu()), np.array(head_boxes[:, 1].cpu())
        t_cx, t_cy = np.array(tail_boxes[:, 0].cpu()), np.array(tail_boxes[:, 1].cpu())

        # head_boxes1 = copy.deepcopy(head_boxes)
        # tail_boxes1 = copy.deepcopy(tail_boxes)
        # h_poly = np.array([obb2poly_le90(box)[0] for box in head_boxes]).reshape((-1, 4, 2))
        # t_poly = np.array([obb2poly_le90(box)[0] for box in tail_boxes]).reshape((-1, 4, 2))
        # h_poly = np.array(obb2poly_le90_batch(head_boxes))
        # t_poly = np.array(obb2poly_le90_batch(tail_boxes))
        h_poly = obb2poly_le90_batch(head_boxes)
        t_poly = obb2poly_le90_batch(tail_boxes)

        '''
        h_poly[0][0][0]
        tensor([16.4138, 10.7253, 16.5100, 10.8948, 16.3681, 10.9753, 16.2719, 10.8059])
        h_poly1[0]
        array([[16.4138, 10.7253],
            [16.51  , 10.8948],
            [16.3681, 10.9753],
            [16.2719, 10.8059]], dtype=float32)
        '''

        h_x = np.where(h_poly[:, :, 0] <= h_cx[:, None], np.floor(h_poly[:, :, 0]), np.ceil(h_poly[:, :, 0]))
        h_y = np.where(h_poly[:, :, 1] <= h_cy[:, None], np.floor(h_poly[:, :, 1]), np.ceil(h_poly[:, :, 1]))
        h_1 = np.stack((h_x, h_y), axis=-1).astype(int)

        t_x = np.where(t_poly[:, :, 0] <= t_cx[:, None], np.floor(t_poly[:, :, 0]), np.ceil(t_poly[:, :, 0]))
        t_y = np.where(t_poly[:, :, 1] <= t_cy[:, None], np.floor(t_poly[:, :, 1]), np.ceil(t_poly[:, :, 1]))
        t_1 = np.stack((t_x, t_y), axis=-1).astype(int)

        # ''' plot v1
        # head_rect = torch.zeros((len(h_1), self.rect_size, self.rect_size))
        # tail_rect = torch.zeros((len(t_1), self.rect_size, self.rect_size))
        head_rect = torch.zeros((len(h_1), bsize, bsize))
        tail_rect = torch.zeros((len(t_1), bsize, bsize))

        for i in range(len(h_1)):
            head_rect[i] = torch.tensor(cv2.fillPoly(np.zeros((bsize, bsize)), [h_1[i]], 1))
            tail_rect[i] = torch.tensor(cv2.fillPoly(np.zeros((bsize, bsize)), [t_1[i]], 1))
        head_rect = head_rect.float()
        tail_rect = tail_rect.float()

        # '''
        # head_rect = fill_poly_tensor(h_1, self.rect_size).float()
        # tail_rect = fill_poly_tensor(t_1, self.rect_size).float()

        return head_rect, tail_rect

    def compute_weight_uni_vis_data(self, fea):

        wei_data = F.softmax(self.liner(fea), 1) * 30  # torch.mean(self.data1)  # self.liner(fea)
        return wei_data

    def forward(self, x, proposals, rel_pair_idxs=None, OBj=None):
        device = x[0].device
        corridor_enabled_this_branch = self._corridor_enabled_for_branch(proposals)
        union_proposals = []
        corridor_proposals = [] if (corridor_enabled_this_branch and ("OBB" in self.type)) else None
        corridor_alpha_inputs = [] if (corridor_proposals is not None and self.corridor_add_alpha_mode == "pair_scalar") else None
        rect_inputs = []
        total_num_rel = sum(len(rel_pair_idx) for rel_pair_idx in rel_pair_idxs)

        if total_num_rel == 0:
            if self.separate_spatial:
                empty_spatial = torch.zeros(0, self.spatial_fc[-1].out_features, device=device)
                empty_region = torch.zeros(0, self.feature_extractor.out_channels, device=device)
                return (empty_region, empty_spatial)
            else:
                return torch.zeros(0, self.feature_extractor.out_channels, device=device)
        for proposal, rel_pair_idx in zip(proposals, rel_pair_idxs):
            if len(rel_pair_idx) == 0:
                continue
            head_proposal = proposal[rel_pair_idx[:, 0]]
            tail_proposal = proposal[rel_pair_idx[:, 1]]

            if "OBB" in self.type:
                union_proposal = boxlist_union(head_proposal, tail_proposal, flag2=True)
            else:
                union_proposal = boxlist_union(head_proposal, tail_proposal)

            union_proposals.append(union_proposal)
            if corridor_proposals is not None:
                corridor_proposals.append(
                    self._build_corridor_branch_proposal(head_proposal, tail_proposal, union_proposal)
                )
                if corridor_alpha_inputs is not None:
                    corridor_alpha_inputs.append(self._build_corridor_pair_features_obb(head_proposal, tail_proposal))

            num_rel = len(rel_pair_idx)
            dummy_x_range = torch.arange(self.rect_size, device=device).view(1, 1, -1).expand(num_rel, self.rect_size,
                                                                                              self.rect_size)
            dummy_y_range = torch.arange(self.rect_size, device=device).view(1, -1, 1).expand(num_rel, self.rect_size,
                                                                                              self.rect_size)
            if "OBB" in self.type:
                head_proposal = head_proposal.resize((self.rect_size, self.rect_size), RS=True)
                tail_proposal = tail_proposal.resize((self.rect_size, self.rect_size), RS=True)
            else:
                head_proposal = head_proposal.resize((self.rect_size, self.rect_size))
                tail_proposal = tail_proposal.resize((self.rect_size, self.rect_size))

            if "OBB" in self.type:
                head_rect, tail_rect = self.encoder_box(head_proposal, tail_proposal)
            else:
                head_rect = ((dummy_x_range >= head_proposal.bbox[:,0].floor().view(-1,1,1).long()) & \
                            (dummy_x_range <= head_proposal.bbox[:,2].ceil().view(-1,1,1).long()) & \
                            (dummy_y_range >= head_proposal.bbox[:,1].floor().view(-1,1,1).long()) & \
                            (dummy_y_range <= head_proposal.bbox[:,3].ceil().view(-1,1,1).long())).float()
                tail_rect = ((dummy_x_range >= tail_proposal.bbox[:,0].floor().view(-1,1,1).long()) & \
                            (dummy_x_range <= tail_proposal.bbox[:,2].ceil().view(-1,1,1).long()) & \
                            (dummy_y_range >= tail_proposal.bbox[:,1].floor().view(-1,1,1).long()) & \
                            (dummy_y_range <= tail_proposal.bbox[:,3].ceil().view(-1,1,1).long())).float()



            rect_input = torch.stack((head_rect, tail_rect), dim=1).to(device)
            rect_inputs.append(rect_input)

        if len(rect_inputs) == 0:
            if self.separate_spatial:
                empty_spatial = torch.zeros(0, self.spatial_fc[-1].out_features, device=device)

                empty_region = torch.zeros(0, self.feature_extractor.out_channels, device=device)
                return (empty_region, empty_spatial)
            else:
                return torch.zeros(0, self.feature_extractor.out_channels, device=device)

        rect_inputs = torch.cat(rect_inputs, dim=0)
        if rect_inputs.shape[0] == 0:
            if self.separate_spatial:
                empty_spatial = torch.zeros(0, self.spatial_fc[-1].out_features, device=device)
                empty_region = torch.zeros(0, self.feature_extractor.out_channels, device=device)
                return (empty_region, empty_spatial)
            else:
                return torch.zeros(0, self.feature_extractor.out_channels, device=device)

        rect_features = self.rect_conv(rect_inputs)
        if "OBB" in self.type or "HBB" in self.type:
            assert OBj is not None
            rbox = []
            for kk in range(len(union_proposals)):
                rbox.append(union_proposals[kk].bbox)
            rois = self.rbbox2roi(rbox).to(device)
            union_vis_features = OBj._bbox_forward(x, rois, flag=True)

            corridor_vis_features = None
            if corridor_proposals is not None and len(corridor_proposals) == len(union_proposals):
                try:
                    rbox_corr = [corridor_proposals[kk].bbox for kk in range(len(corridor_proposals))]
                    rois_corr = self.rbbox2roi(rbox_corr).to(device)
                    corridor_vis_features = OBj._bbox_forward(x, rois_corr, flag=True)
                except Exception:
                    corridor_vis_features = None

        else:
            union_vis_features = self.feature_extractor.pooler(x, union_proposals)
            corridor_vis_features = None

        corridor_branch_features = None
        corridor_alpha_scalar = None
        if (
            corridor_vis_features is not None
            and self.corridor_add_alpha_mode in {"constant", "pair_scalar"}
        ):
            if self.corridor_add_alpha_mode == "constant":
                pair_alpha_inputs = union_vis_features.new_zeros((corridor_vis_features.shape[0], 1))
            else:
                pair_alpha_inputs = cat(corridor_alpha_inputs, dim=0) if corridor_alpha_inputs else None
            corridor_alpha_scalar = self._compute_corridor_add_alpha(
                pair_alpha_inputs,
                corridor_vis_features.device,
                corridor_vis_features.dtype,
            )
        if self.separate_spatial:
            if corridor_vis_features is not None:
                corridor_scale = self._reshape_pair_scalar_like(corridor_alpha_scalar, corridor_vis_features)
                if corridor_scale is not None:
                    corridor_vis_features = corridor_scale * corridor_vis_features
                union_vis_features = union_vis_features + float(self.corridor_weight) * corridor_vis_features
            region_features = self.feature_extractor.forward_without_pool(union_vis_features)
            spatial_features = self.spatial_fc(rect_features.view(rect_features.size(0), -1))
            union_features = (region_features, spatial_features)
        else:
            merge_input = union_vis_features + rect_features
            route_predictor_side_add = corridor_vis_features is not None and self.corridor_predictor_side_add
            if corridor_vis_features is not None and self.corridor_fusion_mode == "add" and not route_predictor_side_add:
                corridor_scale = self._reshape_pair_scalar_like(corridor_alpha_scalar, corridor_vis_features)
                if corridor_scale is not None:
                    corridor_vis_features = corridor_scale * corridor_vis_features
                merge_input = merge_input + float(self.corridor_weight) * corridor_vis_features

            if (
                corridor_vis_features is not None
                and self.corridor_apply_alpha_to_predictor_side
                and (self.corridor_fusion_mode == "gated" or route_predictor_side_add)
            ):
                corridor_scale = self._reshape_pair_scalar_like(corridor_alpha_scalar, corridor_vis_features)
                if corridor_scale is not None:
                    corridor_vis_features = corridor_scale * corridor_vis_features

            if "OBB" in self.type or "HBB" in self.type:
                union_features = OBj.bbox_head(merge_input, flag=True)
                if corridor_vis_features is not None and (self.corridor_fusion_mode == "gated" or route_predictor_side_add):
                    corridor_branch_input = corridor_vis_features
                    if (
                        self.corridor_predictor == "PrototypeEmbeddingNetwork"
                        and self.corridor_penet_branch_add_rect
                    ):
                        corridor_branch_input = corridor_branch_input + rect_features
                    corridor_branch_features = OBj.bbox_head(corridor_branch_input, flag=True)
            else:
                union_features = self.feature_extractor.forward_without_pool(
                    merge_input)  # (total_num_rel, out_channels)
                if corridor_vis_features is not None and (self.corridor_fusion_mode == "gated" or route_predictor_side_add):
                    corridor_branch_input = corridor_vis_features
                    if (
                        self.corridor_predictor == "PrototypeEmbeddingNetwork"
                        and self.corridor_penet_branch_add_rect
                    ):
                        corridor_branch_input = corridor_branch_input + rect_features
                    corridor_branch_features = self.feature_extractor.forward_without_pool(corridor_branch_input)

        if self.cfg.MODEL.ATTRIBUTE_ON:
            union_att_features = self.att_feature_extractor.pooler(x, union_proposals)
            union_features_att = union_att_features + rect_features
            union_features_att = self.att_feature_extractor.forward_without_pool(union_features_att)
            union_features = torch.cat((union_features, union_features_att), dim=-1)
            if corridor_branch_features is not None:
                corridor_branch_features = torch.cat(
                    (corridor_branch_features, torch.zeros_like(union_features_att)), dim=-1
                )

        if (
            (not self.separate_spatial)
            and corridor_branch_features is not None
            and (self.corridor_fusion_mode == "gated" or self.corridor_predictor_side_add)
        ):
            corridor_bundle = {
                "type": "corridor_bundle",
                "main": union_features,
                "corridor": corridor_branch_features,
                "fusion_mode": self.corridor_fusion_mode,
                "weight": float(self.corridor_weight),
            }
            if (
                self.corridor_predictor == "PrototypeEmbeddingNetwork"
                and corridor_alpha_scalar is not None
            ):
                corridor_bundle["pair_alpha"] = corridor_alpha_scalar
            return corridor_bundle

        return union_features


def make_roi_relation_feature_extractor(cfg, in_channels):
    func = registry.ROI_RELATION_FEATURE_EXTRACTORS[
        cfg.MODEL.ROI_RELATION_HEAD.FEATURE_EXTRACTOR
    ]
    return func(cfg, in_channels)



