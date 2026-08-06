# -*- coding: utf-8 -*-
# Copyright (c) OpenMMLab. All rights reserved.
import copy
import math
import os
import warnings
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy

import cv2
import numpy as np
import swanlab
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from mmcv.ops import RoIAlignRotated, box_iou_rotated
from mmdet.core.bbox.iou_calculators import bbox_overlaps
from mmdet.datasets.pipelines.transforms import Resize
from mmdet.utils import get_device
from mmrotate.core import obb2poly
from mmrotate.models.builder import ROTATED_DETECTORS, build_backbone, build_head, build_neck
from mmrotate.models.detectors.img_split_bridge_tools import *
from torch.utils.checkpoint import checkpoint

from maskrcnn_benchmark.modeling.detector.relation_window_policy import (
    select_relation_window_indices,
)
from maskrcnn_benchmark.structures.bounding_box import BoxList
from maskrcnn_benchmark.structures.boxlist_ops import boxlist_iou

POS = [48, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47]

class RResize(Resize):
    """Resize images & rotated bbox Inherit Resize pipeline class to handle
    rotated bboxes.

    Args:
        img_scale (tuple or list[tuple]): Images scales for resizing.
        multiscale_mode (str): Either "range" or "value".
        ratio_range (tuple[float]): (min_ratio, max_ratio).
    """

    def __init__(self,
                 img_scale=None,
                 multiscale_mode='range',
                 ratio_range=None):
        super(RResize, self).__init__(
            img_scale=img_scale,
            multiscale_mode=multiscale_mode,
            ratio_range=ratio_range,
            keep_ratio=True)

    def _resize_bboxes(self, results):
        """Resize bounding boxes with ``results['scale_factor']``."""
        for key in results.get('bbox_fields', []):
            bboxes = results[key]
            orig_shape = bboxes.shape
            bboxes = bboxes.reshape((-1, 5))
            w_scale, h_scale, _, _ = results['scale_factor']
            bboxes[:, 0] *= w_scale
            bboxes[:, 1] *= h_scale
            bboxes[:, 2:4] *= np.sqrt(w_scale * h_scale)
            results[key] = bboxes.reshape(orig_shape)

RZ = RResize(img_scale=(1024,1024))

def hs(pathches_cls_scores, p_keeps):
    all_cls = [item for sublist in pathches_cls_scores for item in sublist]

    mer_cls_scores = []
    for cls_id in np.arange(48):
        cls_part = [all_cls[pp][cls_id].reshape((1, 49)) if all_cls[pp][cls_id].ndim == 1
                    else all_cls[pp][cls_id].reshape((1,49,5)) if all_cls[pp][cls_id].shape == (49, 5)
                    else all_cls[pp][cls_id]
                    for pp in np.arange(len(all_cls)) if len(all_cls[pp][cls_id]) != 0]
        mer_cls_scores.append(np.concatenate(cls_part, axis=0) if cls_part else [])


    new_mer_cls_scores = []
    for ck1,ck2 in zip(mer_cls_scores,p_keeps):
        if len(ck1) == 0:
            new_mer_cls_scores.append([])
        else:
            if len(ck2) == 1:
                new_mer_cls_scores.append(np.expand_dims(ck1[ck2], axis=0))
            else:
                new_mer_cls_scores.append(ck1[ck2])

    return new_mer_cls_scores



def hs_all(all_scores, all_keeps):
    mer_cls_scores = []
    for cls_id in np.arange(48):
        cls_part = [all_scores[pp][cls_id].reshape((1, 49)) if all_scores[pp][cls_id].ndim == 1
                    else all_scores[pp][cls_id].reshape((1,49,5)) if all_scores[pp][cls_id].shape == (49, 5)
                    else all_scores[pp][cls_id]
                    for pp in np.arange(len(all_scores)) if len(all_scores[pp][cls_id]) != 0]
        mer_cls_scores.append(np.concatenate(cls_part, axis=0) if cls_part else [])


    new_mer_cls_scores = []
    for ck1,ck2 in zip(mer_cls_scores,all_keeps):
        if len(ck1) == 0:
            new_mer_cls_scores.append([])
        else:
            if len(ck2) == 1:
                new_mer_cls_scores.append(np.expand_dims(ck1[ck2], axis=0))
            else:
                new_mer_cls_scores.append(ck1[ck2])

    return new_mer_cls_scores






def resize_bboxes_len6(bboxes_out,each_class,scale):
    """Resize bounding boxes with scales."""

    for i in range(len(bboxes_out)):
        box_out=bboxes_out[i]
        each_class_tmp = each_class[i]
        w_scale = scale
        h_scale = scale
        box_out[:, 0] *= w_scale
        box_out[:, 1] *= h_scale
        box_out[:, 2:4] *= np.sqrt(w_scale * h_scale)

        if len(each_class_tmp) != 0:
            each_class_tmp[:,:, 0] *= w_scale
            each_class_tmp[:,:, 1] *= h_scale
            each_class_tmp[:,:, 2:4] *= np.sqrt(w_scale * h_scale)


    return bboxes_out



def FullImageCrop(self, imgs, bboxes, labels, patch_shape,
                  gaps,
                  jump_empty_patch=False,
                  mode='train'):
    """
    Args:
        imgs (Tensor): Input images of shape (N, C, H, W).
            Typically these should be mean centered and std scaled.
        bboxes (list[Tensor]): Each item are the truth boxes for each
            image in [tl_x, tl_y, br_x, br_y] format.
        labels (list[Tensor]): Class indices corresponding to each box
    Returns:
        dict[str, Tensor]: A dictionary of loss components.
    """
    out_imgs = []
    out_bboxes = []
    out_labels = []
    out_metas = []
    device = get_device()
    img_rate_thr = 0.6
    iof_thr = 0.1
    padding_value = [0.0081917211329, -0.004901960784, 0.0055655449953]
















    p_imgs = []
    p_metas = []
    img = imgs.cpu().squeeze(0)
    info = dict()
    info['labels'] = np.array(torch.tensor([], device='cpu'))
    info['ann'] = {'bboxes': {}}
    info['width'] = img.shape[2]
    info['height'] = img.shape[1]

    sizes = [patch_shape[0]]
    windows = get_sliding_window(info, sizes, gaps, img_rate_thr)
    patchs, patch_infos = crop_img_withoutann(info, windows, img,
                                                no_padding=False,
                                                padding_value=padding_value)

    del img





    x_starts = torch.tensor([info['x_start'] for info in patch_infos], device=device)
    y_starts = torch.tensor([info['y_start'] for info in patch_infos], device=device)
    patch_shapes = [patch_shape for _ in patch_infos]
    img_shapes = [patch_shape for _ in patch_infos]
    scale_factors = [1 for _ in patch_infos]

    p_metas = [{'x_start': x, 'y_start': y, 'shape': s, 'img_shape': i, 'scale_factor': f}
            for x, y, s, i, f in zip(x_starts, y_starts, patch_shapes, img_shapes, scale_factors)]

    p_imgs = [patch for patch in patchs]

    out_imgs.append(p_imgs)
    out_metas.append(p_metas)

    return out_imgs, out_metas


def list2tensor(img_lists):
    '''
    images: list of list of tensor images
    '''
    inputs = []
    for img in img_lists:
        inputs.append(img.cpu())
    inputs = torch.stack(inputs, dim=0).cpu()
    return inputs


def relocate(idx, local_bboxes, each_class, patch_meta):

    meta = patch_meta[idx]
    top = meta['y_start']
    left = meta['x_start']

    for in_class in range(len(local_bboxes)):
        local_bboxes_tmp = local_bboxes[in_class]
        each_class_tmp = each_class[in_class]

        if len(local_bboxes_tmp) != 0:
            local_bboxes_tmp[:, 0] += float(left)
            local_bboxes_tmp[:, 1] += float(top)

        if len(each_class_tmp) != 0:
          each_class_tmp[:, :, 0] += float(left)
          each_class_tmp[:, :, 1] += float(top)



    return

def letterbox_resize_tensor(img_1chw, dst_size, padding_value=0.0):
    """Resize an image tensor with aspect-ratio padding and return its transform metadata."""
    assert img_1chw.dim() == 4 and img_1chw.size(0) == 1
    _, _, H, W = img_1chw.shape
    dst = int(dst_size)


    scale = min(dst / float(H), dst / float(W))
    new_h = max(1, int(round(H * scale)))
    new_w = max(1, int(round(W * scale)))


    resized = F.interpolate(img_1chw, size=(new_h, new_w), mode='bilinear', align_corners=False)


    pad_h = dst - new_h
    pad_w = dst - new_w
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left


    out = F.pad(
        resized, (pad_left, pad_right, pad_top, pad_bottom),
        mode='constant', value=float(padding_value)
    )

    meta = {
        "scale": float(scale),
        "pad_left": int(pad_left),
        "pad_top": int(pad_top),
        "dst_size": int(dst),
        "ori_w": int(W),
        "ori_h": int(H),
    }
    return out, meta







def Collect_Global(g_img_infos, img_metas, length_thr):
    g_gt_boxes = []
    g_gt_labels = []

    for idx in range(len(g_img_infos)):
        g_gt_boxes.append(g_img_infos[idx]['gt_box'].squeeze(0))
        g_gt_labels.append(g_img_infos[idx]['labels'].squeeze(0))
        g_img_infos[idx]['img_shape'] = img_metas[0]['img_shape']
        g_img_infos[idx]['pad_shape'] = img_metas[0]['pad_shape']
        g_img_infos[idx]['scale_factor'] = 1.0



    g_gt_boxes, g_gt_labels=filter_small_ann(g_gt_boxes, g_gt_labels, length_thr, g_img_infos)

    return g_gt_boxes, g_gt_labels, g_img_infos


def filter_small_ann(gt_bboxes, gt_labels, length_thr, g_img_infos=None):


    gt_bboxes_global = []
    gt_labels_global = []
    gt_bboxes_global_ignore = []
    gt_labels_global_ignore = []

    for gt, (bbox, label) in enumerate(zip(gt_bboxes, gt_labels)):
        tmp_boxes = gt_bboxes[gt].clone()

        gt_prepare = torch.zeros((0, 5), device=tmp_boxes.device)
        gt_label_prepare = torch.tensor([], device=tmp_boxes.device)

        mask = (tmp_boxes[:, 2] < length_thr) & (tmp_boxes[:, 3] < length_thr)

        tmp_boxes_out_ignore = tmp_boxes[mask]
        keeps_ignore = torch.nonzero(mask).squeeze(1)
        tmp_boxes_out = tmp_boxes[~mask]
        keeps = torch.nonzero(~mask).squeeze(1)

        tmp_labels_out = label[keeps]
        tmp_labels_out_ignore = label[keeps_ignore]

        if len(tmp_boxes_out) < 1:
            gt_bboxes_global.append(gt_prepare)
            gt_labels_global.append(gt_label_prepare)
        else:
            gt_bboxes_global.append(tmp_boxes_out)
            gt_labels_global.append(tmp_labels_out)

        gt_bboxes_global_ignore.append(tmp_boxes_out_ignore)
        gt_labels_global_ignore.append(tmp_labels_out_ignore)
    return gt_bboxes_global, gt_labels_global

class GlobalEntityMemoryEncoder(nn.Module):
    def __init__(self, embed_dim=4096, nhead=8, num_layers=4, input_feat_dim=256):
        super().__init__()
        self.embed_dim = embed_dim


        self.visual_projection = nn.Sequential(
            nn.Linear(input_feat_dim * 7 * 7, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, embed_dim)
        )


        self.geo_encoder = nn.Sequential(
            nn.Linear(5, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, embed_dim)
        )


        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)


        self.roi_extractor = RoIAlignRotated(
            output_size=(7, 7),
            spatial_scale=1.0 / 32.0,
            sampling_ratio=2,
            aligned=True, clockwise=True
        )

    def forward(self, p5_feat, global_boxes_ori, letterbox_meta):
        """Encode global object regions into contextual memory vectors."""
        N = global_boxes_ori.size(0)
        device = p5_feat.device


        scale = letterbox_meta['scale']
        p_left = letterbox_meta['pad_left']
        p_top = letterbox_meta['pad_top']

        boxes_in_letterbox = global_boxes_ori.clone()
        boxes_in_letterbox[:, 0] = global_boxes_ori[:, 0] * scale + p_left
        boxes_in_letterbox[:, 1] = global_boxes_ori[:, 1] * scale + p_top
        boxes_in_letterbox[:, 2] = global_boxes_ori[:, 2] * scale
        boxes_in_letterbox[:, 3] = global_boxes_ori[:, 3] * scale




        if 'dst_size' in letterbox_meta:
            dst_size = float(letterbox_meta['dst_size'])
            feat_w = float(p5_feat.size(-1))
            if feat_w > 0:
                stride = dst_size / feat_w

                if hasattr(self.roi_extractor, "spatial_scale"):
                    self.roi_extractor.spatial_scale = 1.0 / float(stride)


        batch_inds = torch.zeros((N, 1), device=device, dtype=boxes_in_letterbox.dtype)
        roi_input = torch.cat([batch_inds, boxes_in_letterbox], dim=1)
        roi_feats = self.roi_extractor(p5_feat, roi_input)
        visual_embed = self.visual_projection(roi_feats.view(N, -1))


        norm_geo = boxes_in_letterbox.clone()
        norm_geo[:, 0] /= letterbox_meta['dst_size']
        norm_geo[:, 1] /= letterbox_meta['dst_size']
        norm_geo[:, 2] /= letterbox_meta['dst_size']
        norm_geo[:, 3] /= letterbox_meta['dst_size']
        geo_embed = self.geo_encoder(norm_geo)



        combined = visual_embed + geo_embed


        combined = combined.unsqueeze(1)



        if self.training:

            def custom_forward(x):
                return self.transformer_encoder(x)


            memory_vectors = checkpoint(self.transformer_encoder, combined)
        else:
            memory_vectors = self.transformer_encoder(combined)

        memory_vectors = memory_vectors.squeeze(1)
        return memory_vectors.view(N, self.embed_dim)


def resize_boxlist_to_target_image_size(boxlist, target_size_wh, RS_mode=False):
    """Map a BoxList from its source image size to the requested target size."""
    if boxlist.size == target_size_wh:
        return boxlist


    return boxlist.resize(target_size_wh, RS=RS_mode, val=False)

@ROTATED_DETECTORS.register_module()
class RotatedTwoStageDetector_Mul(nn.Module):
    """Base class for rotated two-stage detectors.

    Two-stage detectors typically consisting of a region proposal network and a
    task-specific regression head.
    """

    def __init__(self,
                 backbone=None,
                 neck=None,
                 rpn_head=None,
                 roi_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 pretrained=None,
                 init_cfg=None,
                 ori_cfg= None,
                 context_method=False):
        super(RotatedTwoStageDetector_Mul, self).__init__()
        self.version = 'le90'
        if pretrained:
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            backbone.pretrained = pretrained

        self.backbone = build_backbone(backbone)
        self.backbone_d2=build_backbone(backbone)

        ori_cfg  =  ori_cfg if  ori_cfg else init_cfg
        self.ori_cfg = ori_cfg if  ori_cfg else init_cfg

        if neck is not None:
            self.neck = build_neck(neck)
            self.neck_d2 = build_neck(neck)


        if rpn_head is not None:
            rpn_train_cfg = train_cfg.rpn if train_cfg is not None else None
            rpn_head_ = rpn_head.copy()
            rpn_head_.update(train_cfg=rpn_train_cfg, test_cfg=test_cfg.rpn)

            self.rpn_head = build_head(rpn_head_)
            self.rpn_head_d2 = build_head(rpn_head_)

        from maskrcnn_benchmark.modeling.roi_heads.roi_heads import build_roi_heads
        self.roi_heads = build_roi_heads(ori_cfg, ori_cfg.MODEL.RESNETS.BACKBONE_OUT_CHANNELS)

        if roi_head is not None:
            rcnn_train_cfg = train_cfg.rcnn if train_cfg is not None else None
            roi_head.update(train_cfg=rcnn_train_cfg)
            roi_head.update(test_cfg=test_cfg.rcnn)
            roi_head.pretrained = pretrained

            self.roi_head = build_head(roi_head)
            self.roi_head_d2 = build_head(roi_head)


        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        if self.ori_cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX and self.ori_cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
                self.tasks = "Predcls"
        elif self.ori_cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX and not self.ori_cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
                self.tasks = "Sgcls"
        elif not self.ori_cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX and not self.ori_cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
                self.tasks = "Sgdets"


        self.all_extract_feat = [self.extract_feat, self.extract_feat_d2]
        self.all_RPN = [self.rpn_head, self.rpn_head_d2]
        self.all_ROI = [self.roi_head, self.roi_head_d2]


        print("Context learning is DISABLED and removed from the patch pipeline.")




        self.global_entity_encoder = None
        if self._needs_global_awareness_modules():
            print("Initializing Global Awareness Modules...")
            gm_cfg = getattr(getattr(self.ori_cfg, "PATCHING", object()), "GLOBAL_MEMORY", object())
            gm_embed_dim = int(getattr(gm_cfg, "EMBED_DIM", 4096))
            self.global_entity_encoder = GlobalEntityMemoryEncoder(embed_dim=gm_embed_dim)
        else:
            print("Skipping Global Awareness Modules initialization.")


        self.roi_head.bbox_head.feat_return_pre_relu = True








    def _is_gtbox_relation_task(self):
        return getattr(self, "tasks", "") in ("Predcls", "Sgcls")

    def _use_gtbox_fallback_all_pairs_universe(self):
        try:
            cfg_fb = getattr(getattr(self.ori_cfg, "PATCHING", object()), "FALLBACK", object())
            enabled = bool(getattr(cfg_fb, "PREDCLS_USE_ALL_PAIRS_UNIVERSE", False))
        except Exception:
            enabled = False
        return bool(enabled) and self._is_gtbox_relation_task()

    def _use_sgdet_fallback_all_pairs_universe(self):
        try:
            cfg_fb = getattr(getattr(self.ori_cfg, "PATCHING", object()), "FALLBACK", object())
            enabled = bool(getattr(cfg_fb, "SGDET_USE_ALL_PAIRS_UNIVERSE", False))
        except Exception:
            enabled = False
        return bool(enabled) and (getattr(self, "tasks", "") == "Sgdets")

    def _get_fallback_topk_params(self):
        try:
            cfg_fb = getattr(getattr(self.ori_cfg, "PATCHING", object()), "FALLBACK", object())
            per_subject = int(getattr(cfg_fb, "TOPK_PER_SUBJECT", 8))
            global_cap = int(getattr(cfg_fb, "TOPK_GLOBAL_CAP", 2048))
            keep_positive = bool(getattr(cfg_fb, "TOPK_TRAIN_KEEP_POSITIVE", True))
        except Exception:
            per_subject, global_cap, keep_positive = 8, 2048, True
        return max(per_subject, 0), max(global_cap, 0), bool(keep_positive)



    def _drop_triplet_fields(self, boxlist):
        if boxlist is None or (not hasattr(boxlist, "triplet_extra_fields")):
            return boxlist
        try:
            for field_name in tuple(getattr(boxlist, "triplet_extra_fields", [])):
                if hasattr(boxlist, "extra_fields") and field_name in boxlist.extra_fields:
                    del boxlist.extra_fields[field_name]
            boxlist.triplet_extra_fields = []
        except Exception:
            pass
        return boxlist

    def _score_fallback_pairs_geometry_np(self, proposals_global, rel_pairs):
        if proposals_global is None or rel_pairs is None or (not torch.is_tensor(rel_pairs)) or rel_pairs.numel() == 0:
            return np.zeros((0,), dtype=np.float32)

        try:
            boxes = self._boxes_to_aabb_xyxy_np(proposals_global.bbox)
            pair_np = rel_pairs.detach().cpu().numpy().astype(np.int64, copy=False)
            if boxes.shape[0] == 0 or pair_np.size == 0:
                return np.zeros((0,), dtype=np.float32)

            x1 = boxes[:, 0]
            y1 = boxes[:, 1]
            x2 = boxes[:, 2]
            y2 = boxes[:, 3]

            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            w = np.clip(x2 - x1, a_min=1e-3, a_max=None)
            h = np.clip(y2 - y1, a_min=1e-3, a_max=None)
            diag = np.sqrt(w * w + h * h)
            tau = float(max(np.median(diag), 1.0))

            sub = pair_np[:, 0]
            obj = pair_np[:, 1]

            dx = np.abs(cx[sub] - cx[obj])
            dy = np.abs(cy[sub] - cy[obj])
            dist = np.sqrt(dx * dx + dy * dy)
            dist_score = np.exp(-dist / max(0.75 * tau, 1e-6))

            inter_w = np.maximum(0.0, np.minimum(x2[sub], x2[obj]) - np.maximum(x1[sub], x1[obj]))
            inter_h = np.maximum(0.0, np.minimum(y2[sub], y2[obj]) - np.maximum(y1[sub], y1[obj]))
            inter = inter_w * inter_h
            area_sub = w[sub] * h[sub]
            area_obj = w[obj] * h[obj]
            union = np.maximum(area_sub + area_obj - inter, 1e-6)
            iou_score = inter / union

            score = 0.5 * dist_score + 0.5 * iou_score
            return score.astype(np.float32, copy=False)
        except Exception:
            return np.zeros((int(rel_pairs.size(0)),), dtype=np.float32)

    def _select_fallback_pairs_topk(
            self,
            candidate_idx_np,
            rel_pairs_g,
            rel_labels_g,
            proposals_global,
            *,
            is_training=False,
    ):
        if candidate_idx_np is None:
            return np.zeros((0,), dtype=np.int32)
        if rel_pairs_g is None or (not torch.is_tensor(rel_pairs_g)) or rel_pairs_g.numel() == 0:
            return np.zeros((0,), dtype=np.int32)

        candidate_idx_np = np.asarray(candidate_idx_np, dtype=np.int32).reshape(-1)
        candidate_idx_np = candidate_idx_np[
            (candidate_idx_np >= 0) & (candidate_idx_np < int(rel_pairs_g.size(0)))
        ]
        if candidate_idx_np.size == 0:
            return np.zeros((0,), dtype=np.int32)

        per_subject, global_cap, keep_positive_train = self._get_fallback_topk_params()
        if per_subject <= 0 and global_cap <= 0:
            return np.sort(candidate_idx_np.astype(np.int32, copy=False))
        if proposals_global is None or len(proposals_global) == 0:
            if global_cap > 0 and candidate_idx_np.size > global_cap:
                return np.sort(candidate_idx_np[:global_cap].astype(np.int32, copy=False))
            return np.sort(candidate_idx_np.astype(np.int32, copy=False))

        device = rel_pairs_g.device
        candidate_idx_t = torch.as_tensor(candidate_idx_np, dtype=torch.long, device=device)
        candidate_pairs = rel_pairs_g[candidate_idx_t]
        pair_np = candidate_pairs.detach().cpu().numpy().astype(np.int64, copy=False)
        score_np = self._score_fallback_pairs_geometry_np(proposals_global, candidate_pairs)

        pos_mask = np.zeros((candidate_idx_np.size,), dtype=bool)
        if is_training and keep_positive_train and rel_labels_g is not None:
            try:
                label_np = rel_labels_g[candidate_idx_t].detach().cpu().numpy()
                pos_mask = label_np > 0
            except Exception:
                pos_mask = np.zeros((candidate_idx_np.size,), dtype=bool)

        order = np.argsort(-score_np, kind="mergesort")
        selected_mask = pos_mask.copy()

        if per_subject > 0:
            subj_kept = {}
            for ranked_idx in order:
                if selected_mask[ranked_idx]:
                    continue
                subj = int(pair_np[ranked_idx, 0])
                cur = subj_kept.get(subj, 0)
                if cur >= per_subject:
                    continue
                selected_mask[ranked_idx] = True
                subj_kept[subj] = cur + 1
        else:
            selected_mask[:] = True

        if global_cap > 0:
            protected_mask = pos_mask if (is_training and keep_positive_train) else np.zeros_like(pos_mask)
            protected_count = int(protected_mask.sum())
            cap = max(int(global_cap), protected_count)
            current_count = int(selected_mask.sum())
            if current_count > cap:
                reduced_mask = protected_mask.copy()
                remaining = max(cap - protected_count, 0)
                if remaining > 0:
                    for ranked_idx in order:
                        if reduced_mask[ranked_idx] or (not selected_mask[ranked_idx]):
                            continue
                        reduced_mask[ranked_idx] = True
                        remaining -= 1
                        if remaining == 0:
                            break
                selected_mask = reduced_mask

        selected_idx_np = candidate_idx_np[selected_mask]
        if selected_idx_np.size == 0:
            return np.zeros((0,), dtype=np.int32)
        return np.sort(selected_idx_np.astype(np.int32, copy=False))

    def _select_fallback_residual_pairs(
            self,
            rel_pairs_g,
            rel_labels_g,
            coverage_record,
            *,
            proposals_global=None,
            is_training=False,
    ):
        """Select the bounded residual relation-pair subset for fallback."""
        if rel_pairs_g is None or not torch.is_tensor(rel_pairs_g) or rel_pairs_g.numel() == 0:
            return None, None

        total_pairs = int(rel_pairs_g.size(0))
        uncovered_idx_np = None
        if isinstance(coverage_record, dict):
            uncovered_idx_np = coverage_record.get("uncovered_idx_np", None)
        if uncovered_idx_np is None:
            return None, None

        uncovered_idx_np = np.asarray(uncovered_idx_np, dtype=np.int32).reshape(-1)
        uncovered_idx_np = uncovered_idx_np[
            (uncovered_idx_np >= 0) & (uncovered_idx_np < total_pairs)
        ]
        if uncovered_idx_np.size == 0:
            return None, None

        selected_idx_np = self._select_fallback_pairs_topk(
            uncovered_idx_np,
            rel_pairs_g,
            rel_labels_g,
            proposals_global,
            is_training=is_training,
        )
        if selected_idx_np.size == 0:
            return None, None

        selected_idx = torch.as_tensor(
            selected_idx_np,
            dtype=torch.long,
            device=rel_pairs_g.device,
        )
        selected_pairs = rel_pairs_g[selected_idx]
        selected_labels = rel_labels_g[selected_idx] if rel_labels_g is not None else None
        return selected_pairs, selected_labels





    def _extract_gt_positive_relation_pairs(self, target):
        try:
            if target is None or (not target.has_field("relation")):
                return None, None
            rel_mat = target.get_field("relation")
            if rel_mat is None or rel_mat.numel() == 0:
                return None, None
            pos = torch.nonzero(rel_mat > 0, as_tuple=False)
            if pos.numel() > 0:
                pos = pos[pos[:, 0] != pos[:, 1]]
            if pos.numel() == 0:
                return None, None
            labs = rel_mat[pos[:, 0], pos[:, 1]]
            return pos.to(torch.long), labs.to(torch.long)
        except Exception:
            return None, None

    def _extract_gt_relation_labels_for_pairs(self, target, rel_pairs, boxlist=None, index_mapping=None):
        try:
            if target is None or rel_pairs is None or (not torch.is_tensor(rel_pairs)) or rel_pairs.numel() == 0:
                return None
            if not target.has_field("relation"):
                return None
            rel_mat = target.get_field("relation")
            if rel_mat is None or rel_mat.numel() == 0:
                return None

            rel_pairs = rel_pairs.to(dtype=torch.long)
            device = rel_pairs.device
            rel_mat = rel_mat.to(device=device, dtype=torch.long)
            num_gt = int(rel_mat.size(0))

            if index_mapping is not None:
                original_indices = index_mapping.to(device=device, dtype=torch.long).view(-1)
            elif boxlist is not None and boxlist.has_field("original_indices"):
                original_indices = boxlist.get_field("original_indices").to(device=device, dtype=torch.long).view(-1)
            else:
                original_indices = torch.arange(num_gt, device=device, dtype=torch.long)

            labels = torch.zeros((rel_pairs.size(0),), device=device, dtype=torch.long)
            sub_local = rel_pairs[:, 0]
            obj_local = rel_pairs[:, 1]
            valid = (
                (sub_local >= 0) & (obj_local >= 0)
                & (sub_local < original_indices.numel())
                & (obj_local < original_indices.numel())
            )
            if not valid.any():
                return labels

            sub_global = original_indices[sub_local[valid]]
            obj_global = original_indices[obj_local[valid]]
            valid_global = (
                (sub_global >= 0) & (obj_global >= 0)
                & (sub_global < num_gt) & (obj_global < num_gt)
            )
            if valid_global.any():
                valid_positions = torch.nonzero(valid, as_tuple=False).view(-1)[valid_global]
                labels[valid_positions] = rel_mat[sub_global[valid_global], obj_global[valid_global]]
            return labels
        except Exception:
            return None

    def _build_detected_box_gt_index_mapping(self, proposals_global, target):
        meta = {
            "sgdet_match_status": "not_started",
            "matched_boxes": 0,
            "total_boxes": int(len(proposals_global)) if proposals_global is not None else 0,
            "foreground_proposals": 0,
            "gt_boxes": int(len(target)) if target is not None else 0,
            "max_iou": 0.0,
            "max_class_iou": 0.0,
        }
        try:
            if proposals_global is None or target is None:
                raise ValueError("proposals_global and target are required")
            num_props = int(len(proposals_global))
            if num_props <= 0:
                meta["sgdet_match_status"] = "empty_proposals"
                return torch.zeros((0,), dtype=torch.long, device=target.bbox.device), meta

            device = proposals_global.bbox.device
            matched_gt = torch.full((num_props,), -1, dtype=torch.long, device=device)
            if len(target) <= 0:
                meta["sgdet_match_status"] = "empty_gt"
                return matched_gt, meta

            if proposals_global.has_field("labels"):
                prp_lab = proposals_global.get_field("labels").long().to(device)
            elif proposals_global.has_field("pred_labels"):
                prp_lab = proposals_global.get_field("pred_labels").long().to(device)
            else:
                raise ValueError("SGDet proposals have neither labels nor pred_labels")
            if not target.has_field("labels"):
                raise ValueError("SGDet target has no labels field")
            tgt_lab = target.get_field("labels").long().to(device)
            prp_lab = prp_lab.view(-1)
            tgt_lab = tgt_lab.view(-1)
            if prp_lab.numel() != num_props:
                raise ValueError(f"proposal label count {prp_lab.numel()} != proposal count {num_props}")
            if tgt_lab.numel() != int(len(target)):
                raise ValueError(f"target label count {tgt_lab.numel()} != GT count {len(target)}")
            meta["foreground_proposals"] = int((prp_lab > 0).sum().item())

            prp_box = proposals_global.bbox.float()
            tgt_box = target.bbox.float().to(device)
            if prp_box.dim() != 2 or tgt_box.dim() != 2:
                raise ValueError(f"invalid bbox ranks: proposals={prp_box.shape}, target={tgt_box.shape}")
            if prp_box.size(1) != tgt_box.size(1):
                raise ValueError(f"bbox dimensions differ: proposals={prp_box.shape}, target={tgt_box.shape}")

            samp_processor = self.roi_heads.relation.samp_processor
            sampling_type = str(getattr(samp_processor, "type", getattr(self.ori_cfg, "Type", "")))
            if "OBB" in sampling_type or prp_box.size(1) == 5:
                ious_tp = box_iou_rotated(tgt_box, prp_box)
            elif "HBB" in sampling_type or prp_box.size(1) == 4:
                ious_tp = bbox_overlaps(tgt_box, prp_box)
                if not torch.is_tensor(ious_tp):
                    ious_tp = torch.as_tensor(ious_tp, dtype=torch.float32, device=device)
                else:
                    ious_tp = ious_tp.to(device)
            else:
                ious_tp = boxlist_iou(target, proposals_global).to(device)
            if ious_tp.shape != (int(len(target)), num_props):
                raise ValueError(
                    f"unexpected target-proposal IoU shape {tuple(ious_tp.shape)}; "
                    f"expected {(int(len(target)), num_props)}"
                )
            if ious_tp.numel() > 0:
                meta["max_iou"] = float(ious_tp.max().item())

            fg_thres = float(getattr(samp_processor, "fg_thres", 0.5))
            same_class = tgt_lab[:, None] == prp_lab[None]
            if same_class.any():
                meta["max_class_iou"] = float(ious_tp.masked_fill(~same_class, -1.0).max().item())
            is_match = same_class & (ious_tp > fg_thres)
            if not is_match.any():
                meta["sgdet_match_status"] = "no_matches"
                return matched_gt, meta

            match_scores = ious_tp.clone()
            match_scores[~is_match] = -1.0
            best_iou, best_gt = match_scores.max(dim=0)
            valid = best_iou > 0
            if valid.any():
                matched_gt[valid] = best_gt[valid].to(torch.long)
            meta["matched_boxes"] = int(valid.sum().item())
            meta["sgdet_match_status"] = "ok"
            return matched_gt, meta
        except Exception as exc:
            meta["sgdet_match_status"] = "error"
            meta["sgdet_match_error"] = f"{type(exc).__name__}: {exc}"
            return None, meta

    def _get_train_fallback_relation_universe(
            self,
            device,
            global_det_box_ori,
            target,
            *,
            default_pairs,
            default_labels,
    ):
        meta = {
            "pair_universe": "legacy_sampled_pairs",
            "all_pairs_universe": False,
            "train_eval_aligned": False,
        }

        if global_det_box_ori is None or len(global_det_box_ori) == 0:
            return default_pairs, default_labels, meta

        try:
            rel_pairs_g_list = self.roi_heads.relation.samp_processor.prepare_test_pairs(
                device, [global_det_box_ori], return_scores=False
            )
            rel_pairs_candidate = (
                rel_pairs_g_list[0]
                if rel_pairs_g_list is not None and len(rel_pairs_g_list) > 0
                else None
            )
        except Exception:
            rel_pairs_candidate = None

        if rel_pairs_candidate is None or (not torch.is_tensor(rel_pairs_candidate)) or rel_pairs_candidate.numel() == 0:
            return default_pairs, default_labels, meta

        if self._use_gtbox_fallback_all_pairs_universe():
            rel_labels_candidate = self._extract_gt_relation_labels_for_pairs(
                target,
                rel_pairs_candidate,
                global_det_box_ori,
            )
            if rel_labels_candidate is not None:
                meta.update(
                    {
                        "pair_universe": "gtbox_all_pairs",
                        "all_pairs_universe": True,
                        "train_eval_aligned": True,
                    }
                )
                return rel_pairs_candidate, rel_labels_candidate, meta

        if self._use_sgdet_fallback_all_pairs_universe():
            matched_gt, match_meta = self._build_detected_box_gt_index_mapping(global_det_box_ori, target)
            if matched_gt is None:
                raise RuntimeError(
                    "SGDet all-pairs fallback cannot build proposal-to-GT mapping: "
                    f"{match_meta.get('sgdet_match_error', match_meta.get('sgdet_match_status', 'unknown'))}"
                )
            rel_labels_candidate = self._extract_gt_relation_labels_for_pairs(
                target,
                rel_pairs_candidate,
                index_mapping=matched_gt,
            )
            if rel_labels_candidate is None:
                raise RuntimeError("SGDet all-pairs fallback failed to project relation labels")
            universe_positive_pairs = int((rel_labels_candidate > 0).sum().item())
            if int(match_meta.get("matched_boxes", 0)) == 0 and universe_positive_pairs != 0:
                raise RuntimeError(
                    "SGDet all-pairs fallback produced positive labels without any matched proposals"
                )
            meta.update(
                {
                    "pair_universe": "sgdet_all_pairs",
                    "all_pairs_universe": True,
                    "train_eval_aligned": True,
                    "universe_positive_pairs": universe_positive_pairs,
                }
            )
            meta.update(match_meta)
            return rel_pairs_candidate, rel_labels_candidate, meta

        return default_pairs, default_labels, meta

    def _count_pairs_for_patch_fast(self, pair_hit_count, indices_tensor, adj, n_boxes, rel_pairs=None, global_boxes=None, patch_info=None):
        import numpy as np

        if pair_hit_count is None or indices_tensor is None or adj is None:
            return
        if not torch.is_tensor(indices_tensor) or indices_tensor.numel() == 0:
            return

        pair_ids = self._collect_pair_ids_for_patch_fast(indices_tensor, adj, n_boxes)
        if pair_ids.size == 0:
            return
        if self._is_valid_coverage_enabled() and rel_pairs is not None and global_boxes is not None and patch_info is not None:
            pair_ids = self._filter_pair_ids_by_valid_coverage(pair_ids, rel_pairs, global_boxes, patch_info)
        if pair_ids.size == 0:
            return

        uniq = np.unique(pair_ids)
        pair_hit_count[uniq] += 1

    def _mark_covered_pairs_for_patch_valid(
            self,
            covered_mask,
            indices_tensor,
            adj,
            n_boxes,
            rel_pairs=None,
            global_boxes=None,
            patch_info=None,
    ):
        if covered_mask is None:
            return
        pair_ids = self._collect_pair_ids_for_patch_fast(indices_tensor, adj, n_boxes)
        if pair_ids.size == 0:
            return
        if self._is_valid_coverage_enabled() and rel_pairs is not None and global_boxes is not None and patch_info is not None:
            pair_ids = self._filter_pair_ids_by_valid_coverage(
                pair_ids, rel_pairs=rel_pairs, global_boxes=global_boxes, patch_info=patch_info
            )
        if pair_ids.size == 0:
            return
        covered_mask[pair_ids] = True

    def _use_actual_patch_pair_coverage_eval(self):
        try:
            cfg_fb = getattr(getattr(self.ori_cfg, "PATCHING", object()), "FALLBACK", object())
            return bool(getattr(cfg_fb, "USE_ACTUAL_PATCH_PAIR_COVERAGE_EVAL", False))
        except Exception:
            return False

    def _build_relation_pair_id_lookup(self, rel_pairs, n_boxes):
        import numpy as np

        if rel_pairs is None or not torch.is_tensor(rel_pairs) or rel_pairs.numel() == 0:
            return None
        n_boxes = int(n_boxes)
        if n_boxes <= 0:
            return None

        pairs_np = rel_pairs.detach().cpu().numpy().astype(np.int64, copy=False)
        valid = (
            (pairs_np[:, 0] >= 0) & (pairs_np[:, 0] < n_boxes) &
            (pairs_np[:, 1] >= 0) & (pairs_np[:, 1] < n_boxes)
        )
        lookup = np.full((n_boxes, n_boxes), -1, dtype=np.int64)
        pair_ids = np.arange(pairs_np.shape[0], dtype=np.int64)
        lookup[pairs_np[valid, 0], pairs_np[valid, 1]] = pair_ids[valid]
        return lookup

    def _mark_covered_pairs_from_patch_result(
            self,
            covered_mask,
            patch_result,
            patch_box,
            pair_id_lookup,
            *,
            rel_pairs=None,
            global_boxes=None,
            patch_info=None,
    ):
        """Mark only local relation pairs that actually produced predictor logits."""
        stats = {
            "emitted": 0,
            "valid_global": 0,
            "matched_universe": 0,
            "valid_coverage": 0,
            "newly_covered": 0,
        }
        if covered_mask is None or patch_result is None or pair_id_lookup is None:
            return stats
        if not patch_result.has_field("rel_pair_idxs"):
            return stats

        local_pairs = patch_result.get_field("rel_pair_idxs")
        if not torch.is_tensor(local_pairs) or local_pairs.numel() == 0:
            return stats
        local_pairs = local_pairs.detach().to(dtype=torch.long, device="cpu").view(-1, 2)
        stats["emitted"] = int(local_pairs.size(0))

        original_indices = None
        for boxlist in (patch_box, patch_result):
            if boxlist is not None and boxlist.has_field("original_indices"):
                original_indices = boxlist.get_field("original_indices")
                break
            if boxlist is not None and boxlist.has_field("original_gt_indices"):
                original_indices = boxlist.get_field("original_gt_indices")
                break
        if original_indices is None or not torch.is_tensor(original_indices):
            return stats
        original_indices = original_indices.detach().to(dtype=torch.long, device="cpu").view(-1)
        if original_indices.numel() == 0:
            return stats

        valid_local = (
            (local_pairs[:, 0] >= 0) & (local_pairs[:, 0] < original_indices.numel()) &
            (local_pairs[:, 1] >= 0) & (local_pairs[:, 1] < original_indices.numel())
        )
        local_pairs = local_pairs[valid_local]
        if local_pairs.numel() == 0:
            return stats

        global_pairs = torch.stack(
            (original_indices[local_pairs[:, 0]], original_indices[local_pairs[:, 1]]),
            dim=1,
        ).numpy()
        n_boxes = int(pair_id_lookup.shape[0])
        valid_global = (
            (global_pairs[:, 0] >= 0) & (global_pairs[:, 0] < n_boxes) &
            (global_pairs[:, 1] >= 0) & (global_pairs[:, 1] < n_boxes) &
            (global_pairs[:, 0] != global_pairs[:, 1])
        )
        global_pairs = global_pairs[valid_global]
        stats["valid_global"] = int(global_pairs.shape[0])
        if global_pairs.size == 0:
            return stats

        pair_ids = pair_id_lookup[global_pairs[:, 0], global_pairs[:, 1]]
        pair_ids = np.unique(pair_ids[pair_ids >= 0])
        stats["matched_universe"] = int(pair_ids.size)
        if pair_ids.size == 0:
            return stats

        if self._is_valid_coverage_enabled() and rel_pairs is not None and global_boxes is not None and patch_info is not None:
            pair_ids = self._filter_pair_ids_by_valid_coverage(
                pair_ids,
                rel_pairs=rel_pairs,
                global_boxes=global_boxes,
                patch_info=patch_info,
            )
        pair_ids = np.unique(pair_ids)
        stats["valid_coverage"] = int(pair_ids.size)
        if pair_ids.size == 0:
            return stats

        stats["newly_covered"] = int((~covered_mask[pair_ids]).sum())
        covered_mask[pair_ids] = True
        return stats

    def _mark_patch_eval_coverage(
            self,
            *,
            covered_mask,
            geometric_covered_mask,
            patch_result,
            patch_box,
            pair_id_lookup,
            indices_tensor,
            adj,
            n_boxes,
            rel_pairs,
            global_boxes,
            patch_info,
    ):
        if covered_mask is None:
            return None
        if not self._use_actual_patch_pair_coverage_eval():
            self._mark_covered_pairs_for_patch_valid(
                covered_mask,
                indices_tensor,
                adj,
                n_boxes,
                rel_pairs=rel_pairs,
                global_boxes=global_boxes,
                patch_info=patch_info,
            )
            return None

        if geometric_covered_mask is not None:
            self._mark_covered_pairs_for_patch_valid(
                geometric_covered_mask,
                indices_tensor,
                adj,
                n_boxes,
                rel_pairs=rel_pairs,
                global_boxes=global_boxes,
                patch_info=patch_info,
            )
        return self._mark_covered_pairs_from_patch_result(
            covered_mask,
            patch_result,
            patch_box,
            pair_id_lookup,
            rel_pairs=rel_pairs,
            global_boxes=global_boxes,
            patch_info=patch_info,
        )


    def _is_valid_coverage_enabled(self):
        try:
            cfg_cov = getattr(getattr(self.ori_cfg, "PATCHING", object()), "VALID_COVERAGE", object())
            return bool(getattr(cfg_cov, "ENABLE", False))
        except Exception:
            return False

    def _get_valid_coverage_thresholds(self):
        try:
            cfg_cov = getattr(getattr(self.ori_cfg, "PATCHING", object()), "VALID_COVERAGE", object())
            obj_thr = float(getattr(cfg_cov, "OBJ_IOF_THR", 0.70))
            corridor_thr = float(getattr(cfg_cov, "CORRIDOR_IOF_THR", 0.85))
        except Exception:
            obj_thr, corridor_thr = 0.70, 0.85
        return float(obj_thr), float(corridor_thr)

    def _get_valid_coverage_corridor_metric(self):
        try:
            cfg_cov = getattr(getattr(self.ori_cfg, "PATCHING", object()), "VALID_COVERAGE", object())
            metric = str(getattr(cfg_cov, "CORRIDOR_METRIC", "aabb_iof")).lower()
        except Exception:
            metric = "aabb_iof"
        if metric not in {"aabb_iof", "centerline_ratio"}:
            metric = "aabb_iof"
        return metric

    def _is_valid_coverage_head_aware(self):
        try:
            cfg_cov = getattr(getattr(self.ori_cfg, "PATCHING", object()), "VALID_COVERAGE", object())
            return bool(getattr(cfg_cov, "HEAD_AWARE", False))
        except Exception:
            return False

    def _get_valid_coverage_soft_corridor_thr(self):
        try:
            cfg_cov = getattr(getattr(self.ori_cfg, "PATCHING", object()), "VALID_COVERAGE", object())
            thr = float(getattr(cfg_cov, "SOFT_CORRIDOR_THR", 0.60))
        except Exception:
            thr = 0.60
        return float(thr)

    def _get_relation_predictor_name(self):
        try:
            return str(getattr(getattr(self.ori_cfg.MODEL, "ROI_RELATION_HEAD", object()), "PREDICTOR", ""))
        except Exception:
            return ""

    def _uses_soft_corridor_valid_coverage(self):
        if not self._is_valid_coverage_head_aware():
            return False
        predictor = self._get_relation_predictor_name()
        return predictor in {"RPCM", "PrototypeEmbeddingNetwork"}

    def _collect_pair_ids_for_patch_fast(self, indices_tensor, adj, n_boxes):
        import numpy as np

        if indices_tensor is None or indices_tensor.numel() == 0 or adj is None:
            return np.zeros((0,), dtype=np.int32)

        ids = indices_tensor.detach().cpu().numpy().astype(np.int64)
        ids = ids[(ids >= 0) & (ids < int(n_boxes))]
        if ids.size == 0:
            return np.zeros((0,), dtype=np.int32)

        in_patch = np.zeros((int(n_boxes),), dtype=bool)
        in_patch[ids] = True
        touched = []
        for u in ids:
            if not adj[u]:
                continue
            other = np.fromiter((t[1] for t in adj[u]), dtype=np.int32, count=len(adj[u]))
            pids = np.fromiter((t[0] for t in adj[u]), dtype=np.int32, count=len(adj[u]))
            mask = in_patch[other]
            if mask.any():
                touched.append(pids[mask])

        if not touched:
            return np.zeros((0,), dtype=np.int32)
        return np.unique(np.concatenate(touched, axis=0)).astype(np.int32)

    def _get_patch_window_xyxy(self, patch_info, image_size):
        import numpy as np

        if patch_info is None or image_size is None:
            return None
        try:
            img_w = float(image_size[0])
            img_h = float(image_size[1])
            x1 = max(0.0, min(float(patch_info.get("x_start", 0.0)), img_w))
            y1 = max(0.0, min(float(patch_info.get("y_start", 0.0)), img_h))
            x2 = max(x1, min(float(patch_info.get("x_stop", img_w)), img_w))
            y2 = max(y1, min(float(patch_info.get("y_stop", img_h)), img_h))
            return np.asarray([x1, y1, x2, y2], dtype=np.float32)
        except Exception:
            return None

    def _boxes_to_aabb_xyxy_np(self, box_tensor):
        import numpy as np

        if box_tensor is None or box_tensor.numel() == 0:
            return np.zeros((0, 4), dtype=np.float32)
        boxes = box_tensor.detach().cpu().numpy().astype(np.float32)
        if boxes.shape[1] == 4:
            return boxes[:, :4].astype(np.float32)

        cx = boxes[:, 0]
        cy = boxes[:, 1]
        w = np.abs(boxes[:, 2]) * 0.5
        h = np.abs(boxes[:, 3]) * 0.5
        a = boxes[:, 4]
        cos_a = np.cos(a)
        sin_a = np.sin(a)
        dx1 = w * cos_a
        dy1 = w * sin_a
        dx2 = -h * sin_a
        dy2 = h * cos_a
        xs = np.stack([cx - dx1 - dx2, cx + dx1 - dx2, cx + dx1 + dx2, cx - dx1 + dx2], axis=1)
        ys = np.stack([cy - dy1 - dy2, cy + dy1 - dy2, cy + dy1 + dy2, cy - dy1 + dy2], axis=1)
        return np.stack([xs.min(axis=1), ys.min(axis=1), xs.max(axis=1), ys.max(axis=1)], axis=1).astype(np.float32)

    def _compute_corridor_aabb_for_pairs_np(self, head_boxes_np, tail_boxes_np, image_size):
        import numpy as np

        if head_boxes_np is None or tail_boxes_np is None or head_boxes_np.shape[0] == 0:
            return np.zeros((0, 4), dtype=np.float32)

        img_w = float(image_size[0])
        img_h = float(image_size[1])

        if head_boxes_np.shape[1] == 4:
            cx1 = 0.5 * (head_boxes_np[:, 0] + head_boxes_np[:, 2])
            cy1 = 0.5 * (head_boxes_np[:, 1] + head_boxes_np[:, 3])
            cx2 = 0.5 * (tail_boxes_np[:, 0] + tail_boxes_np[:, 2])
            cy2 = 0.5 * (tail_boxes_np[:, 1] + tail_boxes_np[:, 3])
            w1 = np.maximum(1e-6, head_boxes_np[:, 2] - head_boxes_np[:, 0])
            h1 = np.maximum(1e-6, head_boxes_np[:, 3] - head_boxes_np[:, 1])
            w2 = np.maximum(1e-6, tail_boxes_np[:, 2] - tail_boxes_np[:, 0])
            h2 = np.maximum(1e-6, tail_boxes_np[:, 3] - tail_boxes_np[:, 1])
            t1 = np.zeros_like(cx1, dtype=np.float32)
            t2 = np.zeros_like(cx2, dtype=np.float32)
        else:
            cx1, cy1 = head_boxes_np[:, 0], head_boxes_np[:, 1]
            cx2, cy2 = tail_boxes_np[:, 0], tail_boxes_np[:, 1]
            w1, h1 = np.abs(head_boxes_np[:, 2]), np.abs(head_boxes_np[:, 3])
            w2, h2 = np.abs(tail_boxes_np[:, 2]), np.abs(tail_boxes_np[:, 3])
            t1, t2 = head_boxes_np[:, 4], tail_boxes_np[:, 4]

        dx = cx2 - cx1
        dy = cy2 - cy1
        dist = np.sqrt(dx * dx + dy * dy + 1e-6)
        angle = np.arctan2(dy, dx)
        rel1 = np.remainder((t1 - angle) + np.pi / 2.0, np.pi) - np.pi / 2.0
        rel2 = np.remainder((t2 - angle) + np.pi / 2.0, np.pi) - np.pi / 2.0
        along1 = w1 * np.abs(np.cos(rel1)) + h1 * np.abs(np.sin(rel1))
        along2 = w2 * np.abs(np.cos(rel2)) + h2 * np.abs(np.sin(rel2))
        perp1 = w1 * np.abs(np.sin(rel1)) + h1 * np.abs(np.cos(rel1))
        perp2 = w2 * np.abs(np.sin(rel2)) + h2 * np.abs(np.cos(rel2))

        width = 0.5 * (perp1 + perp2)
        width = np.clip(width, 8.0, 64.0)
        length = np.maximum(1.0, dist + 0.5 * (along1 + along2) * 0.5)
        mid_x = 0.5 * (cx1 + cx2)
        mid_y = 0.5 * (cy1 + cy2)
        half_l = 0.5 * length
        half_w = 0.5 * width
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        dx1 = half_l * cos_a
        dy1 = half_l * sin_a
        dx2 = -half_w * sin_a
        dy2 = half_w * cos_a
        xs = np.stack([mid_x - dx1 - dx2, mid_x + dx1 - dx2, mid_x + dx1 + dx2, mid_x - dx1 + dx2], axis=1)
        ys = np.stack([mid_y - dy1 - dy2, mid_y + dy1 - dy2, mid_y + dy1 + dy2, mid_y - dy1 + dy2], axis=1)
        return np.stack([xs.min(axis=1), ys.min(axis=1), xs.max(axis=1), ys.max(axis=1)], axis=1).astype(np.float32)

    def _compute_corridor_centerline_visibility_np(self, head_boxes_np, tail_boxes_np, image_size, window_xyxy):
        import numpy as np

        if (
            head_boxes_np is None or tail_boxes_np is None
            or head_boxes_np.shape[0] == 0 or window_xyxy is None
        ):
            return np.zeros((0,), dtype=np.float32)

        if head_boxes_np.shape[1] == 4:
            cx1 = 0.5 * (head_boxes_np[:, 0] + head_boxes_np[:, 2])
            cy1 = 0.5 * (head_boxes_np[:, 1] + head_boxes_np[:, 3])
            cx2 = 0.5 * (tail_boxes_np[:, 0] + tail_boxes_np[:, 2])
            cy2 = 0.5 * (tail_boxes_np[:, 1] + tail_boxes_np[:, 3])
            w1 = np.maximum(1e-6, head_boxes_np[:, 2] - head_boxes_np[:, 0])
            h1 = np.maximum(1e-6, head_boxes_np[:, 3] - head_boxes_np[:, 1])
            w2 = np.maximum(1e-6, tail_boxes_np[:, 2] - tail_boxes_np[:, 0])
            h2 = np.maximum(1e-6, tail_boxes_np[:, 3] - tail_boxes_np[:, 1])
            t1 = np.zeros_like(cx1, dtype=np.float32)
            t2 = np.zeros_like(cx2, dtype=np.float32)
        else:
            cx1, cy1 = head_boxes_np[:, 0], head_boxes_np[:, 1]
            cx2, cy2 = tail_boxes_np[:, 0], tail_boxes_np[:, 1]
            w1, h1 = np.abs(head_boxes_np[:, 2]), np.abs(head_boxes_np[:, 3])
            w2, h2 = np.abs(tail_boxes_np[:, 2]), np.abs(tail_boxes_np[:, 3])
            t1, t2 = head_boxes_np[:, 4], tail_boxes_np[:, 4]

        dx = cx2 - cx1
        dy = cy2 - cy1
        dist = np.sqrt(dx * dx + dy * dy + 1e-6)
        angle = np.arctan2(dy, dx)
        rel1 = np.remainder((t1 - angle) + np.pi / 2.0, np.pi) - np.pi / 2.0
        rel2 = np.remainder((t2 - angle) + np.pi / 2.0, np.pi) - np.pi / 2.0
        along1 = w1 * np.abs(np.cos(rel1)) + h1 * np.abs(np.sin(rel1))
        along2 = w2 * np.abs(np.cos(rel2)) + h2 * np.abs(np.sin(rel2))

        length = np.maximum(1.0, dist + 0.5 * (along1 + along2) * 0.5)
        mid_x = 0.5 * (cx1 + cx2)
        mid_y = 0.5 * (cy1 + cy2)
        ux = np.cos(angle)
        uy = np.sin(angle)
        half_l = 0.5 * length
        x0 = mid_x - half_l * ux
        y0 = mid_y - half_l * uy
        x1p = mid_x + half_l * ux
        y1p = mid_y + half_l * uy

        wx1, wy1, wx2, wy2 = [float(v) for v in window_xyxy.tolist()]
        visible = np.zeros_like(length, dtype=np.float32)

        for i in range(length.shape[0]):
            dx_i = float(x1p[i] - x0[i])
            dy_i = float(y1p[i] - y0[i])
            p = np.asarray([-dx_i, dx_i, -dy_i, dy_i], dtype=np.float32)
            q = np.asarray([
                float(x0[i] - wx1),
                float(wx2 - x0[i]),
                float(y0[i] - wy1),
                float(wy2 - y0[i]),
            ], dtype=np.float32)

            u1, u2 = 0.0, 1.0
            accept = True
            for pk, qk in zip(p, q):
                if abs(float(pk)) < 1e-12:
                    if float(qk) < 0.0:
                        accept = False
                        break
                    continue
                t = float(qk / pk)
                if pk < 0:
                    if t > u2:
                        accept = False
                        break
                    u1 = max(u1, t)
                else:
                    if t < u1:
                        accept = False
                        break
                    u2 = min(u2, t)

            if accept and (u2 >= u1):
                visible[i] = max(0.0, min(1.0, u2) - max(0.0, u1))

        return visible.astype(np.float32)

    def _iof_xyxy_to_window_np(self, boxes_xyxy, window_xyxy):
        import numpy as np

        if boxes_xyxy is None or boxes_xyxy.shape[0] == 0 or window_xyxy is None:
            return np.zeros((0,), dtype=np.float32)
        wx1, wy1, wx2, wy2 = [float(v) for v in window_xyxy.tolist()]
        ix1 = np.maximum(boxes_xyxy[:, 0], wx1)
        iy1 = np.maximum(boxes_xyxy[:, 1], wy1)
        ix2 = np.minimum(boxes_xyxy[:, 2], wx2)
        iy2 = np.minimum(boxes_xyxy[:, 3], wy2)
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        area = np.maximum(1.0, (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1]))
        return (inter / area).astype(np.float32)

    def _filter_pair_ids_by_valid_coverage(self, pair_ids_np, rel_pairs, global_boxes, patch_info):
        import numpy as np

        if pair_ids_np is None or len(pair_ids_np) == 0:
            return np.zeros((0,), dtype=np.int32)
        if rel_pairs is None or global_boxes is None or patch_info is None:
            return np.asarray(pair_ids_np, dtype=np.int32)

        window_xyxy = self._get_patch_window_xyxy(patch_info, global_boxes.size)
        if window_xyxy is None:
            return np.asarray(pair_ids_np, dtype=np.int32)

        pair_ids_np = np.asarray(pair_ids_np, dtype=np.int64)
        rel_pairs_np = rel_pairs.detach().cpu().numpy().astype(np.int64)
        keep = pair_ids_np[(pair_ids_np >= 0) & (pair_ids_np < rel_pairs_np.shape[0])]
        if keep.size == 0:
            return np.zeros((0,), dtype=np.int32)

        pairs = rel_pairs_np[keep]
        uniq_ids = np.unique(pairs.reshape(-1))
        uniq_boxes_t = global_boxes.bbox[torch.as_tensor(uniq_ids, dtype=torch.long, device=global_boxes.bbox.device)]
        uniq_aabb = self._boxes_to_aabb_xyxy_np(uniq_boxes_t)
        uniq_iof = self._iof_xyxy_to_window_np(uniq_aabb, window_xyxy)
        iof_map = {int(uid): float(iof) for uid, iof in zip(uniq_ids.tolist(), uniq_iof.tolist())}

        obj_thr, corridor_thr = self._get_valid_coverage_thresholds()
        subj_ok = np.asarray([iof_map.get(int(u), 0.0) >= obj_thr for u in pairs[:, 0]], dtype=bool)
        obj_ok = np.asarray([iof_map.get(int(v), 0.0) >= obj_thr for v in pairs[:, 1]], dtype=bool)

        head_boxes_np = global_boxes.bbox[torch.as_tensor(pairs[:, 0], dtype=torch.long, device=global_boxes.bbox.device)].detach().cpu().numpy().astype(np.float32)
        tail_boxes_np = global_boxes.bbox[torch.as_tensor(pairs[:, 1], dtype=torch.long, device=global_boxes.bbox.device)].detach().cpu().numpy().astype(np.float32)
        corridor_metric = self._get_valid_coverage_corridor_metric()
        if corridor_metric == "centerline_ratio":
            corridor_score = self._compute_corridor_centerline_visibility_np(
                head_boxes_np, tail_boxes_np, global_boxes.size, window_xyxy
            )
        else:
            corridor_aabb = self._compute_corridor_aabb_for_pairs_np(head_boxes_np, tail_boxes_np, global_boxes.size)
            corridor_score = self._iof_xyxy_to_window_np(corridor_aabb, window_xyxy)

        corridor_thr_eff = corridor_thr
        if self._uses_soft_corridor_valid_coverage():
            corridor_thr_eff = min(corridor_thr_eff, self._get_valid_coverage_soft_corridor_thr())

        valid = subj_ok & obj_ok & (corridor_score >= corridor_thr_eff)
        return keep[valid].astype(np.int32)

    def _is_pair_normalized_rel_loss_enabled(self):
        try:
            cfg_pair = getattr(getattr(self.ori_cfg, "PATCHING", object()), "PAIR_NORMALIZED_REL_LOSS", object())
            if bool(getattr(cfg_pair, "ENABLE", False)):
                return True
        except Exception:
            pass
        return os.environ.get("SGG_PAIR_NORMALIZED_REL_LOSS", "0") == "1"

    def _build_pair_id_lookup(self, rel_pairs):
        if rel_pairs is None or (not torch.is_tensor(rel_pairs)) or rel_pairs.numel() == 0:
            return {}
        rel_pairs_cpu = rel_pairs.detach().cpu().to(torch.long)
        return {
            (int(rel_pairs_cpu[i, 0].item()), int(rel_pairs_cpu[i, 1].item())): int(i)
            for i in range(rel_pairs_cpu.size(0))
        }

    def _build_pair_normalized_rel_inputs_for_patch(
            self,
            patch_det_box,
            patch_target,
            global_pair_id_lookup,
            global_pair_hit_counts,
    ):
        if patch_det_box is None or patch_target is None:
            return None, None, None
        if global_pair_hit_counts is None or len(global_pair_hit_counts) == 0:
            return None, None, None
        if self.roi_heads is None or (not hasattr(self.roi_heads, "relation")):
            return None, None, None

        try:
            _, rel_labels_list, rel_pair_idxs_list, _ = self.roi_heads.relation.samp_processor.gtbox_relsample(
                [patch_det_box], [patch_target]
            )
        except Exception:
            return None, None, None

        if not rel_pair_idxs_list or not rel_labels_list:
            return None, None, None

        rel_pair_idx = rel_pair_idxs_list[0]
        rel_label = rel_labels_list[0]
        if rel_pair_idx is None or rel_label is None:
            return None, None, None

        rel_weight = torch.ones((rel_label.size(0),), dtype=torch.float32, device=rel_label.device)

        if (not patch_det_box.has_field("original_indices")) or rel_pair_idx.numel() == 0:
            return [rel_pair_idx], [rel_label], [rel_weight]

        pos_mask = (rel_label > 0)
        if not pos_mask.any():
            return [rel_pair_idx], [rel_label], [rel_weight]

        cfg_pair = getattr(getattr(self.ori_cfg, "PATCHING", object()), "PAIR_NORMALIZED_REL_LOSS", object())
        account_pos_sampling = bool(getattr(cfg_pair, "ACCOUNT_POS_SAMPLING", True))

        fg_count_patch = 0
        try:
            rel_mat = patch_target.get_field("relation")
            fg_count_patch = int((rel_mat > 0).sum().item()) if rel_mat is not None else 0
        except Exception:
            fg_count_patch = 0

        try:
            samp = self.roi_heads.relation.samp_processor
            batch_size_per_image = int(getattr(samp, "batch_size_per_image", 0))
            pos_cap = min(int(getattr(samp, "mbs", batch_size_per_image)), batch_size_per_image)
        except Exception:
            pos_cap = 0

        sample_prob = 1.0
        if account_pos_sampling and fg_count_patch > 0 and pos_cap > 0:
            sample_prob = min(1.0, float(pos_cap) / float(fg_count_patch))
        if sample_prob <= 0:
            sample_prob = 1.0

        orig = patch_det_box.get_field("original_indices").to(torch.long)
        pos_pairs = rel_pair_idx[pos_mask]
        pos_global_u = orig[pos_pairs[:, 0]].detach().cpu().tolist()
        pos_global_v = orig[pos_pairs[:, 1]].detach().cpu().tolist()

        pos_weights = []
        for gu, gv in zip(pos_global_u, pos_global_v):
            pid = global_pair_id_lookup.get((int(gu), int(gv)), None)
            hit_cnt = 1
            if pid is not None and 0 <= int(pid) < len(global_pair_hit_counts):
                try:
                    hit_cnt = int(global_pair_hit_counts[int(pid)])
                except Exception:
                    hit_cnt = 1
            hit_cnt = max(hit_cnt, 1)
            pos_weights.append(1.0 / (float(hit_cnt) * float(sample_prob)))

        if pos_weights:
            rel_weight[pos_mask] = torch.as_tensor(pos_weights, dtype=torch.float32, device=rel_label.device)

        return [rel_pair_idx], [rel_label], [rel_weight]

    def extract_feat(self, img, global_context_map=None, patch_info=None):
        """Extract backbone and neck features."""



        x = self.backbone(img)
        if self.neck:
            x = self.neck(x)
        return x

    def extract_feat_d2(self, img, global_context_map=None, patch_info=None):

        x = self.backbone_d2(img)
        if self.neck_d2:
            x = self.neck_d2(x)
        return x


    def Test_Patches_Img(self,img,patch_shape,gaps, p_bs, proposals, rescale=False):
        """Run detector inference over image patches."""
        gt_bboxes=[]
        gt_labels=[]
        device=get_device()
        local_bboxes_lists=[]
        pathches_cls_scores = []
        l_all_box_cls = []
        p_imgs, p_metas = FullImageCrop(self, img, gt_bboxes, gt_labels,
                                        patch_shape=patch_shape,
                                        gaps=gaps, mode='test')
        temp = img.shape[0]
        H =  img.shape[2]
        W = img.shape[3]
        img = img.cpu()
        del img

        for i in range(temp):
            j = 0
            patches = list2tensor(p_imgs[i])
            patches_meta = p_metas[i]

            while j < len(p_imgs[i]):
                if (j+p_bs) >= len(p_imgs[i]):
                    patch = patches[j:]
                    patch_meta = patches_meta[j:]
                else:
                    patch = patches[j:j + p_bs]
                    patch_meta = patches_meta[j:j + p_bs]

                with torch.no_grad():
                    patch=patch.to(device)
                    x = self.all_extract_feat[0](patch)

                    patch = patch.cpu()
                    del patch

                    if proposals is None:
                        proposal_list = self.all_RPN[0].simple_test_rpn(x, patch_meta)
                    else:
                        proposal_list = proposals


                    local_bbox_list, l_selec_cls_scores, new_all_box_cls = self.all_ROI[0].simple_test(
                        x, proposal_list, patch_meta, rescale=rescale,large = True)

                    torch.cuda.empty_cache()
                    x = tuple(tensor.cpu() for tensor in x)
                    del x


                    for idx, (res_list,each_calss_local) in enumerate(zip(local_bbox_list,new_all_box_cls)):
                        det_bboxes = res_list
                        relocate(idx, det_bboxes, each_calss_local, patch_meta)
                    local_bboxes_lists.append(local_bbox_list)
                    pathches_cls_scores.append(l_selec_cls_scores)
                    l_all_box_cls.append(new_all_box_cls)

                j = j+p_bs


        bbox_list,p_keeps = merge_results_two_stage(local_bboxes_lists,iou_thr=0.4,flag=2)

        new_mer_cls_scores = hs(pathches_cls_scores,p_keeps)
        new_l_all_box_cls = hs(l_all_box_cls,p_keeps)

        out_list = [tt if tt.shape[-1] == 6 else np.zeros((0, 6)) for tt in bbox_list]


        return out_list,new_mer_cls_scores,new_l_all_box_cls



    def Test_Concat_Patches_GlobalImg_without_fea(self, ori_img, ratio, scale, g_fea, patch_shape, gaps,
                                                   p_bs, proposals, gt_bboxes = None, gt_labels = None, rescale=False,id = None):
        """Run patch inference and merge detections in the global coordinate frame."""
        device=get_device()

        if (ori_img.shape[2] > 8000 or ori_img.shape[3] > 8000):
            ori_img_cpu = ori_img.cpu()
            img = F.interpolate(ori_img_cpu, scale_factor=1 / scale, mode='bilinear')
            img = img.to(device)
        else:
            img = F.interpolate(ori_img, scale_factor=1 / scale, mode='bilinear')


        patches_bboxes_lists = []
        pathches_cls_scores = []
        g_all_box_cls = []

        gt_bboxes = []
        gt_labels = []
        p_imgs, p_metas = FullImageCrop(self, img, gt_bboxes, gt_labels,
                                        patch_shape=patch_shape,gaps=gaps, mode='test')

        length = img.shape[0]
        torch.cuda.empty_cache()
        img = img.cpu()
        del img

        for i in range(length):
            j = 0
            patches = list2tensor(p_imgs[i])
            patches_meta = p_metas[i]
            while j < len(p_imgs[i]):
                if (j + p_bs) >= len(p_imgs[i]):
                    patch = patches[j:]
                    patch_meta = patches_meta[j:]
                else:
                    patch = patches[j:j + p_bs]
                    patch_meta = patches_meta[j:j + p_bs]

                with torch.no_grad():
                    patch=patch.to(device)
                    patch_fea = self.all_extract_feat[id](patch)

                    if proposals is None:
                        proposal_list = self.all_RPN[id].simple_test_rpn(patch_fea, patch_meta)
                    else:
                        proposal_list = proposals


                    global_bbox_list, g_selec_cls_scores, new_all_box_cls = self.all_ROI[id].simple_test(
                        patch_fea, proposal_list, patch_meta, rescale=rescale,large = True)

                    patches_bboxes_lists.append(global_bbox_list)
                    pathches_cls_scores.append(g_selec_cls_scores)
                    g_all_box_cls.append(new_all_box_cls)


                    torch.cuda.empty_cache()
                    patch = patch.cpu()
                    patch_fea = tuple(tensor.cpu() for tensor in patch_fea)
                    del patch_fea, patch

                    for idx, (res_list,each_class) in enumerate(zip(global_bbox_list,new_all_box_cls)):

                        relocate(idx, res_list,each_class, patch_meta)

                        resize_bboxes_len6(res_list,each_class,scale)

                        conf_thr=0.4
                        conf_thr=0
                        num_thr=0
                        box_count=np.sum(res_list[0][:,-1]>conf_thr)

                        if box_count>num_thr and scale==2:



                            p_meta=patch_meta[idx]
                            left=int(p_meta['x_start']*scale)
                            top=int(p_meta['y_start']*scale)
                            shape=int(p_meta['shape'][0])

                            sub_meta_list=[]
                            sub_img_list=[]
                            x0=left
                            x1=left+shape
                            y0=top
                            y1=top+shape
                            xy_list=[(x0,y0),(x0,y1),(x1,y0),(x1,y1)]

                            for xy in xy_list:
                                tmpx=xy[0]
                                tmpy=xy[1]
                                sub_meta=copy.deepcopy(p_meta)
                                sub_meta['x_start']=tmpx
                                sub_meta['y_start']=tmpy
                                sub_meta_list.append(sub_meta)
                                sub_img=ori_img[:,:,tmpy:tmpy+shape,tmpx:tmpx+shape].squeeze(0)

                                if (sub_img.shape[-1] != 1024) or (sub_img.shape[-2] != 1024):

                                    padd = np.empty((1024, 1024,sub_img.shape[0]),
                                                            dtype=np.float32)

                                    padd[...] =  [0.0081917211329, -0.004901960784, 0.0055655449953]

                                    padd=torch.tensor(padd.transpose((2,1,0)),
                                                            device=sub_img.device)

                                    padd[ ...,:sub_img.shape[1], :sub_img.shape[2]] = sub_img
                                    sub_img = padd



                                sub_img_list.append(sub_img)


                            sub_img=list2tensor(sub_img_list)
                            sub_img=sub_img.to(device)

                            sub_x = self.all_extract_feat[0](sub_img)

                            if proposals is None:
                                    proposal_list = self.all_RPN[0].simple_test_rpn(sub_x, sub_meta_list)
                            else:
                                proposal_list = proposals

                            sub_bbox_list,sub_selec_cls_scores, sub_all_box_cls = self.all_ROI[0].simple_test(
                                    sub_x, proposal_list, sub_meta_list, rescale=rescale,large = True)




                            torch.cuda.empty_cache()
                            sub_img = sub_img.cpu()
                            sub_x = tuple(tensor.cpu() for tensor in sub_x)
                            del sub_x, sub_img


                            for idx, (res_list,sub_class) in enumerate(zip(sub_bbox_list,sub_all_box_cls)):


                                relocate(idx, res_list,sub_class, sub_meta_list)


                            patches_bboxes_lists.append(sub_bbox_list)
                            pathches_cls_scores.append(sub_selec_cls_scores)
                            g_all_box_cls.append(sub_all_box_cls)


                j = j + p_bs



        del p_metas

        patches_bboxes_list,p_keeps = merge_results_two_stage(patches_bboxes_lists, iou_thr=0.4,flag=1)

        new_mer_cls_scores = hs(pathches_cls_scores,p_keeps)
        new_g_all_box_cls = hs(g_all_box_cls,p_keeps)

        out_list = [tt if tt.shape[-1] == 6 else np.zeros((0, 6)) for tt in patches_bboxes_list]

        full_patches_out =[]

        return out_list, full_patches_out, new_mer_cls_scores,new_g_all_box_cls



    def simple_test(self, img, img_metas,gt_bboxes= None, gt_labels =None, proposals=None, rescale=False):
        """Test without augmentation."""


        global_shape_h = img.shape[2]
        global_shape_w = img.shape[3]

        if global_shape_h > 10000 or global_shape_w > 10000:
            p_bs  = 1
            p_bs_2 = 1
        else:
            p_bs = 2
            p_bs_2 = 4

        gaps = [200]
        patch_shape = (1024, 1024)

        global_shape_max=max(global_shape_h,global_shape_w)

        if global_shape_max <= 1024:

            local_bboxes_list,local_each_cls_scores,l_box_en = self.Test_Patches_Img(img, patch_shape, gaps, p_bs_2, proposals, rescale=False)

            local_bboxes = [local_bboxes_list]

            all =  local_bboxes

            all_scores =   [local_each_cls_scores]
            all_en =  [l_box_en]

            all_nms, all_keeps = merge_results_two_stage(all, iou_thr=0.4,flag=3)
            new_mer_cls_scores = hs_all(all_scores,all_keeps)
            new_en = hs_all(all_en,all_keeps)



        else:

            global_shape_list = []
            while global_shape_max > 1024:
                global_shape_h >>= 1
                global_shape_w >>= 1
                global_shape_max >>= 1
                global_shape_list.append((global_shape_h, global_shape_w))


            global_shape_min = (global_shape_h,global_shape_w)



            all_bboxes_lists=[]
            gaps = [200]
            patch_shape = (1024, 1024)

            global_fea_list = []
            global_each_cls_scores = []
            g_box_en = []

            level_num = 0

            for global_shape in global_shape_list:

                scale = img.shape[3]/global_shape[1]

                ratio = global_shape[0]/global_shape_min[0]


                scale_int=int(scale)



                global_patches_bbox_list, global_full_fea, each_cls_scores,each_box_en = self.Test_Concat_Patches_GlobalImg_without_fea(img, ratio, scale,
                                                                                            None,
                                                                                            patch_shape, gaps, p_bs,
                                                                                            proposals,gt_bboxes=gt_bboxes,gt_labels=gt_labels,id = level_num)
                all_bboxes_lists.append(global_patches_bbox_list)
                global_fea_list.append(global_full_fea)
                global_each_cls_scores.append(each_cls_scores)
                g_box_en.append(each_box_en)

                level_num = 1



            all = all_bboxes_lists


            all_scores =  global_each_cls_scores
            all_en = g_box_en

            all_nms, all_keeps = merge_results_two_stage(all, iou_thr=0.4,flag=3)
            new_mer_cls_scores = hs_all(all_scores,all_keeps)
            new_en = hs_all(all_en,all_keeps)



        all_nms_list = [tt if tt.shape[-1] == 6 else np.zeros((0, 6)) for tt in all_nms]

        return [all_nms_list] ,new_mer_cls_scores,new_en



    def batch(self,img,targets):
        imgs = [img]


        if not self.training:
            img_metas = [[targets[0].extra_fields["data"]["img_metas"][0].data]]
        else:
            img_metas = [[targets[0].extra_fields["data"]["img_metas"].data]]


        for var, name in [(imgs, 'imgs'), (img_metas, 'img_metas')]:
            if not isinstance(var, list):
                raise TypeError(f'{name} must be a list, but got {type(var)}')

        num_augs = len(imgs)
        if num_augs != len(img_metas):
            raise ValueError(f'num of augmentations ({len(imgs)}) '
                             f'!= num of image meta ({len(img_metas)})')


        for _img, _img_meta in zip(imgs, img_metas):
            batch_size = len(_img_meta)
            for img_id in range(batch_size):
                _img_meta[img_id]['batch_input_shape'] = tuple(_img.size()[-2:])


        if num_augs == 1:
            results, cls_scores, new_en = self.simple_test(imgs[0], img_metas[0])



        sclec_id = []
        f_results = []
        f_cls_scores = []
        f_en = []

        for k1 in range(len(results[0])):
            sclec_id.append([])
            get_data = results[0][k1]
            cls1 = cls_scores[k1]
            conf = get_data[:,5]
            en = new_en[k1]
            pos =  np.where(conf >= 0.3)[0]
            if len(pos) == 0:
                sclec_id[k1].append(-500)
                f_results.append([])
                f_cls_scores.append([])
                f_en.append([])
                continue
            else:
                f_en.append(en[pos])
                f_results.append(get_data[pos])
                f_cls_scores.append(cls1[pos])
                sclec_id[k1].append(pos)


        no_f_results = [f for f in f_results if len(f) != 0]

        if len(no_f_results) == 0 or (len(no_f_results)==1 and len(no_f_results[0] == 1)):
            sclec_id = []
            f_results = []
            f_cls_scores = []
            f_en = []
            for k1 in range(len(results[0])):
                sclec_id.append([])
                get_data = results[0][k1]
                cls1 = cls_scores[k1]
                conf = get_data[:,5]
                en = new_en[k1]
                pos =  np.where(conf >= 0.2)[0]
                if len(pos) == 0:
                    sclec_id[k1].append(-500)
                    f_results.append([])
                    f_cls_scores.append([])
                    f_en.append([])
                    continue
                else:
                    f_en.append(en[pos])
                    f_results.append(get_data[pos])
                    f_cls_scores.append(cls1[pos])
                    sclec_id[k1].append(pos)
            no_f_results = [f for f in f_results if len(f) != 0]
            if len(no_f_results) == 0 or (len(no_f_results)==1 and len(no_f_results[0] == 1)):
                sclec_id = []
                f_results = []
                f_cls_scores = []
                f_en = []
                for k1 in range(len(results[0])):
                    sclec_id.append([])
                    get_data = results[0][k1]
                    cls1 = cls_scores[k1]
                    conf = get_data[:,5]
                    en = new_en[k1]
                    pos =  np.where(conf >= 0.1)[0]
                    if len(pos) == 0:
                        sclec_id[k1].append(-500)
                        f_results.append([])
                        f_cls_scores.append([])
                        f_en.append([])
                        continue
                    else:
                        f_en.append(en[pos])
                        f_results.append(get_data[pos])
                        f_cls_scores.append(cls1[pos])
                        sclec_id[k1].append(pos)
                no_f_results = [f for f in f_results if len(f) != 0]

                if len(no_f_results) == 0 or (len(no_f_results)==1 and len(no_f_results[0] == 1)):
                    sclec_id = []
                    f_results = []
                    f_cls_scores = []
                    f_en = []
                    for k1 in range(len(results[0])):
                        sclec_id.append([])
                        get_data = results[0][k1]
                        cls1 = cls_scores[k1]
                        conf = get_data[:,5]
                        en = new_en[k1]
                        pos =  np.where(conf >= 0.001)[0]
                        if len(pos) == 0:
                            sclec_id[k1].append(-500)
                            f_results.append([])
                            f_cls_scores.append([])
                            f_en.append([])
                            continue
                        else:
                            f_en.append(en[pos])
                            f_results.append(get_data[pos])
                            f_cls_scores.append(cls1[pos])
                            sclec_id[k1].append(pos)
                    no_f_results = [f for f in f_results if len(f) != 0]

                    if len(no_f_results) == 0 or (len(no_f_results)==1 and len(no_f_results[0] == 1)):
                        sclec_id = []
                        f_results = []
                        f_cls_scores = []
                        f_en = []
                        for k1 in range(len(results[0])):
                            sclec_id.append([])
                            get_data = results[0][k1]
                            cls1 = cls_scores[k1]
                            conf = get_data[:,5]
                            en = new_en[k1]
                            pos =  np.where(conf >= 0.00001)[0]
                            if len(pos) == 0:
                                sclec_id[k1].append(-500)
                                f_results.append([])
                                f_cls_scores.append([])
                                f_en.append([])
                                continue
                            else:
                                f_en.append(en[pos])
                                f_results.append(get_data[pos])
                                f_cls_scores.append(cls1[pos])
                                sclec_id[k1].append(pos)
                        no_f_results = [f for f in f_results if len(f) != 0]



        no_cls_score = [f1 for f1 in f_cls_scores if len(f1) != 0]
        np_en = [f2 for f2 in f_en if len(f2) != 0]

        if len(no_f_results) == 0:
            return 666,None
        else:
            all_box = torch.tensor(np.concatenate(no_f_results,axis=0)).cuda()

        all_score = torch.tensor(np.concatenate(no_cls_score,axis=0)).cuda()
        all_en = torch.tensor(np.concatenate(np_en,axis=0)).cuda()

        all_score = all_score[:,POS]

        proposals = copy.deepcopy(targets[0])
        if 0 in all_box[:,0]:
            zero_list = np.where(all_box[:,0].cpu().numpy()==0)[0].tolist()
            N = list(range(len(all_box)))
            N_s = [x for x in N if x not in zero_list]
            all_box = all_box[N_s]
            all_score = all_score[N_s]
            all_en = all_en[N_s]
        elif 0 in all_box[:,1]:
            zero_list = np.where(all_box[:,1].cpu().numpy()==0)[0].tolist()
            N = list(range(len(all_box)))
            N_s = [x for x in N if x not in zero_list]
            all_box = all_box[N_s]
            all_score = all_score[N_s]
            all_en = all_en[N_s]
        elif 0 in all_box[:,2]:
            zero_list = np.where(all_box[:,2].cpu().numpy()==0)[0].tolist()
            N = list(range(len(all_box)))
            N_s = [x for x in N if x not in zero_list]
            all_box = all_box[N_s]
            all_score = all_score[N_s]
            all_en = all_en[N_s]
        elif 0 in all_box[:,3]:
            zero_list = np.where(all_box[:,3].cpu().numpy()==0)[0].tolist()
            N = list(range(len(all_box)))
            N_s = [x for x in N if x not in zero_list]
            all_box = all_box[N_s]
            all_score = all_score[N_s]
            all_en = all_en[N_s]


        proposals.bbox = all_box[:,:5]


        proposals.extra_fields["predict_logits"] = all_score
        proposals.extra_fields["boxes_per_cls"] = all_en
        assert len(all_en) == len(all_score)
        del proposals.extra_fields["labels"]
        del proposals.extra_fields["relation"]






        proposals = copy.deepcopy(targets[0])


        H_pad, W_pad = imgs[0].shape[-2:]
        proposals.size = (W_pad, H_pad)


        proposals.bbox = all_box[:, :5]


        proposals.extra_fields["predict_logits"] = all_score
        proposals.extra_fields["boxes_per_cls"] = all_en
        assert len(all_en) == len(all_score)
        if "labels" in proposals.extra_fields:
            del proposals.extra_fields["labels"]
        if "relation" in proposals.extra_fields:
            del proposals.extra_fields["relation"]


        if self.ori_cfg.MODEL.ROI_RELATION_HEAD.PREDICTOR in ("RPCM", "HetSGG_Predictor"):
            logits = all_score
            all_labels = torch.argmax(logits[:, 1:], dim=1) + 1
            proposals.extra_fields["pred_labels"] = all_labels
            obj_scores = torch.softmax(logits, 1).detach()
            obj_score_ind = torch.arange(logits.shape[0], device=obj_scores.device) * logits.shape[1] + all_labels
            obj_scores = obj_scores.view(-1)[obj_score_ind]
            proposals.add_field("pred_scores", obj_scores)


        meta = img_metas[0][0]
        ori_h, ori_w = meta['ori_shape'][:2]
        pad_h, pad_w = meta['pad_shape'][:2]
        w_f = ori_w / pad_w
        h_f = ori_h / pad_h
        hw_f = np.sqrt(w_f * h_f)

        tmp = proposals.bbox.clone()
        tmp[:, 0] *= w_f
        tmp[:, 1] *= h_f
        tmp[:, 2] *= hw_f
        tmp[:, 3] *= hw_f








        iou = box_iou_rotated(
            targets[0].bbox.float(),
            tmp.float()
        )
        if not isinstance(iou, torch.Tensor):
            iou = torch.tensor(iou)
        iou = iou.to(proposals.bbox.device)


        matched_vals, matches = iou.max(dim=0)
        below_low_threshold = matched_vals < 0.3
        between_thresholds = (matched_vals >= 0.3) & (
            matched_vals <  0.5
        )
        matches[below_low_threshold] = -1
        matches[between_thresholds] = -2
        matched_idxs = matches



        target_labels_field = targets[0].copy_with_fields(["labels"])
        matched_targets_labels = target_labels_field[matched_idxs.clamp(min=0)]
        labels_per_image = matched_targets_labels.get_field("labels").to(dtype=torch.int64)
        labels_per_image[matched_idxs < 0] = 0
        proposals.add_field("labels", labels_per_image)

        if not self.training:
            meta = img_metas[0][0]


            return proposals, [w_f, h_f, hw_f]

        return proposals, None

    def _global_mem_topk_indices(self, logits, num_boxes, k, device):
        if k <= 0 or num_boxes == 0:
            return torch.zeros((0,), dtype=torch.long, device=device)
        if logits is None:
            return torch.arange(min(k, num_boxes), device=device)
        scores = logits.softmax(-1).max(dim=1)[0]
        k = min(k, scores.numel())
        return scores.topk(k).indices

    def _global_mem_hungarian_keep(self, ious, iou_thr):
        if ious.numel() == 0:
            return ious.new_zeros((0,), dtype=torch.long)
        try:
            from scipy.optimize import linear_sum_assignment
            cost = (1.0 - ious).detach().cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(cost)
            row_ind = torch.as_tensor(row_ind, device=ious.device, dtype=torch.long)
            col_ind = torch.as_tensor(col_ind, device=ious.device, dtype=torch.long)
            keep = row_ind[ious[row_ind, col_ind] >= iou_thr]
            return keep
        except Exception:
            max_iou, _ = ious.max(dim=1)
            return torch.nonzero(max_iou >= iou_thr).squeeze(1)

    def _select_global_memory_indices(
            self,
            global_det_box_ori,
            target=None,
            iou_thr=0.3,
            extra_topk=50,
            test_topk=200,
    ):
        num_boxes = len(global_det_box_ori)
        if num_boxes == 0:
            return global_det_box_ori.bbox.new_zeros((0,), dtype=torch.long)

        logits = None
        if hasattr(global_det_box_ori, "has_field") and global_det_box_ori.has_field("predict_logits"):
            logits = global_det_box_ori.get_field("predict_logits")

        device = global_det_box_ori.bbox.device


        if self.training and target is not None and len(target) > 0:
            gt_boxes = target.bbox
            if gt_boxes.numel() == 0:
                return self._global_mem_topk_indices(logits, num_boxes, test_topk, device)

            from mmcv.ops import box_iou_rotated
            ious = box_iou_rotated(global_det_box_ori.bbox, gt_boxes)

            keep = self._global_mem_hungarian_keep(ious, iou_thr)

            if extra_topk > 0 and logits is not None:
                scores = logits.softmax(-1).max(dim=1)[0]
                mask = torch.ones_like(scores, dtype=torch.bool)
                if keep.numel() > 0:
                    mask[keep] = False
                if mask.any():
                    cand_scores = scores.masked_fill(~mask, -1)
                    extra = cand_scores.topk(min(extra_topk, int(mask.sum().item()))).indices
                    keep = torch.unique(torch.cat([keep, extra], dim=0))

            return keep


        return self._global_mem_topk_indices(logits, num_boxes, test_topk, device)

    def _relation_predictor_name(self):
        try:
            return str(getattr(getattr(self.ori_cfg.MODEL, "ROI_RELATION_HEAD", object()), "PREDICTOR", ""))
        except Exception:
            return ""

    def _relation_head_uses_global_memory(self):
        roi_rel = getattr(getattr(self.ori_cfg, "MODEL", object()), "ROI_RELATION_HEAD", object())
        predictor = self._relation_predictor_name()
        if bool(getattr(roi_rel, "DISABLE_GLOBAL_MEMORY", False)):
            return False
        if predictor == "RPCM":
            return True
        if predictor == "MotifPredictor":
            return True
        if predictor == "PrototypeEmbeddingNetwork":
            penet_cfg = getattr(roi_rel, "PENET", object())
            gm_pair_gate = bool(getattr(penet_cfg, "GM_PAIR_GATE_ENABLE", False))
            return bool(getattr(penet_cfg, "USE_OBJECT_GLOBAL_MEMORY", False)) or bool(
                getattr(penet_cfg, "USE_RELATION_GLOBAL_MEMORY_PRIOR", False)
            ) or gm_pair_gate
        if predictor == "IMPPredictor":
            imp_cfg = getattr(roi_rel, "IMP_MODULE", object())
            imp_core_style = str(getattr(imp_cfg, "CORE_STYLE", "")).lower()
            return (
                bool(getattr(imp_cfg, "LATE_FUSE_GLOBAL_MEMORY", False))
                or bool(getattr(imp_cfg, "USE_OBJECT_MEMORY_GATE", False))
                or imp_core_style == "dual_side_node_gm"
            )
        if predictor == "HetSGG_Predictor":
            het_cfg = getattr(roi_rel, "HETSGG", object())
            return (
                bool(getattr(het_cfg, "FUSE_GLOBAL_MEMORY", False))
                or bool(getattr(het_cfg, "OBJECT_SIDE_GM_ENABLE", False))
                or bool(getattr(het_cfg, "SENDER_SIDE_GM_ENABLE", False))
            )
        return False

    def _use_global_memory_for_gtbox(self):
        cfg_patching = getattr(self.ori_cfg, "PATCHING", object())
        cfg_gm = getattr(cfg_patching, "GLOBAL_MEMORY", object())
        return (
            bool(getattr(cfg_gm, "ENABLE", False))
            and bool(getattr(cfg_gm, "ENABLE_GTBOX", False))
            and self._relation_head_uses_global_memory()
        )

    def _use_global_memory_for_sgdet(self):
        cfg_patching = getattr(self.ori_cfg, "PATCHING", object())
        cfg_gm = getattr(cfg_patching, "GLOBAL_MEMORY", object())
        return (
            bool(getattr(cfg_gm, "ENABLE", False))
            and bool(getattr(cfg_gm, "ENABLE_SGDET", False))
            and self._relation_head_uses_global_memory()
        )

    def _needs_global_awareness_modules(self):
        if self.tasks == "Sgdets":
            return self._use_global_memory_for_sgdet()
        return self._use_global_memory_for_gtbox()

    def _get_nullcontext(self):
        try:
            from contextlib import nullcontext as _nullcontext
            return _nullcontext
        except ImportError:
            @contextmanager
            def _fallback_nullcontext(enter_result=None):
                yield enter_result

            return _fallback_nullcontext

    def _is_distributed_training(self) -> bool:
        try:
            return dist.is_available() and dist.is_initialized()
        except Exception:
            return False

    def _iter_groups(self, items, group_size):
        group_size = max(int(group_size), 1)
        buf = []
        for item in items:
            buf.append(item)
            if len(buf) >= group_size:
                yield buf
                buf = []
        if buf:
            yield buf

    def _iter_groups_with_lastflag(self, items, group_size):
        it = iter(self._iter_groups(items, group_size))
        try:
            prev = next(it)
        except StopIteration:
            return
        for cur in it:
            yield prev, False
            prev = cur
        yield prev, True

    @contextmanager
    def _batchnorm_eval_ctx(self, modules=None):
        modules = self.modules() if modules is None else modules
        states = []
        for module in modules:
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                states.append((module, module.training))
                module.eval()
        try:
            yield
        finally:
            for module, was_training in states:
                module.train(was_training)

    def _ensure_global_norm_bbox(self, props, global_boxes, img_info):
        if props is None or len(props) == 0:
            return
        disable_gpos_cfg = bool(getattr(self.ori_cfg.MODEL.ROI_RELATION_HEAD, "DISABLE_GLOBAL_POSITION", False))
        if disable_gpos_cfg:
            return
        if props.has_field("global_norm_bbox") or (not props.has_field("original_indices")):
            return
        try:
            w_norm = float(img_info['width'])
            h_norm = float(img_info['height'])
            if w_norm <= 0 or h_norm <= 0:
                return
            idx = props.get_field("original_indices").to(torch.long)
            if idx.numel() == 0 or int(idx.max().item()) >= len(global_boxes.bbox):
                return
            bb_g = global_boxes.bbox[idx].to(torch.float32)
            if bb_g.size(1) >= 5:
                cx, cy, w_box, h_box = bb_g[:, 0], bb_g[:, 1], bb_g[:, 2], bb_g[:, 3]
                gpos = torch.stack([cx / w_norm, cy / h_norm, w_box / w_norm, h_box / h_norm], dim=1)
            else:
                x1, y1, x2b, y2b = bb_g[:, 0], bb_g[:, 1], bb_g[:, 2], bb_g[:, 3]
                cx = (x1 + x2b) * 0.5
                cy = (y1 + y2b) * 0.5
                w_box = (x2b - x1).clamp(min=0)
                h_box = (y2b - y1).clamp(min=0)
                gpos = torch.stack([cx / w_norm, cy / h_norm, w_box / w_norm, h_box / h_norm], dim=1)
            props.add_field("global_norm_bbox", torch.clamp(gpos, 0.0, 1.0).to(props.bbox.device))
        except Exception:
            return

    def _preserve_sgdet_patch_training_labels(self) -> bool:
        cfg_patching = getattr(self.ori_cfg, "PATCHING", object())
        cfg_sgdet = getattr(cfg_patching, "SGDET", object())
        return bool(getattr(cfg_sgdet, "PRESERVE_PATCH_TRAINING_LABELS", True))

    def _get_model_device(self, fallback_tensor):
        try:
            return next(self.parameters()).device
        except StopIteration:
            return fallback_tensor.device

    def _prepare_relation_image_inputs(
            self,
            padded_img_tensor,
            target,
            img_idx,
            global_boxes,
            *,
            scale_factor=None,
            boxes_are_padded=False,
            detach_unpadded_to_cpu=False,
            align_global_box_size=False,
    ):
        img_info, unpadded_ori_img = self.get_original_image_data(target, img_idx, padded_img_tensor)
        if detach_unpadded_to_cpu and torch.is_tensor(unpadded_ori_img) and unpadded_ori_img.is_cuda:
            unpadded_ori_img = unpadded_ori_img.detach().cpu()

        if boxes_are_padded:
            global_det_box_ori = self._scale_boxlist_pad2ori(global_boxes, img_info, scale_factor)
        else:
            global_det_box_ori = global_boxes
            if align_global_box_size and global_det_box_ori is not None:
                try:
                    global_det_box_ori.size = (int(img_info['width']), int(img_info['height']))
                except Exception:
                    pass

        return img_info, unpadded_ori_img, global_det_box_ori

    def _get_relation_diag_img_key(self, img_info=None, fallback_idx=None):
        """Build a stable per-image key for relation-pair coverage state."""
        if isinstance(img_info, dict):
            for field in ("ori_filename", "filename"):
                value = img_info.get(field, None)
                if value is not None:
                    value = str(value).strip()
                    if value:
                        return f"file:{value}"
            for field in ("image_id", "id"):
                value = img_info.get(field, None)
                if value is not None:
                    value = str(value).strip()
                    if value:
                        return f"{field}:{value}"
        if fallback_idx is not None:
            return f"idx:{fallback_idx}"
        return "idx:unknown"

    def _init_relation_pair_coverage(self, rel_pairs_g, num_boxes):
        pair_count = int(rel_pairs_g.size(0)) if (rel_pairs_g is not None) else 0
        adj = self._build_pair_adjacency(rel_pairs_g, num_boxes) if pair_count > 0 else None
        covered_mask = np.zeros((pair_count,), dtype=bool) if pair_count > 0 else None
        return pair_count, adj, covered_mask, []

    def _forward_relation_gtbox_by_patches(
            self,
            imgs,
            targets,
            logger=None,
            ite=None,
            *,
            MUL=None,
            m=None,
            val=None,
            vae=None,
            bce=None,
            amp_scaler=None,
            ensure_predict_logits=False,
    ):
        """Canonical GT-box relation path shared by Predcls/Sgcls."""
        if self.training:
            if (not ensure_predict_logits) and self.roi_heads and getattr(self.ori_cfg, "CFA_pre", None) == 'extract_aug':
                x = self.extract_feat(imgs)
                proposals = targets
                return self.roi_heads(x, proposals, targets, logger, ite=ite, OBj=self.roi_head)

            return self._forward_relation_by_patches_train_gtbox(
                imgs,
                targets,
                logger=logger,
                ite=ite,
                MUL=MUL,
                m=m,
                val=val,
                vae=vae,
                bce=bce,
                amp_scaler=amp_scaler,
                ensure_predict_logits=ensure_predict_logits,
            )

        return self._forward_relation_by_patches_eval(
            imgs,
            targets,
            logger=logger,
            ite=ite,
            MUL=MUL,
            m=m,
            val=val,
            vae=vae,
            mode='test',
            ensure_predict_logits=ensure_predict_logits,
        )





    def _run_sgdet_detector_stage(self, imgs, targets):
        proposals = []
        scale_factors = []
        for i in range(len(imgs)):
            det_box, scale = self.batch(imgs[i].unsqueeze(0), [targets[i]])
            proposals.append(det_box)
            scale_factors.append(scale)
        return proposals, scale_factors

    def _get_sgdet_train_settings(self):
        cfg_patching = getattr(self.ori_cfg, 'PATCHING', object())
        cfg_gm = getattr(cfg_patching, 'GLOBAL_MEMORY', object())
        group_size = max(int(getattr(cfg_gm, 'GROUP_SIZE', 2)), 1)
        return {
            "use_rel_scores_train": bool(getattr(cfg_patching, 'USE_REL_SCORES_TRAIN', False)),
            "use_fallback_train": bool(getattr(cfg_patching, 'USE_FALLBACK_TRAIN', False)),
            "lambda_fb": float(getattr(self.ori_cfg, 'FALLBACK_LOSS_WEIGHT', 0.5)),
            "use_gm_sgdet": self._use_global_memory_for_sgdet(),
            "group_size": group_size,
            "is_distributed": self._is_distributed_training(),
        }

    def _finalize_sgdet_train_losses(self, losses_for_logging, device, patches_count, accum_w, ite):
        if (accum_w is None) or (accum_w <= 0.0):
            print("Warning: no valid Sgdet patches were processed; skipping gradient normalization.")
            return {}


        cfg_patching = getattr(self.ori_cfg, 'PATCHING', object())
        min_accum_weight = float(getattr(cfg_patching, 'MIN_ACCUM_WEIGHT', 1e-6))
        max_accum_weight = float(getattr(cfg_patching, 'MAX_ACCUM_WEIGHT', 1e9))

        accum_w = float(max(min(float(accum_w), max_accum_weight), min_accum_weight))

        denom_local = float(accum_w)
        denom = denom_local
        is_distributed = self._is_distributed_training()

        if is_distributed:
            ws = dist.get_world_size()
            denom_t = torch.tensor([denom_local], device=device, dtype=torch.float32)
            dist.all_reduce(denom_t, op=dist.ReduceOp.SUM)
            denom_global = float(denom_t.item())
            scale = float(ws) / max(denom_global, min_accum_weight)
        else:
            scale = 1.0 / max(denom, min_accum_weight)

        total_grad_norm_val = 0.0
        try:
            tg = torch.nn.utils.clip_grad_norm_(self.parameters(), float('inf'))
            total_grad_norm_val = tg.item() if torch.is_tensor(tg) else float(tg)
        except Exception:
            pass

        for param in self.parameters():
            if param.grad is not None:
                param.grad.mul_(scale)

        denom_for_log = max(denom_local, min_accum_weight) if is_distributed else max(denom, min_accum_weight)
        final_loss_dict = {
            name: torch.as_tensor(value / denom_for_log, device=device, dtype=torch.float32)
            for name, value in losses_for_logging.items()
        }

        if hasattr(self, 'ori_cfg') and getattr(getattr(self.ori_cfg, 'SWANLAB', object()), 'ENABLE', False):
            try:
                log_data = {}
                for loss_key, loss_val in final_loss_dict.items():
                    log_data[f'train_patch/{loss_key}'] = float(loss_val.item())
                log_data['train_patch/num_processed_patches'] = int(patches_count)
                log_data['train_grads/total_norm'] = float(total_grad_norm_val)
                log_data['train_patch/accum_weight_local'] = float(denom_local)
                if is_distributed:
                    log_data['train_patch/ddp_grad_scale'] = float(scale)
                if get_rank() == 0 and 'swanlab_run' in globals() and swanlab_run is not None:
                    swanlab_run.log(log_data)
            except Exception:
                pass

        final_loss_dict['patches_iter_total'] = torch.as_tensor(int(patches_count), device=device)
        final_loss_dict["gradient_accumulated"] = True
        final_loss_dict['accum_weight'] = torch.as_tensor(float(denom_local), device=device)
        return final_loss_dict

    def _finalize_sgdet_eval_results(
            self,
            all_results,
            losses_for_logging,
            total_patches_processed,
            imgs,
            targets,
            ite,
            batch_has_validation,
    ):
        if batch_has_validation and total_patches_processed > 0:
            print(f"\n--- [Validation finalize] processed_patches={total_patches_processed} ---")
            final_loss_dict = {
                loss_key: val / total_patches_processed
                for loss_key, val in losses_for_logging.items()
            }
            print("Validation Losses For Batch:", final_loss_dict)
            if hasattr(self, 'ori_cfg') and getattr(getattr(self.ori_cfg, 'SWANLAB', object()), 'ENABLE', False):
                log_data = {}
                for loss_key, loss_val in final_loss_dict.items():
                    log_data[f'val_patch/{loss_key}'] = loss_val
                log_data['val_patch/num_processed_patches'] = total_patches_processed
                swanlab.log(log_data, step=ite)

        print("\n--- [Inference/Validation finalize] ---")
        for i in range(len(all_results)):
            assert all_results[i] is not None, f"all_results[{i}] is None"
            for field_name in ['pred_labels', 'pred_scores', 'rel_pair_idxs', 'pred_rel_scores', 'pred_rel_labels']:
                assert all_results[i].has_field(field_name), f"missing field {field_name} in result[{i}]"

        for i in range(len(all_results)):
            if all_results[i] is None:
                img_info = self.get_original_image_data(targets[i], i, imgs[i])[0]
                all_results[i] = self._empty_relation_result(img_info, device=imgs[i].device)

        return all_results

    def _forward_relation_sgdet_train(
            self,
            imgs,
            targets,
            proposals,
            scale_factors,
            logger=None,
            ite=None,
            *,
            MUL=None,
            m=None,
            val=None,
            vae=None,
            amp_scaler=None,
    ):
        nullcontext = self._get_nullcontext()
        losses_for_logging = {}
        total_patches_processed = 0
        patches_count = 0
        accum_w = 0.0
        device = self._get_model_device(imgs[0])

        settings = self._get_sgdet_train_settings()
        use_rel_scores_train = settings["use_rel_scores_train"]
        use_fallback_train = settings["use_fallback_train"]
        lambda_fb = settings["lambda_fb"]
        use_gm_sgdet = settings["use_gm_sgdet"]
        group_size_cfg = settings["group_size"]
        is_distributed = settings["is_distributed"]

        for k in range(len(imgs)):
            img_info, unpadded_ori_img, global_det_box_ori = self._prepare_relation_image_inputs(
                imgs[k],
                targets[k],
                k,
                proposals[k],
                scale_factor=scale_factors[k],
                boxes_are_padded=True,
                detach_unpadded_to_cpu=True,
            )
            diag_img_key = self._get_relation_diag_img_key(img_info, k)

            if len(global_det_box_ori) == 0:
                continue

            p5_feat = None
            lb_meta = None
            if use_gm_sgdet:
                try:
                    with torch.no_grad():
                        S = 1024
                        input_tensor = unpadded_ori_img.unsqueeze(0).float()
                        letterboxed_img, lb_meta = letterbox_resize_tensor(input_tensor, dst_size=S)
                        g_img_input = letterboxed_img.to(device)
                        g_feats = self.backbone(g_img_input)
                        if self.neck:
                            g_feats = self.neck(g_feats)
                        p5_feat = g_feats[3].detach()
                        del g_img_input, g_feats, letterboxed_img
                        torch.cuda.empty_cache()
                except Exception:
                    p5_feat = None
                    lb_meta = None
            else:
                pass

            patch_rel_pairs_g, patch_rel_labels_g, rel_scores_g = None, None, None
            with torch.no_grad():
                if use_rel_scores_train:
                    _, rel_labels_list, rel_pairs_list, _, rel_scores_list = \
                        self.roi_heads.relation.samp_processor.detect_relsample(
                            [global_det_box_ori], [targets[k]], return_scores=True
                        )
                    patch_rel_pairs_g = rel_pairs_list[0]
                    patch_rel_labels_g = rel_labels_list[0]
                    rel_scores_g = rel_scores_list[0]
                else:
                    _, rel_labels_list, rel_pairs_list, _ = \
                        self.roi_heads.relation.samp_processor.detect_relsample(
                            [global_det_box_ori], [targets[k]], return_scores=False
                        )
                    patch_rel_pairs_g = rel_pairs_list[0]
                    patch_rel_labels_g = rel_labels_list[0]
                    rel_scores_g = None

                if getattr(self, 'relml_enable', False) and (patch_rel_pairs_g is not None) and (patch_rel_pairs_g.numel() > 0):
                    _, _, rel_scores_g2 = self._rank_rel_pairs_global(
                        unpadded_ori_img, img_info, global_det_box_ori, patch_rel_pairs_g, patch_rel_labels_g
                    )
                    rel_scores_g = rel_scores_g2

            rel_pairs_g, rel_labels_g, fallback_universe_meta = self._get_train_fallback_relation_universe(
                device,
                global_det_box_ori,
                targets[k],
                default_pairs=patch_rel_pairs_g,
                default_labels=patch_rel_labels_g,
            )
            use_sgdet_fallback_all_pairs = bool(fallback_universe_meta.get("all_pairs_universe", False))

            N = len(global_det_box_ori)
            K, adj, covered_mask, _ = self._init_relation_pair_coverage(rel_pairs_g, N)

            patch_processor = self._process_patches(
                k, imgs[k], targets[k], global_det_box_ori, scale_factors[k],
                mode='train', ite=ite, rel_pairs=patch_rel_pairs_g, rel_labels=patch_rel_labels_g
            )

            group_size = group_size_cfg if (use_gm_sgdet and p5_feat is not None and lb_meta is not None) else 1
            if group_size < 1:
                group_size = 1

            for _, (group, is_last_group) in enumerate(self._iter_groups_with_lastflag(patch_processor, group_size)):
                try:
                    can_no_sync = is_distributed and hasattr(self, "no_sync")
                except Exception:
                    can_no_sync = False

                ddp_ctx = self.no_sync() if (can_no_sync and (not is_last_group)) else nullcontext()

                with ddp_ctx:
                    N_det = len(global_det_box_ori)
                    group_memory = None
                    if use_gm_sgdet and (p5_feat is not None) and (lb_meta is not None):
                        try:
                            group_inds_list = []
                            for patch_data in group:
                                p_det_box = patch_data["patch_det_box"]
                                if p_det_box is not None and p_det_box.has_field("original_indices"):
                                    p_inds = p_det_box.get_field("original_indices")
                                    if torch.is_tensor(p_inds) and p_inds.numel() > 0:
                                        group_inds_list.append(p_inds)

                            if group_inds_list:
                                group_inds = torch.unique(torch.cat(group_inds_list, dim=0))
                                group_inds = group_inds[(group_inds >= 0) & (group_inds < N_det)]
                            else:
                                group_inds = None

                            if torch.is_tensor(group_inds) and group_inds.numel() > 0:
                                D = int(self.global_entity_encoder.embed_dim)
                                group_memory = global_det_box_ori.bbox.new_zeros((N_det, D))
                                memory_sel = self.global_entity_encoder(
                                    p5_feat,
                                    global_det_box_ori.bbox[group_inds],
                                    lb_meta,
                                )
                                group_memory[group_inds] = memory_sel
                                del memory_sel
                            else:
                                pass
                        except Exception:
                            group_memory = None
                    else:
                        pass

                    group_loss = torch.zeros((), device=device)

                    for patch_data in group:
                        p_det_box = patch_data["patch_det_box"]
                        patch_target = patch_data["patch_target"]

                        if use_gm_sgdet and (group_memory is not None) and p_det_box is not None and p_det_box.has_field("original_indices"):
                            try:
                                p_inds = p_det_box.get_field("original_indices").to(torch.long)
                                p_inds = p_inds[(p_inds >= 0) & (p_inds < group_memory.size(0))]
                                if p_inds.numel() > 0:
                                    p_det_box.add_field("global_memory", group_memory[p_inds])
                                    if patch_target is not None:
                                        patch_target.add_field("global_memory", group_memory[p_inds])
                            except Exception:
                                pass


                        try:
                            _, _, patch_detector_losses = self.roi_heads(
                                patch_data["patch_feature"], [p_det_box], [patch_target],
                                logger, ite=ite, OBj=self.roi_head, s_f=[scale_factors[k]], MUL=MUL, m=m, val=val, vae=vae,
                            )
                        finally:
                            if p_det_box is not None and p_det_box.has_field("global_memory"):
                                del p_det_box.extra_fields["global_memory"]
                            if patch_target is not None and patch_target.has_field("global_memory"):
                                del patch_target.extra_fields["global_memory"]

                        if patch_detector_losses:
                            total_loss_for_patch = sum(patch_detector_losses.values())
                            group_loss = group_loss + total_loss_for_patch
                            for ln, lv in patch_detector_losses.items():
                                losses_for_logging[ln] = losses_for_logging.get(ln, 0.0) + float(lv.detach().item())
                            accum_w += 1.0
                            patches_count += 1

                        if covered_mask is not None:
                            inds = (
                                p_det_box.get_field("original_indices")
                                if (p_det_box is not None and p_det_box.has_field("original_indices"))
                                else None
                            )
                            if inds is not None and torch.is_tensor(inds) and inds.numel() > 0:
                                self._mark_covered_pairs_for_patch_valid(
                                    covered_mask,
                                    inds,
                                    adj,
                                    N,
                                    rel_pairs=rel_pairs_g,
                                    global_boxes=global_det_box_ori,
                                    patch_info=patch_data.get("patch_info", None),
                                )
                    if torch.is_tensor(group_loss) and group_loss > 0:
                        if amp_scaler is not None:
                            amp_scaler.scale(group_loss).backward()
                        else:
                            group_loss.backward()

                    if group_memory is not None:
                        del group_memory
                    del group_loss
                    torch.cuda.empty_cache()

            cov_online = None
            pos_only = bool(
                getattr(getattr(self.ori_cfg, 'PATCHING', object()), 'RELATION_PATCH', {}).get('POSITIVE_ONLY', True)
            )
            if use_sgdet_fallback_all_pairs:
                pos_only = False

            if covered_mask is not None:
                cov_online = self._finalize_pair_coverage(
                    img_idx=diag_img_key, rel_pairs=rel_pairs_g, rel_labels=rel_labels_g,
                    covered_mask=covered_mask, positive_only=pos_only
                )

            cov_src = cov_online if (cov_online is not None) else getattr(self, "_rel_pair_coverage", {}).get(diag_img_key, None)
            can_do_fallback = (
                use_fallback_train and
                (cov_src is not None) and
                (rel_pairs_g is not None) and
                (rel_pairs_g.numel() > 0)
            )

            if can_do_fallback:
                uncovered_idx_np = cov_src.get("uncovered_idx_np", None)
                if uncovered_idx_np is not None and uncovered_idx_np.size > 0:
                    max_idx = int(uncovered_idx_np.max())
                    if max_idx >= int(rel_pairs_g.size(0)):
                        print(
                            f"[fallback][WARN] invalid uncovered pair index: {max_idx} >= {int(rel_pairs_g.size(0))}"
                        )
                    else:
                        rel_pairs_fb, rel_labels_fb = self._select_fallback_residual_pairs(
                            rel_pairs_g,
                            rel_labels_g,
                            cov_src,
                            proposals_global=global_det_box_ori,
                            is_training=self.training,
                        )
                        if rel_pairs_fb is None or rel_pairs_fb.numel() == 0:
                            continue

                        try:
                            S = int(self.ori_cfg.PATCHING.MODEL_INPUT_SIZE)
                        except Exception:
                            S = int(getattr(self.ori_cfg, "MODEL_INPUT_SIZE", 1024))

                        cfg_fb = getattr(getattr(self.ori_cfg, 'PATCHING', object()), 'FALLBACK', object())
                        use_lb_fb = bool(getattr(cfg_fb, 'USE_LETTERBOX', True))
                        lb_meta_fb = None

                        with self._batchnorm_eval_ctx():
                            with torch.no_grad():
                                if use_lb_fb:
                                    g_img_cpu, lb_meta_fb = letterbox_resize_tensor(
                                        unpadded_ori_img.unsqueeze(0).float(),
                                        dst_size=S
                                    )
                                else:
                                    g_img_cpu = F.interpolate(
                                        unpadded_ori_img.unsqueeze(0),
                                        size=(S, S),
                                        mode='bilinear',
                                        align_corners=False
                                    )
                                if not g_img_cpu.is_pinned():
                                    g_img_cpu = g_img_cpu.pin_memory()
                                g_img = g_img_cpu.to(device=device, non_blocking=True)
                                features_global = self.extract_feat(g_img)

                        props_fb_scaled, pairs_fb_local, labels_fb_local = self._build_fallback_subset_and_scale(
                            global_det_box_ori, rel_pairs_fb, rel_labels_fb, img_info, out_size=S, lb_meta=lb_meta_fb
                        )

                        with self._batchnorm_eval_ctx(self.roi_heads.modules()):
                            _, _, fb_losses = self.roi_heads(
                                features_global, [props_fb_scaled], None, logger,
                                ite=ite, OBj=self.roi_head, s_f=[[1.0, 1.0, 1.0]], MUL=MUL, m=m, val=val,
                                vae=vae,
                                precomputed_rel_pair_idxs=[pairs_fb_local],
                                precomputed_rel_labels=[labels_fb_local],
                            )

                        if fb_losses:
                            fb_total = sum(fb_losses.values()) if fb_losses else None
                            if torch.is_tensor(fb_total) and torch.isfinite(fb_total) and (fb_total > 0):
                                fb_total = fb_total * float(lambda_fb)
                                if amp_scaler is not None:
                                    amp_scaler.scale(fb_total).backward()
                                else:
                                    fb_total.backward()
                                for ln, lv in fb_losses.items():
                                    losses_for_logging[ln + "_fallback"] = losses_for_logging.get(
                                        ln + "_fallback", 0.0
                                    ) + float(lv.detach().item())
                                total_patches_processed += 1
                                accum_w += float(lambda_fb)

                        del features_global, g_img, props_fb_scaled, pairs_fb_local, labels_fb_local
                        torch.cuda.empty_cache()
                else:
                    pass
            else:
                reason = "rel_pairs_g is empty" if (rel_pairs_g is None or rel_pairs_g.numel() == 0) else "no uncovered relation pairs"

            del unpadded_ori_img, global_det_box_ori, rel_pairs_g

        return self._finalize_sgdet_train_losses(
            losses_for_logging,
            device=device,
            patches_count=patches_count,
            accum_w=accum_w,
            ite=ite,
        )

    def _forward_relation_sgdet_eval(
            self,
            imgs,
            targets,
            proposals,
            scale_factors,
            logger=None,
            ite=None,
            *,
            MUL=None,
            m=None,
            val=None,
            vae=None,
    ):
        all_results = []
        losses_for_logging = {}
        total_patches_processed = 0
        batch_has_validation = False
        device = self._get_model_device(imgs[0])
        use_rel_scores_test = bool(
            getattr(getattr(self.ori_cfg, 'PATCHING', object()), 'USE_REL_SCORES_TEST', False)
        )
        use_gm_sgdet = self._use_global_memory_for_sgdet()

        with torch.no_grad():
            for k in range(len(imgs)):

                img_info, unpadded_ori_img, global_det_box_ori = self._prepare_relation_image_inputs(
                    imgs[k],
                    targets[k],
                    k,
                    proposals[k],
                    scale_factor=scale_factors[k],
                    boxes_are_padded=True,
                )
                diag_img_key = self._get_relation_diag_img_key(img_info, k)

                is_validation = (targets is not None and targets[k] is not None and len(targets[k]) > 0)
                batch_has_validation = batch_has_validation or is_validation
                mode = 'val' if is_validation else 'test'

                if len(global_det_box_ori) == 0:
                    all_results.append(self._empty_relation_result(img_info, device=device))
                    continue

                if use_gm_sgdet and self.global_entity_encoder is not None:
                    S = 1024
                    input_tensor = unpadded_ori_img.unsqueeze(0).float()
                    letterboxed_img, lb_meta = letterbox_resize_tensor(input_tensor, dst_size=S)
                    g_img_input = letterboxed_img.to(device)

                    g_feats = self.backbone(g_img_input)
                    if self.neck:
                        g_feats = self.neck(g_feats)
                    p5_feat = g_feats[3].float()

                    sel_idx = self._select_global_memory_indices(
                        global_det_box_ori,
                        target=None,
                        test_topk=200,
                    )

                    N_all = len(global_det_box_ori)
                    D = int(self.global_entity_encoder.embed_dim)
                    memory_full = torch.zeros((N_all, D), device=p5_feat.device, dtype=torch.float32)

                    if sel_idx is not None and torch.is_tensor(sel_idx) and sel_idx.numel() > 0:
                        sel_idx = sel_idx.to(device=p5_feat.device, non_blocking=True).long()
                        boxes_for_pos = global_det_box_ori.bbox.detach().to(device=p5_feat.device).float()
                        with torch.cuda.amp.autocast(enabled=False):
                            memory_sel = self.global_entity_encoder(
                                p5_feat,
                                boxes_for_pos[sel_idx],
                                lb_meta,
                            )
                        memory_full[sel_idx] = memory_sel
                        del memory_sel

                    global_det_box_ori.add_field("global_memory", memory_full)

                    sel_n = int(sel_idx.numel()) if (sel_idx is not None and torch.is_tensor(sel_idx)) else 0
                    print(f">>> [Global Awareness/Eval] Image {k}: injected Top-K memory for {sel_n} boxes.")

                    del g_img_input, g_feats, letterboxed_img
                    torch.cuda.empty_cache()

                rel_pairs_g, rel_labels_g, rel_scores_g = None, None, None
                with torch.no_grad():
                    if use_rel_scores_test:
                        rel_pairs_g_list, rel_scores_list = (
                            self.roi_heads.relation.samp_processor.prepare_test_pairs(
                                device, [global_det_box_ori], return_scores=True
                            )
                        )
                        rel_pairs_g = rel_pairs_g_list[0]
                        rel_scores_g = rel_scores_list[0]
                    else:
                        rel_pairs_g_list = self.roi_heads.relation.samp_processor.prepare_test_pairs(
                            device, [global_det_box_ori], return_scores=False
                        )
                        rel_pairs_g = rel_pairs_g_list[0]
                        rel_scores_g = None

                    if getattr(self, 'relml_enable', False) and (rel_pairs_g is not None) and (
                            rel_pairs_g.numel() > 0):
                        _, _, rel_scores_g2 = self._rank_rel_pairs_global(
                            unpadded_ori_img, img_info, global_det_box_ori, rel_pairs_g, rel_labels_g
                        )
                        rel_scores_g = rel_scores_g2
                        print(">>> [RELML] global pair ranking complete.")

                N = len(global_det_box_ori)
                K, adj, covered_mask, _ = self._init_relation_pair_coverage(rel_pairs_g, N)
                use_actual_patch_coverage = self._use_actual_patch_pair_coverage_eval()
                pair_id_lookup = (
                    self._build_relation_pair_id_lookup(rel_pairs_g, N)
                    if use_actual_patch_coverage else None
                )
                geometric_covered_mask = (
                    np.zeros_like(covered_mask)
                    if use_actual_patch_coverage and covered_mask is not None else None
                )

                patch_processor = self._process_patches(
                    k, imgs[k], targets[k], global_det_box_ori, scale_factors[k],
                    mode=mode, ite=ite,
                    rel_pairs=rel_pairs_g, rel_labels=rel_labels_g, rel_scores=rel_scores_g
                )

                patch_results_for_image = []

                for patch_data in patch_processor:
                    patch_target = None
                    patch_detector_losses = None

                    if is_validation:
                        patch_target = self.create_patch_target_for_training(
                            patch_data["original_target"],
                            patch_data["patch_info"],
                            patch_data["patch_det_box"],
                        )
                        if len(patch_target) == 0:
                            print("     -- [skip] validation patch has no GT.")
                            del patch_data, patch_target
                            continue

                    _, patch_result, patch_detector_losses = self.roi_heads(
                        patch_data["patch_feature"],
                        [patch_data["patch_det_box"]],
                        [patch_target] if patch_target is not None else None,
                        logger, ite=ite, OBj=self.roi_head, s_f=[scale_factors[k]], MUL=MUL, m=m, val=val, vae=vae,
                    )

                    if is_validation and patch_detector_losses:
                        for loss_name, loss_value in patch_detector_losses.items():
                            losses_for_logging[loss_name] = losses_for_logging.get(loss_name, 0) + float(
                                loss_value.item()
                            )
                        total_patches_processed += 1

                    result_to_process = patch_result[0] if isinstance(patch_result, list) else patch_result
                    if result_to_process is None or len(result_to_process) == 0:
                        print("     -- [skip] empty patch relation result.")
                        del patch_data, patch_target, patch_result, patch_detector_losses
                        continue

                    global_result_for_patch = self.transform_patch_results_to_global(
                        patch_result=result_to_process,
                        patch_info=patch_data["patch_info"],
                    )
                    if global_result_for_patch is None:
                        print("     -- [skip] failed to map patch result back to global coordinates.")
                        del patch_data, patch_target, patch_result, patch_detector_losses, global_result_for_patch
                        continue

                    global_result_for_patch = self._tag_relation_result_source(global_result_for_patch, 0)
                    patch_results_for_image.append(global_result_for_patch.to('cpu'))

                    if covered_mask is not None:
                        pdbox = patch_data["patch_det_box"]
                        inds = (
                            pdbox.get_field('original_indices')
                            if (pdbox is not None and pdbox.has_field('original_indices'))
                            else None
                        )
                        self._mark_patch_eval_coverage(
                            covered_mask=covered_mask,
                            geometric_covered_mask=geometric_covered_mask,
                            patch_result=result_to_process,
                            patch_box=pdbox,
                            pair_id_lookup=pair_id_lookup,
                            indices_tensor=inds,
                            adj=adj,
                            n_boxes=N,
                            rel_pairs=rel_pairs_g,
                            global_boxes=global_det_box_ori,
                            patch_info=patch_data.get("patch_info", None),
                        )
                    del patch_data, patch_target, patch_result, patch_detector_losses, global_result_for_patch

                if hasattr(self, 'ori_cfg') and getattr(getattr(self.ori_cfg, 'SWANLAB', object()), 'ENABLE', False) \
                        and is_validation:
                    try:
                        heartbeat_log = {
                            'val_progress/heartbeat': 1,
                            'val_progress/images_processed_in_batch': k + 1,
                        }
                        swanlab.log(heartbeat_log, step=ite)
                        print(
                            f"Heartbeat logged to SwanLab for validation image {k + 1}/{len(imgs)} at iter {ite}."
                        )
                    except Exception as e:
                        print(f"SwanLab validation heartbeat failed at iter {ite}: {e}")

                cov_online = None
                if covered_mask is not None:
                    pos_only = bool(
                        getattr(getattr(self.ori_cfg, 'PATCHING', object()), 'RELATION_PATCH', {}).get(
                            'POSITIVE_ONLY', True
                        )
                    )

                    cov_online = self._finalize_pair_coverage(
                        img_idx=diag_img_key, rel_pairs=rel_pairs_g, rel_labels=rel_labels_g,
                        covered_mask=covered_mask, positive_only=pos_only,
                    )

                cov_src = cov_online if (cov_online is not None) else getattr(self, "_rel_pair_coverage", {}).get(diag_img_key, None)

                if (cov_src is not None) and (cov_src.get("uncovered_idx_np", None) is not None) and (
                        cov_src["uncovered_idx_np"].size > 0):
                    rel_pairs_fb, rel_labels_fb = self._select_fallback_residual_pairs(
                        rel_pairs_g,
                        None,
                        cov_src,
                        proposals_global=global_det_box_ori,
                        is_training=False,
                    )
                    if rel_pairs_fb is None or rel_pairs_fb.numel() == 0:
                        continue

                    try:
                        S_fb = int(self.ori_cfg.PATCHING.MODEL_INPUT_SIZE)
                    except Exception:
                        S_fb = int(getattr(self.ori_cfg, "MODEL_INPUT_SIZE", 1024))

                    props_fb_scaled, pairs_fb_local, labels_fb_local = self._build_fallback_subset_and_scale(
                        global_det_box_ori, rel_pairs_fb, rel_labels_fb, img_info, out_size=S_fb
                    )

                    if props_fb_scaled.bbox.size(1) == 5:
                        assert (props_fb_scaled.bbox[:, :4] >= 0).all() and (
                            props_fb_scaled.bbox[:, :4] <= S_fb
                        ).all(), (
                            f"props_fb_scaled OBB out of bounds: "
                            f"{props_fb_scaled.bbox[:, :4].min().item()},{props_fb_scaled.bbox[:, :4].max().item()}"
                        )
                    else:
                        assert (props_fb_scaled.bbox >= 0).all() and \
                               (props_fb_scaled.bbox[:, [0, 2]] <= S_fb).all() and \
                               (props_fb_scaled.bbox[:, [1, 3]] <= S_fb).all(), (
                                   f"props_fb_scaled HBB out of bounds: "
                                   f"{props_fb_scaled.bbox.min().item()},{props_fb_scaled.bbox.max().item()}"
                               )

                    targets_for_fallback = None
                    if is_validation and targets[k] is not None and len(targets[k]) > 0:
                        original_gt_boxlist = targets[k]
                        scaled_gt_boxlist = original_gt_boxlist.copy_with_fields(original_gt_boxlist.fields())
                        H_orig, W_orig = float(img_info['height']), float(img_info['width'])
                        sx_gt, sy_gt = S_fb / W_orig, S_fb / H_orig

                        if scaled_gt_boxlist.bbox.size(1) == 5:
                            scaled_gt_boxlist.bbox = self._scale_obb_anisotropic_exact(
                                scaled_gt_boxlist.bbox, sx_gt, sy_gt
                            )
                            scaled_gt_boxlist.size = (int(S_fb), int(S_fb))
                            iou_pg = box_iou_rotated(
                                props_fb_scaled.bbox.float(),
                                scaled_gt_boxlist.bbox.float(),
                                mode='iou', aligned=False,
                            )
                            gt_keep_thr = float(getattr(self.ori_cfg, "FALLBACK_GT_IOU_THR", 0.5))
                            keep_gt = (iou_pg.max(dim=0).values >= gt_keep_thr)
                            scaled_gt_boxlist = scaled_gt_boxlist[keep_gt] if keep_gt.any() else scaled_gt_boxlist[:0]
                            targets_for_fallback = [scaled_gt_boxlist]
                        else:
                            scaled_gt_boxlist.bbox[:, [0, 2]] *= sx_gt
                            scaled_gt_boxlist.bbox[:, [1, 3]] *= sy_gt
                            scaled_gt_boxlist.size = (int(S_fb), int(S_fb))

                            gt = scaled_gt_boxlist.bbox
                            pr = props_fb_scaled.bbox
                            x1 = torch.max(pr[:, None, 0], gt[None, :, 0])
                            y1 = torch.max(pr[:, None, 1], gt[None, :, 1])
                            x2 = torch.min(pr[:, None, 2], gt[None, :, 2])
                            y2 = torch.min(pr[:, None, 3], gt[None, :, 3])
                            inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
                            area_pr = ((pr[:, 2] - pr[:, 0]) * (pr[:, 3] - pr[:, 1]))[:, None]
                            area_gt = ((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]))[None, :]
                            iou_pg = inter / (area_pr + area_gt - inter + 1e-7)
                            gt_keep_thr = float(getattr(self.ori_cfg, "FALLBACK_GT_IOU_THR", 0.5))
                            keep_gt = (iou_pg.max(dim=0).values >= gt_keep_thr)
                            scaled_gt_boxlist = scaled_gt_boxlist[keep_gt] if keep_gt.any() else scaled_gt_boxlist[:0]
                            targets_for_fallback = [scaled_gt_boxlist]

                    g_img = F.interpolate(
                        unpadded_ori_img.unsqueeze(0),
                        size=(S_fb, S_fb),
                        mode='bilinear',
                        align_corners=False,
                    )
                    features_global = self.extract_feat(g_img)

                    assert pairs_fb_local is not None and pairs_fb_local.numel() > 0
                    assert (pairs_fb_local >= 0).all(), f"pairs_fb_local has -1: {pairs_fb_local.min().item()}"
                    assert int(pairs_fb_local.max().item()) < len(props_fb_scaled), (
                        f"pairs_fb_local max={pairs_fb_local.max().item()} >= num_props={len(props_fb_scaled)}"
                    )

                    _, fb_result, _ = self.roi_heads(
                        features_global, [props_fb_scaled],
                        targets_for_fallback,
                        logger, ite=ite, OBj=self.roi_head, s_f=[[1.0, 1.0, 1.0]], MUL=MUL, m=m, val=val,
                        vae=vae,
                        precomputed_rel_pair_idxs=[pairs_fb_local],
                        precomputed_rel_labels=[labels_fb_local] if labels_fb_local is not None else None,
                    )
                    fb_result = fb_result[0] if isinstance(fb_result, list) else fb_result
                    fb_result = self._rescale_result_to_full(fb_result, img_info, S_fb)
                    if hasattr(fb_result, 'size') and fb_result.size == (img_info['height'], img_info['width']):
                        fb_result.size = (img_info['width'], img_info['height'])
                    fb_result = self._tag_relation_result_source(fb_result, 1)
                    patch_results_for_image.append(fb_result.to('cpu'))

                    del g_img, features_global, props_fb_scaled, pairs_fb_local, labels_fb_local, targets_for_fallback
                    torch.cuda.empty_cache()
                else:
                    print("[Eval-Fallback] no uncovered relation pairs or coverage stats unavailable.")

                if patch_results_for_image:
                    merged_result = self.merge_patch_relation_results(patch_results_for_image, img_info)

                    merged = merged_result
                    B = merged.bbox.float()
                    n = B.size(0)
                    print("merged boxes:", n)

                    if n > 1:
                        ious = box_iou_rotated(B, B)
                        ious.fill_diagonal_(0)
                        dup_mask = (ious > 0.8)
                        print("boxes_with_dup:", int(dup_mask.any(1).sum().item()), "/", n)

                    if merged.has_field("rel_pair_idxs"):
                        pairs = merged.get_field("rel_pair_idxs")
                        print("rels:", pairs.size(0), "uniq_pairs:", torch.unique(pairs, dim=0).size(0))

                    for fld, shp, dt in [
                        ('rel_pair_idxs', (0, 2), torch.long),
                        ('pred_rel_labels', (0,), torch.long),
                        ('pred_rel_scores', (0,), torch.float32),
                    ]:
                        if not merged_result.has_field(fld):
                            dev = merged_result.bbox.device
                            merged_result.add_field(fld, torch.empty(shp, dtype=dt, device=dev))


                    all_results.append(merged_result)
                    del merged_result
                else:
                    all_results.append(self._empty_relation_result(img_info, device=device))

                del patch_results_for_image, unpadded_ori_img, global_det_box_ori, rel_pairs_g
                torch.cuda.empty_cache()

        return self._finalize_sgdet_eval_results(
            all_results,
            losses_for_logging,
            total_patches_processed,
            imgs,
            targets,
            ite,
            batch_has_validation,
        )

    def _forward_relation_by_patches_eval(
            self,
            imgs,
            targets,
            logger=None,
            ite=None,
            *,
            MUL=None,
            m=None,
            val=None,
            vae=None,
            mode='test',
            ensure_predict_logits=False,
    ):
        """Run relation inference on selected patches and the residual fallback branch."""
        if imgs is None or len(imgs) == 0:
            return []
        if targets is None:
            raise ValueError("targets must be provided for GT-box relation patch inference")
        if self.roi_heads is None:
            raise ValueError("roi_heads is None; cannot run relation inference")

        device = self._get_model_device(imgs[0])
        all_results = []

        cfg_patching = getattr(self.ori_cfg, 'PATCHING', object())
        use_gm_gtbox = self._use_global_memory_for_gtbox()


        use_fallback_eval = bool(getattr(cfg_patching, 'USE_FALLBACK_EVAL', False))
        cfg_fb = getattr(cfg_patching, 'FALLBACK', object())
        use_lb_fb = bool(getattr(cfg_fb, 'USE_LETTERBOX', True))

        with torch.no_grad():
            for k in range(len(imgs)):
                img_info, unpadded_ori_img, global_det_box_ori = self._prepare_relation_image_inputs(
                    imgs[k],
                    targets[k],
                    k,
                    targets[k],
                    boxes_are_padded=False,
                    align_global_box_size=True,
                )
                diag_img_key = self._get_relation_diag_img_key(img_info, k)
                if global_det_box_ori is None or len(global_det_box_ori) == 0:
                    all_results.append(self._empty_relation_result(img_info, device=device))
                    continue

                # Global memory is computed only for the patch expert.
                p5_feat = None
                lb_meta = None
                memory_full = None
                memory_filled = None

                if use_gm_gtbox:
                    try:
                        Sg = 1024
                        input_tensor = unpadded_ori_img.unsqueeze(0).float()
                        letterboxed_img, lb_meta = letterbox_resize_tensor(input_tensor, dst_size=Sg)
                        g_img_input = letterboxed_img.to(device)

                        g_feats = self.backbone(g_img_input)
                        if self.neck:
                            g_feats = self.neck(g_feats)
                        p5_feat = g_feats[3].detach()

                        del g_img_input, g_feats, letterboxed_img
                        torch.cuda.empty_cache()

                        N_det = len(global_det_box_ori)
                        if N_det > 0:
                            memory_full = global_det_box_ori.bbox.new_zeros(
                                (N_det, int(self.global_entity_encoder.embed_dim)))
                            memory_filled = torch.zeros((N_det,), dtype=torch.bool, device=memory_full.device)
                    except Exception:
                        p5_feat = None
                        lb_meta = None
                        memory_full = None
                        memory_filled = None
                else:
                    pass

                # Patch coverage and fallback ownership share this pair universe.
                rel_pairs_g = None
                try:
                    rel_pairs_g_list = self.roi_heads.relation.samp_processor.prepare_test_pairs(
                        device, [global_det_box_ori], return_scores=False
                    )
                    rel_pairs_g = rel_pairs_g_list[0]
                except Exception:
                    rel_pairs_g = None
                N = len(global_det_box_ori)
                K, adj, covered_mask, _ = self._init_relation_pair_coverage(rel_pairs_g, N)
                use_actual_patch_coverage = self._use_actual_patch_pair_coverage_eval()
                pair_id_lookup = (
                    self._build_relation_pair_id_lookup(rel_pairs_g, N)
                    if use_actual_patch_coverage else None
                )
                geometric_covered_mask = (
                    np.zeros_like(covered_mask)
                    if use_actual_patch_coverage and covered_mask is not None else None
                )

                patch_processor = self._process_patches(
                    k, imgs[k], targets[k], global_det_box_ori, [1.0, 1.0, 1.0],
                    mode=mode, ite=ite,
                    rel_pairs=rel_pairs_g, rel_labels=None, rel_scores=None,
                )

                patch_results_for_image = []

                for patch_data in patch_processor:

                    if use_gm_gtbox and (memory_full is not None):
                        try:
                            p_box = patch_data["patch_det_box"]
                            if p_box is not None and p_box.has_field("original_indices"):
                                p_inds = p_box.get_field("original_indices").to(torch.long)
                                p_inds = p_inds[(p_inds >= 0) & (p_inds < memory_full.size(0))]
                                if p_inds.numel() > 0:
                                    missing = p_inds[~memory_filled[p_inds]] if (memory_filled is not None) else None
                                    if missing is not None and missing.numel() > 0:
                                        memory_sel = self.global_entity_encoder(
                                            p5_feat, global_det_box_ori.bbox[missing], lb_meta
                                        )
                                        memory_full[missing] = memory_sel
                                        memory_filled[missing] = True
                                    p_box.add_field("global_memory", memory_full[p_inds])
                        except Exception:
                            pass

                    if ensure_predict_logits:
                        try:
                            p_box = patch_data["patch_det_box"]
                            if p_box is not None and len(p_box) > 0 and p_box.has_field("labels") and (
                            not p_box.has_field("predict_logits")):
                                pinfo = patch_data.get("patch_info", {}) or {}
                                mh = int(pinfo.get("model_input_height", 1024))
                                mw = int(pinfo.get("model_input_width", 1024))
                                patch_img_metas = [{
                                    "filename": str(pinfo.get("filename", "")),
                                    "ori_shape": (mh, mw, 3),
                                    "img_shape": (mh, mw, 3),
                                    "pad_shape": (mh, mw, 3),
                                    "scale_factor": 1.0,
                                    "flip": False,
                                    "flip_direction": None,
                                    "img_norm_cfg": {"mean": [0, 0, 0], "std": [1, 1, 1], "to_rgb": True},
                                }]
                                bbox_results = self.roi_head.forward_train(
                                    patch_data["patch_feature"],
                                    patch_img_metas,
                                    [p_box],
                                    [p_box.bbox],
                                    [p_box.get_field("labels")],
                                    None, None,
                                    flag=True,
                                )
                                cls_score = bbox_results["cls_score"][:, POS]
                                p_box.add_field("predict_logits", cls_score)

                                logits = cls_score
                                all_labels = torch.argmax(logits[:, 1:], dim=1) + 1
                                p_box.add_field("pred_labels", all_labels)
                                obj_scores = torch.softmax(logits, 1).detach()
                                obj_score_ind = torch.arange(logits.shape[0], device=obj_scores.device) * logits.shape[
                                    1] + all_labels
                                obj_scores = obj_scores.view(-1)[obj_score_ind]
                                p_box.add_field("pred_scores", obj_scores)
                        except Exception:
                            pass


                    _, patch_result, _ = self.roi_heads(
                        patch_data["patch_feature"],
                        [patch_data["patch_det_box"]],
                        None,
                        logger, ite=ite, OBj=self.roi_head, s_f=[[1.0, 1.0, 1.0]],
                        MUL=MUL, m=m, val=val, vae=vae,
                    )

                    result_to_process = patch_result[0] if isinstance(patch_result, list) else patch_result
                    if result_to_process is None or len(result_to_process) == 0:
                        continue

                    global_result_for_patch = self.transform_patch_results_to_global(
                        patch_result=result_to_process,
                        patch_info=patch_data["patch_info"],
                    )
                    if global_result_for_patch is None or len(global_result_for_patch) == 0:
                        continue

                    global_result_for_patch = self._tag_relation_result_source(global_result_for_patch, 0)
                    patch_results_for_image.append(global_result_for_patch.to('cpu'))

                    if covered_mask is not None:
                        pdbox = patch_data["patch_det_box"]
                        inds = (pdbox.get_field('original_indices')
                                if (pdbox is not None and pdbox.has_field('original_indices'))
                                else None)
                        if inds is not None and torch.is_tensor(inds) and inds.numel() > 0:
                            self._mark_patch_eval_coverage(
                                covered_mask=covered_mask,
                                geometric_covered_mask=geometric_covered_mask,
                                patch_result=result_to_process,
                                patch_box=pdbox,
                                pair_id_lookup=pair_id_lookup,
                                indices_tensor=inds,
                                adj=adj,
                                n_boxes=N,
                                rel_pairs=rel_pairs_g,
                                global_boxes=global_det_box_ori,
                                patch_info=patch_data.get("patch_info", None),
                            )

                cov_online = None
                if covered_mask is not None and (rel_pairs_g is not None) and rel_pairs_g.numel() > 0:
                    cov_online = self._finalize_pair_coverage(
                        img_idx=diag_img_key, rel_pairs=rel_pairs_g, rel_labels=None,
                        covered_mask=covered_mask, positive_only=False,
                    )

                cov_src = cov_online if (cov_online is not None) else getattr(self, "_rel_pair_coverage", {}).get(diag_img_key,
                                                                                                                  None)
                selected_fallback_pairs = None

                if use_fallback_eval and cov_src is not None:
                    uncovered_idx_np = cov_src.get("uncovered_idx_np", None)
                    if uncovered_idx_np is not None and uncovered_idx_np.size > 0 and rel_pairs_g is not None and rel_pairs_g.numel() > 0:
                        rel_pairs_fb, rel_labels_fb = self._select_fallback_residual_pairs(
                            rel_pairs_g,
                            None,
                            cov_src,
                            proposals_global=global_det_box_ori,
                            is_training=False,
                        )
                        selected_fallback_pairs = rel_pairs_fb
                        if rel_pairs_fb is not None and rel_pairs_fb.numel() > 0:

                            try:
                                Sfb = int(getattr(cfg_fb, "INPUT_SIZE", 0))
                            except Exception:
                                Sfb = 0
                            if Sfb <= 0:
                                try:
                                    Sfb = int(self.ori_cfg.PATCHING.MODEL_INPUT_SIZE)
                                except Exception:
                                    Sfb = int(getattr(self.ori_cfg, "MODEL_INPUT_SIZE", 1024))

                            cpu_resize_fb = bool(getattr(cfg_fb, "CPU_RESIZE", True))

                            # Resize on CPU to avoid a full-image CUDA allocation spike.
                            input_tensor = unpadded_ori_img
                            if torch.is_tensor(input_tensor) and input_tensor.dim() == 3:
                                input_tensor = input_tensor.unsqueeze(0)
                            if cpu_resize_fb and torch.is_tensor(input_tensor) and input_tensor.is_cuda:
                                input_tensor = input_tensor.detach().cpu()
                            input_tensor = input_tensor.float()

                            lb_meta_fb = None
                            if use_lb_fb:
                                g_img_cpu, lb_meta_fb = letterbox_resize_tensor(input_tensor, dst_size=Sfb)
                            else:
                                g_img_cpu = F.interpolate(
                                    input_tensor,
                                    size=(int(Sfb), int(Sfb)),
                                    mode='bilinear',
                                    align_corners=False
                                )

                            if cpu_resize_fb:
                                try:
                                    if not g_img_cpu.is_pinned():
                                        g_img_cpu = g_img_cpu.pin_memory()
                                except Exception:
                                    pass
                                g_img = g_img_cpu.to(device=device, non_blocking=True)
                            else:
                                g_img = g_img_cpu.to(device=device)

                            props_fb_scaled, pairs_fb_local, labels_fb_local = self._build_fallback_subset_and_scale(
                                global_det_box_ori, rel_pairs_fb, rel_labels_fb, img_info, out_size=Sfb, lb_meta=lb_meta_fb
                            )
                            features_global = self.extract_feat(g_img)
                            if ensure_predict_logits:
                                try:
                                    if (props_fb_scaled is not None) and (len(props_fb_scaled) > 0) and (
                                    not props_fb_scaled.has_field("predict_logits")):
                                        mh = mw = int(Sfb)
                                        fb_img_metas = [{
                                            "filename": "fallback_global",
                                            "ori_shape": (mh, mw, 3),
                                            "img_shape": (mh, mw, 3),
                                            "pad_shape": (mh, mw, 3),
                                            "scale_factor": 1.0,
                                            "flip": False,
                                            "flip_direction": None,
                                            "img_norm_cfg": {"mean": [0, 0, 0], "std": [1, 1, 1], "to_rgb": True},
                                        }]


                                        if props_fb_scaled.has_field("labels"):
                                            fb_labels = props_fb_scaled.get_field("labels")
                                        else:
                                            fb_labels = torch.zeros((len(props_fb_scaled),), dtype=torch.long,
                                                                    device=props_fb_scaled.bbox.device)

                                        with torch.no_grad():
                                            bbox_results = self.roi_head.forward_train(
                                                features_global,
                                                fb_img_metas,
                                                [props_fb_scaled],
                                                [props_fb_scaled.bbox],
                                                [fb_labels],
                                                None, None,
                                                flag=True,
                                            )

                                        cls_score = bbox_results["cls_score"]


                                        if isinstance(cls_score, (list, tuple)):
                                            cls_score = cls_score[-1]
                                        if cls_score.dim() == 3:
                                            cls_score = cls_score[:, -1, :]


                                        props_fb_scaled.add_field("predict_logits", cls_score)


                                        all_labels = torch.argmax(cls_score[:, 1:], dim=1) + 1
                                        props_fb_scaled.add_field("pred_labels", all_labels)
                                        obj_scores = torch.softmax(cls_score, 1).detach()
                                        obj_score_ind = torch.arange(cls_score.shape[0], device=obj_scores.device) * \
                                                        cls_score.shape[1] + all_labels
                                        props_fb_scaled.add_field("pred_scores", obj_scores.view(-1)[obj_score_ind])
                                except Exception as e:
                                    print(f"[WARN][fallback] ensure_predict_logits failed: {e}")

                            _, fb_result, _ = self.roi_heads(
                                features_global, [props_fb_scaled],
                                None,
                                logger, ite=ite, OBj=self.roi_head, s_f=[[1.0, 1.0, 1.0]],
                                MUL=MUL, m=m, val=val, vae=vae,
                                precomputed_rel_pair_idxs=[pairs_fb_local],
                                precomputed_rel_labels=[labels_fb_local] if labels_fb_local is not None else None,
                            )

                            fb_result = fb_result[0] if isinstance(fb_result, list) else fb_result
                            fb_result = self._rescale_result_to_full(fb_result, img_info, Sfb, lb_meta=lb_meta_fb)
                            if hasattr(fb_result, 'size') and fb_result.size == (img_info['height'], img_info['width']):
                                fb_result.size = (img_info['width'], img_info['height'])

                            fb_result = self._tag_relation_result_source(fb_result, 1)
                            patch_results_for_image.append(fb_result.to('cpu'))

                            del g_img, features_global, props_fb_scaled, pairs_fb_local, labels_fb_local
                            torch.cuda.empty_cache()

                if patch_results_for_image:
                    merged_result = self.merge_patch_relation_results(patch_results_for_image, img_info)
                else:
                    merged_result = self._empty_relation_result(img_info, device=device)

                # Empty outputs still need the evaluator's relation fields.
                for fld, shp, dt in [
                    ('rel_pair_idxs', (0, 2), torch.long),
                    ('pred_rel_labels', (0,), torch.long),
                    ('pred_rel_scores', (0,), torch.float32),
                ]:
                    if not merged_result.has_field(fld):
                        merged_result.add_field(fld, torch.empty(shp, dtype=dt, device=merged_result.bbox.device))

                all_results.append(merged_result)
                del merged_result, patch_results_for_image, unpadded_ori_img, global_det_box_ori, rel_pairs_g
                torch.cuda.empty_cache()

        return all_results

    def _forward_relation_by_patches_train_gtbox(
            self,
            imgs,
            targets,
            logger=None,
            ite=None,
            *,
            MUL=None,
            m=None,
            val=None,
            vae=None,
            bce=None,
            amp_scaler=None,
            ensure_predict_logits=False,
    ):
        if imgs is None or len(imgs) == 0:
            return {}
        if targets is None:
            raise ValueError("targets must be provided for GT-box patch training")
        if self.roi_heads is None:
            raise ValueError("roi_heads is None; cannot run relation training")

        device = self._get_model_device(imgs[0])
        nullcontext = self._get_nullcontext()

        cfg_patching = getattr(self.ori_cfg, 'PATCHING', object())
        cfg_fb = getattr(cfg_patching, 'FALLBACK', object())
        cfg_gm = getattr(cfg_patching, 'GLOBAL_MEMORY', object())

        use_lb_fb = bool(getattr(cfg_fb, 'USE_LETTERBOX', True))
        use_gm_gtbox = self._use_global_memory_for_gtbox()
        GROUP_SIZE = max(int(getattr(cfg_gm, 'GROUP_SIZE', 2)), 1)
        pair_norm_enabled = self._is_pair_normalized_rel_loss_enabled()
        use_fallback_train = bool(getattr(cfg_patching, 'USE_FALLBACK_TRAIN', False))
        lambda_fb = float(getattr(self.ori_cfg, 'FALLBACK_LOSS_WEIGHT', 0.5))
        MIN_ACCUM_W = float(getattr(cfg_patching, 'MIN_ACCUM_WEIGHT', 1.0))
        MAX_ACCUM_W = float(getattr(cfg_patching, 'MAX_ACCUM_WEIGHT', 1e9))
        is_distributed = self._is_distributed_training()

        losses_for_logging = {}
        patches_count = 0
        accum_w = 0.0

        for k in range(len(imgs)):
            global_det_box_ori = targets[k]
            if global_det_box_ori is None or len(global_det_box_ori) == 0:
                continue

            img_info, unpadded_ori_img, global_det_box_ori = self._prepare_relation_image_inputs(
                imgs[k],
                targets[k],
                k,
                global_det_box_ori,
                boxes_are_padded=False,
                align_global_box_size=True,
            )
            diag_img_key = self._get_relation_diag_img_key(img_info, k)

            p5_feat = None
            lb_meta = None
            if use_gm_gtbox:
                try:
                    Sg = 1024
                    input_tensor = unpadded_ori_img.unsqueeze(0).float()
                    letterboxed_img, lb_meta = letterbox_resize_tensor(input_tensor, dst_size=Sg)
                    g_img_input = letterboxed_img.to(device)

                    with torch.no_grad():
                        g_feats = self.backbone(g_img_input)
                        if self.neck:
                            g_feats = self.neck(g_feats)
                        p5_feat = g_feats[3].detach()

                    del g_img_input, g_feats, letterboxed_img
                    torch.cuda.empty_cache()

                except Exception:
                    p5_feat = None
                    lb_meta = None
            else:
                pass


            patch_rel_pairs_g, patch_rel_labels_g = self._extract_gt_positive_relation_pairs(targets[k])

            # Predcls keeps patch supervision on GT positives, but aligns fallback coverage
            # with the eval-time all-pairs universe.
            rel_pairs_g, rel_labels_g = patch_rel_pairs_g, patch_rel_labels_g
            rel_pairs_g, rel_labels_g, fallback_universe_meta = self._get_train_fallback_relation_universe(
                device,
                global_det_box_ori,
                targets[k],
                default_pairs=patch_rel_pairs_g,
                default_labels=patch_rel_labels_g,
            )
            use_gtbox_fallback_all_pairs = bool(fallback_universe_meta.get("all_pairs_universe", False))


            N = len(global_det_box_ori)
            K, adj, covered_mask, _ = self._init_relation_pair_coverage(rel_pairs_g, N)
            patch_K, patch_adj, _, _ = self._init_relation_pair_coverage(patch_rel_pairs_g, N)
            global_pair_hit_counts = None
            global_pair_id_lookup = None

            if pair_norm_enabled and patch_K > 0:
                global_pair_hit_counts = np.zeros((patch_K,), dtype=np.int32)
                global_pair_id_lookup = self._build_pair_id_lookup(patch_rel_pairs_g)
                patch_processor_meta = self._process_patches(
                    k, imgs[k], targets[k], global_det_box_ori, [1.0, 1.0, 1.0],
                    mode='train', ite=ite, rel_pairs=patch_rel_pairs_g, rel_labels=patch_rel_labels_g,
                    metadata_only=True,
                )
                for pd_meta in patch_processor_meta:
                    p_det_meta = pd_meta.get("patch_det_box", None)
                    inds_meta = (
                        p_det_meta.get_field("original_indices")
                        if (p_det_meta is not None and p_det_meta.has_field("original_indices"))
                        else None
                    )
                    if inds_meta is not None and torch.is_tensor(inds_meta) and inds_meta.numel() > 0:
                        self._count_pairs_for_patch_fast(
                            global_pair_hit_counts,
                            inds_meta,
                            patch_adj,
                            N,
                            rel_pairs=patch_rel_pairs_g,
                            global_boxes=global_det_box_ori,
                            patch_info=pd_meta.get("patch_info", None),
                        )
                global_pair_hit_counts = np.maximum(global_pair_hit_counts, 1)

            patch_processor = self._process_patches(
                k, imgs[k], targets[k], global_det_box_ori, [1.0, 1.0, 1.0],
                mode='train', ite=ite, rel_pairs=patch_rel_pairs_g, rel_labels=patch_rel_labels_g
            )

            group_size = GROUP_SIZE if (use_gm_gtbox and p5_feat is not None and lb_meta is not None) else 1
            if group_size < 1:
                group_size = 1

            for group, is_last_group in self._iter_groups_with_lastflag(patch_processor, group_size):
                ddp_ctx = self.no_sync() if (
                            is_distributed and hasattr(self, "no_sync") and (not is_last_group)) else nullcontext()
                with ddp_ctx:

                    group_memory = None
                    if use_gm_gtbox and (p5_feat is not None) and (lb_meta is not None):
                        try:
                            group_inds_list = []
                            for pd in group:
                                p_det = pd.get("patch_det_box", None)
                                if p_det is None or len(p_det) == 0:
                                    continue
                                if p_det.has_field("original_indices"):
                                    inds = p_det.get_field("original_indices")
                                elif p_det.has_field("original_gt_indices"):
                                    inds = p_det.get_field("original_gt_indices")
                                else:
                                    inds = None
                                if torch.is_tensor(inds) and inds.numel() > 0:
                                    group_inds_list.append(inds.to(torch.long))

                            if group_inds_list:
                                group_inds = torch.unique(torch.cat(group_inds_list, dim=0))
                                group_inds = group_inds[(group_inds >= 0) & (group_inds < N)]
                            else:
                                group_inds = None

                            if torch.is_tensor(group_inds) and group_inds.numel() > 0:
                                D = int(self.global_entity_encoder.embed_dim)
                                group_memory = global_det_box_ori.bbox.new_zeros((N, D))

                                memory_sel = self.global_entity_encoder(p5_feat, global_det_box_ori.bbox[group_inds],
                                                                        lb_meta)
                                group_memory[group_inds] = memory_sel
                                del memory_sel
                            else:
                                pass
                        except Exception:
                            group_memory = None

                    group_loss = torch.zeros((), device=device)

                    for pd in group:
                        patch_target = pd.get("patch_target", None)
                        patch_det_box = pd.get("patch_det_box", None)


                        if patch_target is None:
                            continue
                        if patch_det_box is None:
                            patch_det_box = patch_target

                        if len(patch_target) < 2 or len(patch_det_box) < 2:
                            continue


                        if patch_det_box.has_field("original_gt_indices") and (
                        not patch_det_box.has_field("original_indices")):
                            patch_det_box.add_field("original_indices", patch_det_box.get_field("original_gt_indices"))
                        if patch_target.has_field("original_gt_indices") and (
                        not patch_target.has_field("original_indices")):
                            patch_target.add_field("original_indices", patch_target.get_field("original_gt_indices"))
                        if patch_det_box.has_field("original_indices") and (
                        not patch_target.has_field("original_indices")):
                            patch_target.add_field("original_indices", patch_det_box.get_field("original_indices"))
                        if patch_target.has_field("original_indices") and (
                        not patch_det_box.has_field("original_indices")):
                            patch_det_box.add_field("original_indices", patch_target.get_field("original_indices"))


                        self._ensure_global_norm_bbox(patch_det_box, global_det_box_ori, img_info)


                        if use_gm_gtbox and (group_memory is not None) and patch_det_box.has_field("original_indices"):
                            try:
                                p_inds = patch_det_box.get_field("original_indices").to(torch.long)
                                p_inds = p_inds[(p_inds >= 0) & (p_inds < group_memory.size(0))]
                                if p_inds.numel() > 0:
                                    patch_det_box.add_field("global_memory", group_memory[p_inds])
                                    patch_target.add_field("global_memory", group_memory[p_inds])
                            except Exception:
                                pass


                        if ensure_predict_logits and (not patch_det_box.has_field("predict_logits")):
                            try:
                                pinfo = pd.get("patch_info", {}) or {}
                                mh = int(pinfo.get("model_input_height", 1024))
                                mw = int(pinfo.get("model_input_width", 1024))
                                patch_img_metas = [{
                                    "filename": str(pinfo.get("filename", "")),
                                    "ori_shape": (mh, mw, 3),
                                    "img_shape": (mh, mw, 3),
                                    "pad_shape": (mh, mw, 3),
                                    "scale_factor": 1.0,
                                    "flip": False,
                                    "flip_direction": None,
                                    "img_norm_cfg": {"mean": [0, 0, 0], "std": [1, 1, 1], "to_rgb": True},
                                }]
                                if patch_det_box.has_field("labels"):
                                    patch_labels = patch_det_box.get_field("labels")
                                else:
                                    patch_labels = patch_target.get_field("labels")
                                with torch.no_grad():
                                    bbox_results = self.roi_head.forward_train(
                                        pd["patch_feature"],
                                        patch_img_metas,
                                        [patch_det_box],
                                        [patch_det_box.bbox],
                                        [patch_labels],
                                        None, None,
                                        flag=True,
                                    )
                                cls_score = bbox_results["cls_score"]
                                cls_score = cls_score[:, POS]
                                patch_det_box.add_field("predict_logits", cls_score)

                                logits = cls_score
                                all_labels = torch.argmax(logits[:, 1:], dim=1) + 1
                                patch_det_box.add_field("pred_labels", all_labels)
                                obj_scores = torch.softmax(logits, 1).detach()
                                obj_score_ind = torch.arange(logits.shape[0], device=obj_scores.device) * logits.shape[
                                    1] + all_labels
                                obj_scores = obj_scores.view(-1)[obj_score_ind]
                                patch_det_box.add_field("pred_scores", obj_scores)
                            except Exception:
                                pass

                        precomputed_rel_pair_idxs = None
                        precomputed_rel_labels = None
                        precomputed_rel_weights = None
                        if pair_norm_enabled and global_pair_hit_counts is not None and global_pair_id_lookup is not None:
                            precomputed_rel_pair_idxs, precomputed_rel_labels, precomputed_rel_weights = (
                                self._build_pair_normalized_rel_inputs_for_patch(
                                    patch_det_box,
                                    patch_target,
                                    global_pair_id_lookup,
                                    global_pair_hit_counts,
                                )
                            )

                        _, _, patch_losses = self.roi_heads(
                            pd["patch_feature"],
                            [patch_det_box],
                            [patch_target],
                            logger,
                            ite=ite,
                            OBj=self.roi_head,
                            s_f=[[1.0, 1.0, 1.0]],
                            MUL=MUL,
                            m=m,
                            val=val,
                            vae=vae,
                            bce=bce,
                            precomputed_rel_pair_idxs=precomputed_rel_pair_idxs,
                            precomputed_rel_labels=precomputed_rel_labels,
                            precomputed_rel_weights=precomputed_rel_weights,
                        )

                        if patch_losses:
                            patch_total_loss = sum(patch_losses.values())
                            group_loss = group_loss + patch_total_loss

                            for ln, lv in patch_losses.items():
                                try:
                                    losses_for_logging[ln] = losses_for_logging.get(ln, 0.0) + float(lv.detach().item())
                                except Exception:
                                    pass

                            patches_count += 1
                            accum_w += 1.0


                        if covered_mask is not None:
                            inds = (patch_det_box.get_field("original_indices")
                                    if (patch_det_box is not None and patch_det_box.has_field("original_indices"))
                                    else None)
                            if inds is not None and torch.is_tensor(inds) and inds.numel() > 0:
                                self._mark_covered_pairs_for_patch_valid(
                                    covered_mask,
                                    inds,
                                    adj,
                                    N,
                                    rel_pairs=rel_pairs_g,
                                    global_boxes=global_det_box_ori,
                                    patch_info=pd.get("patch_info", None),
                                )


                    if torch.is_tensor(group_loss) and (group_loss > 0):
                        if amp_scaler is not None:
                            amp_scaler.scale(group_loss).backward()
                        else:
                            group_loss.backward()

                    del group_memory, group_loss
                    torch.cuda.empty_cache()


            cov_online = None
            if covered_mask is not None and (rel_pairs_g is not None) and rel_pairs_g.numel() > 0:
                cov_online = self._finalize_pair_coverage(
                    img_idx=diag_img_key,
                    rel_pairs=rel_pairs_g,
                    rel_labels=rel_labels_g,
                    covered_mask=covered_mask,
                    positive_only=(not use_gtbox_fallback_all_pairs)
                )

            cov_src = cov_online if (cov_online is not None) else getattr(self, "_rel_pair_coverage", {}).get(diag_img_key, None)

            can_do_fallback = (
                    use_fallback_train and
                    cov_src is not None and
                    rel_pairs_g is not None and
                    rel_pairs_g.numel() > 0
            )

            if can_do_fallback:
                uncovered_idx_np = cov_src.get("uncovered_idx_np", None)
                if uncovered_idx_np is not None and uncovered_idx_np.size > 0:

                    if uncovered_idx_np.max() >= rel_pairs_g.size(0):
                        print(
                            f"[fallback][train][WARN] idx OOB: max {uncovered_idx_np.max()} >= {rel_pairs_g.size(0)}; skip.")
                    else:
                        rel_pairs_fb, rel_labels_fb = self._select_fallback_residual_pairs(
                            rel_pairs_g,
                            rel_labels_g,
                            cov_src,
                            proposals_global=global_det_box_ori,
                            is_training=self.training,
                        )
                        if rel_pairs_fb is not None and rel_pairs_fb.numel() > 0:
    

                            try:
                                Sfb = int(getattr(cfg_fb, "INPUT_SIZE", 0))
                            except Exception:
                                Sfb = 0
                            if Sfb <= 0:
                                try:
                                    Sfb = int(self.ori_cfg.PATCHING.MODEL_INPUT_SIZE)
                                except Exception:
                                    Sfb = int(getattr(self.ori_cfg, "MODEL_INPUT_SIZE", 1024))
    
                            cpu_resize_fb = bool(getattr(cfg_fb, "CPU_RESIZE", True))
    
                            # Resize on CPU to avoid a full-image CUDA allocation spike.
                            input_tensor = unpadded_ori_img
                            if torch.is_tensor(input_tensor) and input_tensor.dim() == 3:
                                input_tensor = input_tensor.unsqueeze(0)
                            if cpu_resize_fb and torch.is_tensor(input_tensor) and input_tensor.is_cuda:
                                input_tensor = input_tensor.detach().cpu()
                            input_tensor = input_tensor.float()
    
                            lb_meta_fb = None
                            if use_lb_fb:
                                g_img_cpu, lb_meta_fb = letterbox_resize_tensor(input_tensor, dst_size=Sfb)
                            else:
                                g_img_cpu = F.interpolate(
                                    input_tensor,
                                    size=(int(Sfb), int(Sfb)),
                                    mode='bilinear',
                                    align_corners=False
                                )
    
                            if cpu_resize_fb:
                                try:
                                    if not g_img_cpu.is_pinned():
                                        g_img_cpu = g_img_cpu.pin_memory()
                                except Exception:
                                    pass
                                g_img = g_img_cpu.to(device=device, non_blocking=True)
                            else:
                                g_img = g_img_cpu.to(device=device)
    
                            props_fb_scaled, pairs_fb_local, labels_fb_local = self._build_fallback_subset_and_scale(
                                global_det_box_ori, rel_pairs_fb, rel_labels_fb, img_info, out_size=Sfb, lb_meta=lb_meta_fb
                            )
                            features_global = self.extract_feat(g_img)
                            if ensure_predict_logits:
                                try:
                                    if (props_fb_scaled is not None) and (len(props_fb_scaled) > 0) and (
                                    not props_fb_scaled.has_field("predict_logits")):
                                        mh = mw = int(Sfb)
                                        fb_img_metas = [{
                                            "filename": "fallback_global",
                                            "ori_shape": (mh, mw, 3),
                                            "img_shape": (mh, mw, 3),
                                            "pad_shape": (mh, mw, 3),
                                            "scale_factor": 1.0,
                                            "flip": False,
                                            "flip_direction": None,
                                            "img_norm_cfg": {"mean": [0, 0, 0], "std": [1, 1, 1], "to_rgb": True},
                                        }]
    

                                        if props_fb_scaled.has_field("labels"):
                                            fb_labels = props_fb_scaled.get_field("labels")
                                        else:
                                            fb_labels = torch.zeros((len(props_fb_scaled),), dtype=torch.long,
                                                                    device=props_fb_scaled.bbox.device)
    
                                        with torch.no_grad():
                                            bbox_results = self.roi_head.forward_train(
                                                features_global,
                                                fb_img_metas,
                                                [props_fb_scaled],
                                                [props_fb_scaled.bbox],
                                                [fb_labels],
                                                None, None,
                                                flag=True,
                                            )
    
                                        cls_score = bbox_results["cls_score"]
    

                                        if isinstance(cls_score, (list, tuple)):
                                            cls_score = cls_score[-1]
                                        if cls_score.dim() == 3:
                                            cls_score = cls_score[:, -1, :]

    
                                        props_fb_scaled.add_field("predict_logits", cls_score)
    

                                        all_labels = torch.argmax(cls_score[:, 1:], dim=1) + 1
                                        props_fb_scaled.add_field("pred_labels", all_labels)
                                        obj_scores = torch.softmax(cls_score, 1).detach()
                                        obj_score_ind = torch.arange(cls_score.shape[0], device=obj_scores.device) * \
                                                        cls_score.shape[1] + all_labels
                                        props_fb_scaled.add_field("pred_scores", obj_scores.view(-1)[obj_score_ind])
                                except Exception as e:
                                    print(f"[WARN][fallback] ensure_predict_logits failed: {e}")
    
                            _, _, fb_losses = self.roi_heads(
                                features_global, [props_fb_scaled], None, logger,
                                ite=ite, OBj=self.roi_head, s_f=[[1.0, 1.0, 1.0]],
                                MUL=MUL, m=m, val=val, vae=vae, bce=bce,
                                precomputed_rel_pair_idxs=[pairs_fb_local],
                                precomputed_rel_labels=[labels_fb_local] if labels_fb_local is not None else None,
                            )
    
                            if fb_losses:
                                fb_total = sum(fb_losses.values()) if fb_losses else None
                                if torch.is_tensor(fb_total) and torch.isfinite(fb_total) and (fb_total > 0):
                                    fb_total = fb_total * float(lambda_fb)
                                    if amp_scaler is not None:
                                        amp_scaler.scale(fb_total).backward()
                                    else:
                                        fb_total.backward()
    
                                    for ln, lv in fb_losses.items():
                                        losses_for_logging[ln + "_fallback"] = losses_for_logging.get(ln + "_fallback",
                                                                                                      0.0) + float(
                                            lv.detach().item())
    
                                    accum_w += float(lambda_fb)
    
                            del g_img, features_global, props_fb_scaled, pairs_fb_local, labels_fb_local
                            torch.cuda.empty_cache()
    
            del unpadded_ori_img, global_det_box_ori, rel_pairs_g, rel_labels_g
            torch.cuda.empty_cache()


        if (accum_w is not None) and (accum_w > 0.0):
            accum_w = float(max(min(accum_w, MAX_ACCUM_W), MIN_ACCUM_W))
            denom = float(accum_w)

            for p_ in self.parameters():
                if p_.grad is not None:
                    p_.grad.div_(denom)

            final_loss_dict = {k: torch.tensor(v / denom, device=device) for k, v in losses_for_logging.items()}
            final_loss_dict["patches_iter_total"] = torch.tensor(int(patches_count), device=device)
            final_loss_dict["gradient_accumulated"] = True
            final_loss_dict["accum_weight"] = torch.tensor(float(accum_w), device=device)
            return final_loss_dict

        return {
            "patches_iter_total": torch.tensor(0, device=device),
            "gradient_accumulated": True,
            "accum_weight": torch.tensor(0.0, device=device),
        }

    def forward(self, img, targets=None, logger=None, ite=None,  gt_bboxes_ignore=None, gt_masks=None, proposals=None, sgd_data = None, MUL = None,m = None,val = None,
                vae = None, bce = None, amp_optimizer=None,amp_scaler = None, **kwargs):



        imgs = img.tensors

        if self.tasks == "Predcls":
            return self._forward_relation_gtbox_by_patches(
                imgs,
                targets,
                logger=logger,
                ite=ite,
                MUL=MUL,
                m=m,
                val=val,
                vae=vae,
                bce=bce,
                amp_scaler=amp_scaler,
                ensure_predict_logits=False,
            )

        elif self.tasks == "Sgcls":
            return self._forward_relation_gtbox_by_patches(
                imgs,
                targets,
                logger=logger,
                ite=ite,
                MUL=MUL,
                m=m,
                val=val,
                vae=vae,
                bce=bce,
                amp_scaler=amp_scaler,
                ensure_predict_logits=True,
            )
        elif self.tasks == "Sgdets":
            p, s_f = self._run_sgdet_detector_stage(imgs, targets)
            if self.training:
                return self._forward_relation_sgdet_train(
                    imgs,
                    targets,
                    p,
                    s_f,
                    logger=logger,
                    ite=ite,
                    MUL=MUL,
                    m=m,
                    val=val,
                    vae=vae,
                    amp_scaler=amp_scaler,
                )
            return self._forward_relation_sgdet_eval(
                imgs,
                targets,
                p,
                s_f,
                logger=logger,
                ite=ite,
                MUL=MUL,
                m=m,
                val=val,
                vae=vae,
            )

    def aug_test(self, imgs, img_metas, rescale=False):
        """Test with augmentations.

        If rescale is False, then returned bboxes and masks will fit the scale
        of imgs[0].
        """
        x = self.extract_feats(imgs)
        proposal_list = self.rpn_head.aug_test_rpn(x, img_metas)
        return self.roi_head.aug_test(
            x, proposal_list, img_metas, rescale=rescale)

    def _scale_boxlist_pad2ori(self, boxlist, img_info, scale_triplet=None):
        """Map detections from padded input coordinates to original image coordinates."""

        W_ori, H_ori = img_info['width'], img_info['height']
        W_pad, H_pad = img_info.get('pad_shape', (H_ori, W_ori))[1], img_info.get('pad_shape', (H_ori, W_ori))[0]

        if scale_triplet is not None:
            w_f, h_f, hw_f = scale_triplet
        else:
            w_f = W_ori / float(W_pad)
            h_f = H_ori / float(H_pad)
            hw_f = float((w_f * h_f) ** 0.5)

        new = deepcopy(boxlist)
        B = new.bbox.clone()

        B[:, 0] = B[:, 0] * w_f
        B[:, 1] = B[:, 1] * h_f
        B[:, 2] = B[:, 2] * hw_f
        B[:, 3] = B[:, 3] * hw_f


        new.bbox = B
        new.size = (W_ori, H_ori)
        return new

    def _process_patches(self, img_idx, img, target, global_det_box, scale_factor, mode, ite=None,
                         rel_pairs=None, rel_labels=None, rel_scores=None, metadata_only=False):

        """Generate the adaptive patch set for one image."""


        def _cfg_get(cfg_root, path, default=None):
            cur = cfg_root
            try:
                for p in path.split('.'):
                    if cur is None:
                        return default
                    if hasattr(cur, p):
                        cur = getattr(cur, p)
                        continue
                    if isinstance(cur, dict) and p in cur:
                        cur = cur[p]
                        continue
                    return default
                return cur
            except Exception:
                return default

        def _to_hbb_np(boxlist):
            """BoxList bbox -> HBB xyxy np.float32"""
            b = boxlist.bbox
            if b.numel() == 0:
                return np.zeros((0, 4), dtype=np.float32)
            if b.shape[-1] == 4:
                return b.detach().cpu().numpy().astype(np.float32)
            try:
                from maskrcnn_benchmark.structures.boxlist_ops import obb2poly
                polys = obb2poly(b, self.version)
                xs, ys = polys[:, 0::2], polys[:, 1::2]
                x1, y1 = xs.min(dim=1).values, ys.min(dim=1).values
                x2, y2 = xs.max(dim=1).values, ys.max(dim=1).values
                return torch.stack([x1, y1, x2, y2], dim=1).detach().cpu().numpy().astype(np.float32)
            except Exception:
                cx, cy, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
                x1 = cx - 0.5 * w
                y1 = cy - 0.5 * h
                x2 = cx + 0.5 * w
                y2 = cy + 0.5 * h
                hbb = torch.stack([x1, y1, x2, y2], dim=1)
                return hbb.detach().cpu().numpy().astype(np.float32)

        def _iof_boxes_in_windows(boxes_xyxy, wins_xyxy_int):
            """
            boxes: (B,4) float
            wins : (C,4) int
            return iof: (B,C) float32   inter(box, win)/area(box)
            """
            B = boxes_xyxy.shape[0]
            C = wins_xyxy_int.shape[0]
            if B == 0 or C == 0:
                return np.zeros((B, C), dtype=np.float32)

            boxes = boxes_xyxy.astype(np.float32)
            wins = wins_xyxy_int.astype(np.float32)

            box_area = np.maximum(1.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).astype(np.float32)
            iof = np.zeros((B, C), dtype=np.float32)

            # Bound temporary IoF matrices for dense candidate pools.
            step = 1024
            bx1, by1, bx2, by2 = boxes[:, 0:1], boxes[:, 1:2], boxes[:, 2:3], boxes[:, 3:4]
            for s in range(0, C, step):
                e = min(C, s + step)
                w = wins[s:e]
                wx1, wy1, wx2, wy2 = w[:, 0][None, :], w[:, 1][None, :], w[:, 2][None, :], w[:, 3][None, :]
                ix1, iy1 = np.maximum(bx1, wx1), np.maximum(by1, wy1)
                ix2, iy2 = np.minimum(bx2, wx2), np.minimum(by2, wy2)
                iw, ih = np.maximum(0.0, ix2 - ix1), np.maximum(0.0, iy2 - iy1)
                inter = (iw * ih).astype(np.float32)
                iof[:, s:e] = inter / box_area[:, None]
            return iof

        def _edge_covered_by_windows(iof_mat, edges_uv, thr):
            """Test whether both objects of each pair are covered by any window."""
            if edges_uv is None or len(edges_uv) == 0:
                return np.zeros((0,), dtype=np.bool_), None
            E = edges_uv.shape[0]
            C = iof_mat.shape[1]
            if C == 0:
                return np.zeros((E,), dtype=np.bool_), None

            u = edges_uv[:, 0].astype(np.int32)
            v = edges_uv[:, 1].astype(np.int32)
            cover = np.logical_and(iof_mat[u] >= float(thr), iof_mat[v] >= float(thr))
            covered = np.any(cover, axis=1)
            return covered, cover

        def _edge_visible_strongweak(iof_mat, edges_uv, strong_thr, weak_thr):
            """Evaluate strong and weak pair visibility under a window set."""
            if edges_uv is None or len(edges_uv) == 0 or iof_mat.shape[1] == 0:
                return np.zeros((0, iof_mat.shape[1]), dtype=np.bool_)
            u = edges_uv[:, 0].astype(np.int32)
            v = edges_uv[:, 1].astype(np.int32)
            iu = iof_mat[u]
            iv = iof_mat[v]
            mx = np.maximum(iu, iv)
            mn = np.minimum(iu, iv)
            return np.logical_and(mx >= float(strong_thr), mn >= float(weak_thr))

        def _read(obj, key, default=None):
            if obj is None:
                return default
            if isinstance(obj, dict):
                return obj.get(key, default)
            return getattr(obj, key, default)


        coverage_mode = _cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.COVERAGE_MODE',
                                 'online')

        MODEL_INPUT_SIZE = _cfg_get(self.ori_cfg, 'PATCHING.MODEL_INPUT_SIZE', 2048)
        L1 = _cfg_get(self.ori_cfg, 'PATCHING.PATCH_STRATEGY_LEVEL1', None)
        L2 = _cfg_get(self.ori_cfg, 'PATCHING.PATCH_STRATEGY_LEVEL2', None)
        L3 = _cfg_get(self.ori_cfg, 'PATCHING.PATCH_STRATEGY_LEVEL3', None)
        if L1 is None: L1 = type('X', (), {"THRESHOLD": 4000, "PHYSICAL_SIZE": 2048, "OVERLAP_RATIO": 0.15})()
        if L2 is None: L2 = type('X', (), {"THRESHOLD": 12000, "PHYSICAL_SIZE": 2048, "OVERLAP_RATIO": 0.15})()
        if L3 is None: L3 = type('X', (), {"PHYSICAL_SIZE": 4096, "OVERLAP_RATIO": 0.2})()

        MODEL_REL_ON = _cfg_get(self.ori_cfg, 'MODEL.RELATION_ON', False)
        REL_ENABLE = _cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.ENABLE', False) and MODEL_REL_ON
        cluster_iou_threshold = _cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.CLUSTER_IOU_THRESHOLD', 0.1)
        min_cluster_size = _cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.MIN_CLUSTER_SIZE', 5)
        max_win_mult = _cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.MAX_WINDOW_SIZE_MULTIPLIER', 1.0)
        positive_only = _cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.POSITIVE_ONLY', True)
        max_extra = _cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.MAX_EXTRA_WINDOWS', 64)
        cover_thr = _cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.COVER_THRESHOLD', 0.85)
        dup_iou_thr = _cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.DUPLICATE_IOU_THRESHOLD', 0.98)
        max_rel_window_size = max(MODEL_INPUT_SIZE, int(MODEL_INPUT_SIZE * float(max_win_mult)))


        REL_ASSIGN_IOF_THR = 0.3



        padding_value = [0.485 / 0.229, 0.456 / 0.224, 0.406 / 0.225]
        # Detections vs GT-box assignment use different IoF thresholds.
        # GT-box modes (predcls/sgcls) should be loose to avoid missing objects near patch borders.
        try:
            use_gt_box = bool(getattr(getattr(getattr(self.ori_cfg, "MODEL", object()), "ROI_RELATION_HEAD", object()), "USE_GT_BOX", False))
        except Exception:
            use_gt_box = getattr(self, "tasks", "") in ("Predcls", "Sgcls")
        if use_gt_box:
            iof_thr = float(_cfg_get(self.ori_cfg, 'PATCHING.GT_ASSIGN_IOF_THR', 0.7))
        else:
            iof_thr = float(_cfg_get(self.ori_cfg, 'PATCHING.DET_ASSIGN_IOF_THR', 0.7))
        img_rate_thr = 0.6


        if not hasattr(self, "_rel_pair_coverage"):
            self._rel_pair_coverage = {}

        MODEL_INPUT_SIZE = int(_cfg_get(self.ori_cfg, 'PATCHING.MODEL_INPUT_SIZE', 1024))
        L1 = _cfg_get(self.ori_cfg, 'PATCHING.PATCH_STRATEGY_LEVEL1', None)
        L2 = _cfg_get(self.ori_cfg, 'PATCHING.PATCH_STRATEGY_LEVEL2', None)
        L3 = _cfg_get(self.ori_cfg, 'PATCHING.PATCH_STRATEGY_LEVEL3', None)
        if L1 is None: L1 = type('X', (), {"THRESHOLD": 4000, "PHYSICAL_SIZE": 1024, "OVERLAP_RATIO": 0.15})()
        if L2 is None: L2 = type('X', (), {"THRESHOLD": 12000, "PHYSICAL_SIZE": 2048, "OVERLAP_RATIO": 0.15})()
        if L3 is None: L3 = type('X', (), {"PHYSICAL_SIZE": 4096, "OVERLAP_RATIO": 0.20})()

        MODEL_REL_ON = bool(_cfg_get(self.ori_cfg, 'MODEL.RELATION_ON', False))
        REL_ENABLE = bool(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.ENABLE', False)) and MODEL_REL_ON
        REL_METHOD = str(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.METHOD', 'greedy')).lower()
        REL_POST_SELECTION_MERGE_MODE = str(
            _cfg_get(
                self.ori_cfg,
                'PATCHING.RELATION_PATCH.POST_SELECTION_MERGE_MODE',
                'coverage_resort',
            )
        ).strip().lower()
        if REL_POST_SELECTION_MERGE_MODE not in ('coverage_resort', 'preserve_selected'):
            raise ValueError(
                'Unsupported PATCHING.RELATION_PATCH.POST_SELECTION_MERGE_MODE={!r}'.format(
                    REL_POST_SELECTION_MERGE_MODE
                )
            )
        positive_only = bool(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.POSITIVE_ONLY', True))
        max_extra = int(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.MAX_EXTRA_WINDOWS', 64))
        cover_thr = float(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.COVER_THRESHOLD', 0.85))
        dup_iou_thr = float(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.DUPLICATE_IOU_THRESHOLD', 0.98))
        max_win_mult = float(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.MAX_WINDOW_SIZE_MULTIPLIER', 2.0))
        REL_PAD_SCALE = float(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.PAD_SCALE', 1.30))
        REL_MIN_GAIN_PER_WIN = int(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.MIN_GAIN_PER_WIN', 2))


        REL_STRONG_THR = float(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.REL_STRONG_THR', 0.30))
        REL_WEAK_THR = float(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.REL_WEAK_THR', 0.05))
        REL_MAX_PHYSICAL_MULT = float(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.MAX_PHYSICAL_MULT', 1.0))
        MAX_ADD_REL = int(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.MAX_ADD_REL_WINDOWS', max_extra))


        try:
            use_gt_box = bool(
                getattr(getattr(getattr(self.ori_cfg, "MODEL", object()), "ROI_RELATION_HEAD", object()), "USE_GT_BOX",
                        False))
        except Exception:
            use_gt_box = getattr(self, "tasks", "") in ("Predcls", "Sgcls")
        if use_gt_box:
            IOF_THR_BASE = float(_cfg_get(self.ori_cfg, 'PATCHING.GT_ASSIGN_IOF_THR', 0.7))
        else:
            IOF_THR_BASE = float(_cfg_get(self.ori_cfg, 'PATCHING.DET_ASSIGN_IOF_THR', 0.7))



        try:
            device = next(self.parameters()).device
        except StopIteration:
            device = img.device
        padded_img_tensor = img
        img_info, unpadded_ori_img = self.get_original_image_data(target, img_idx, padded_img_tensor)
        diag_img_key = self._get_relation_diag_img_key(img_info, img_idx)

        if torch.is_tensor(unpadded_ori_img) and unpadded_ori_img.is_cuda:
            unpadded_ori_img = unpadded_ori_img.detach().cpu()

        h, w = int(img_info['height']), int(img_info['width'])
        max_dim = max(h, w)

        if max_dim <= int(L1.THRESHOLD):
            strategy_name = "L1"
            physical_patch_size_val = int(L1.PHYSICAL_SIZE)
            overlap_ratio = float(L1.OVERLAP_RATIO)
        elif max_dim <= int(L2.THRESHOLD):
            strategy_name = "L2"
            physical_patch_size_val = int(L2.PHYSICAL_SIZE)
            overlap_ratio = float(L2.OVERLAP_RATIO)
        else:
            strategy_name = "L3"
            physical_patch_size_val = int(L3.PHYSICAL_SIZE)
            overlap_ratio = float(L3.OVERLAP_RATIO)

        physical_patch_sizes = [physical_patch_size_val]
        patch_gaps = [int(round(physical_patch_size_val * overlap_ratio))]

        base_windows = self.get_sliding_window(img_info, physical_patch_sizes, patch_gaps, img_rate_thr)
        base_windows = np.asarray(base_windows, dtype=np.int32)



        REL_STRONG_THR = float(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.REL_STRONG_THR', 0.30))
        REL_WEAK_THR = float(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.REL_WEAK_THR', 0.05))

        REL_MAX_PHYSICAL_MULT = float(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.MAX_PHYSICAL_MULT', 1.0))
        MAX_ADD_REL = int(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.MAX_ADD_REL_WINDOWS', max_extra))

        REL_PAD_SCALE = float(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.PAD_SCALE', 1.30))
        REL_METHOD = str(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.METHOD', 'greedy')).lower()
        REL_MIN_GAIN_PER_WIN = int(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.MIN_GAIN_PER_WIN', 2))


        max_rel_window_size_level = int(min(
            int(round(physical_patch_size_val * REL_MAX_PHYSICAL_MULT)),
            min(int(img_info['width']), int(img_info['height']))
        ))
        max_rel_window_size_level = max(int(MODEL_INPUT_SIZE), max_rel_window_size_level)


        current_rel_windows = np.empty((0, 4), np.int32)
        current_rel_unions = np.empty((0, 4), np.float32)
        windows = base_windows
        iof_base = None
        uncovered_edges = np.zeros((0, 2), dtype=np.int32)
        rel_pairs_count = 0
        if rel_pairs is not None:
            if torch.is_tensor(rel_pairs):
                rel_pairs_count = int(rel_pairs.size(0))
            else:
                try:
                    rel_pairs_count = int(len(rel_pairs))
                except Exception:
                    rel_pairs_count = 0


        def _iof_boxes_in_windows(boxes_xyxy, wins_xyxy_int):
            B = boxes_xyxy.shape[0]
            C = wins_xyxy_int.shape[0]
            if B == 0 or C == 0:
                return np.zeros((B, C), dtype=np.float32)

            boxes = boxes_xyxy.astype(np.float32)
            wins = wins_xyxy_int.astype(np.float32)
            box_area = np.maximum(1.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).astype(np.float32)

            iof = np.zeros((B, C), dtype=np.float32)
            step = 1024
            bx1, by1, bx2, by2 = boxes[:, 0:1], boxes[:, 1:2], boxes[:, 2:3], boxes[:, 3:4]
            for s in range(0, C, step):
                e = min(C, s + step)
                w = wins[s:e]
                wx1, wy1, wx2, wy2 = w[:, 0][None, :], w[:, 1][None, :], w[:, 2][None, :], w[:, 3][None, :]
                ix1, iy1 = np.maximum(bx1, wx1), np.maximum(by1, wy1)
                ix2, iy2 = np.minimum(bx2, wx2), np.minimum(by2, wy2)
                iw, ih = np.maximum(0.0, ix2 - ix1), np.maximum(0.0, iy2 - iy1)
                inter = (iw * ih).astype(np.float32)
                iof[:, s:e] = inter / box_area[:, None]
            return iof


        def _edge_cover_strict(iof_mat, edges_uv, thr):
            """Compute strict joint coverage for candidate relation pairs."""
            if edges_uv is None or len(edges_uv) == 0 or iof_mat.shape[1] == 0:
                return np.zeros((0,), dtype=np.bool_), None
            u = edges_uv[:, 0].astype(np.int32)
            v = edges_uv[:, 1].astype(np.int32)
            cover_mat = np.logical_and(iof_mat[u] >= float(thr), iof_mat[v] >= float(thr))
            covered = np.any(cover_mat, axis=1)
            return covered, cover_mat

        def _edge_cover_visible(iof_mat, edges_uv, strong_thr, weak_thr):
            """Compute strong-weak visibility coverage for candidate relation pairs."""
            if edges_uv is None or len(edges_uv) == 0 or iof_mat.shape[1] == 0:
                return np.zeros((0,), dtype=np.bool_), None
            u = edges_uv[:, 0].astype(np.int32)
            v = edges_uv[:, 1].astype(np.int32)
            iu = iof_mat[u]
            iv = iof_mat[v]
            mx = np.maximum(iu, iv)
            mn = np.minimum(iu, iv)
            vis_mat = np.logical_and(mx >= float(strong_thr), mn >= float(weak_thr))
            visible = np.any(vis_mat, axis=1)
            return visible, vis_mat




        def _edge_covered_by_windows(iof_mat, edges_uv, thr):
            if edges_uv is None or len(edges_uv) == 0:
                return np.zeros((0,), dtype=np.bool_), None
            E = edges_uv.shape[0]
            C = iof_mat.shape[1]
            if C == 0:
                return np.zeros((E,), dtype=np.bool_), None
            u = edges_uv[:, 0].astype(np.int32)
            v = edges_uv[:, 1].astype(np.int32)
            cover = np.logical_and(iof_mat[u] >= float(thr), iof_mat[v] >= float(thr))
            covered = np.any(cover, axis=1)
            return covered, cover


        rel_edges_fg = np.zeros((0, 2), dtype=np.int32)
        if rel_pairs is not None and hasattr(rel_pairs, "numel") and rel_pairs.numel() > 0:
            rp = rel_pairs.detach().long().cpu().numpy()
            if rel_labels is not None and bool(positive_only):
                lb = rel_labels.detach().long().cpu().numpy()
                rp = rp[lb > 0]
            rel_edges_fg = rp.astype(np.int32)
        elif isinstance(rel_pairs, np.ndarray) and rel_pairs.size > 0:
            rel_edges_fg = rel_pairs.astype(np.int32)
        elif isinstance(rel_pairs, (list, tuple)) and len(rel_pairs) > 0:
            rel_edges_fg = np.asarray(rel_pairs, dtype=np.int32)


        E_all = int(rel_edges_fg.shape[0])


        if (not REL_ENABLE) or E_all == 0:
            windows = base_windows
        else:

            boxes_hbb_np = _to_hbb_np(global_det_box)
            B = int(boxes_hbb_np.shape[0])
            if B == 0:
                windows = base_windows
            else:
                iof_base = _iof_boxes_in_windows(boxes_hbb_np, base_windows)

                covered_base, _ = _edge_covered_by_windows(iof_base, rel_edges_fg, thr=IOF_THR_BASE)
                n_cov_base = int(np.sum(covered_base))
                n_uncov = int(E_all - n_cov_base)
                uncovered_edges = rel_edges_fg[~covered_base].astype(np.int32)
                iof_base = _iof_boxes_in_windows(boxes_hbb_np, base_windows)

                rel_windows = np.empty((0, 4), np.int32)
                rel_unions = np.empty((0, 4), np.float32)
                if n_uncov > 0 and REL_METHOD == "greedy":
                    rel_windows, rel_unions = self._build_relation_windows_greedy_np(
                        img_info=img_info,
                        proposals_boxlist=global_det_box,
                        rel_pairs=uncovered_edges,
                        rel_labels=None,
                        model_input_size=int(MODEL_INPUT_SIZE),
                        max_window_size=int(max_rel_window_size_level),
                        overlap_ratio=float(overlap_ratio),
                        max_extra=int(max_extra),
                        coverage_iof_thr=float(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.COVERAGE_IOF_THR', 0.4)),
                        pad_scale=float(REL_PAD_SCALE),
                        hybrid_iou_th=0.25,
                        min_gain_per_win=int(REL_MIN_GAIN_PER_WIN),
                        rel_scores=None,
                        strong_thr=float(REL_STRONG_THR),
                        weak_thr=float(REL_WEAK_THR),
                    )
                elif n_uncov > 0:
                    rel_windows = np.empty((0, 4), np.int32)
                    rel_unions = np.empty((0, 4), np.float32)

                current_rel_windows = np.asarray(rel_windows, np.int32)
                current_rel_unions = np.asarray(rel_unions, np.float32)

                merged = self._merge_windows_by_coverage_np(
                    base_windows=base_windows,
                    rel_windows=current_rel_windows,
                    rel_unions=current_rel_unions,
                    cover_thr=float(cover_thr),
                    dup_iou_thr=float(dup_iou_thr),
                    boxes_hbb_xyxy=boxes_hbb_np,
                    rel_edges_fg=rel_edges_fg,
                    iof_thr_base=float(IOF_THR_BASE),
                    max_add=int(MAX_ADD_REL),


                    gain_mode=str(_cfg_get(self.ori_cfg, 'PATCHING.RELATION_PATCH.MERGE_MODE', 'visible')),
                    strong_thr=float(REL_STRONG_THR),
                    weak_thr=float(REL_WEAK_THR),
                    post_selection_mode=str(REL_POST_SELECTION_MERGE_MODE),
                )

                windows = np.asarray(merged, np.int32)



        def _iou_xyxy_int(a, b, eps=1e-6):
            ix1, iy1 = max(int(a[0]), int(b[0])), max(int(a[1]), int(b[1]))
            ix2, iy2 = min(int(a[2]), int(b[2])), min(int(a[3]), int(b[3]))
            iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
            inter = float(iw * ih)
            aa = float(max(1, (int(a[2]) - int(a[0])) * (int(a[3]) - int(a[1]))))
            bb = float(max(1, (int(b[2]) - int(b[0])) * (int(b[3]) - int(b[1]))))
            return inter / (aa + bb - inter + eps)


        rel_window_keyset = set()


        if current_rel_windows is not None and len(current_rel_windows) > 0 and windows is not None and len(
                windows) > 0:
            cur = np.asarray(current_rel_windows, dtype=np.int32)
            mrg = np.asarray(windows, dtype=np.int32)
            for mw in mrg:
                for rw in cur:
                    if _iou_xyxy_int(mw, rw) >= float(dup_iou_thr):
                        rel_window_keyset.add((int(mw[0]), int(mw[1]), int(mw[2]), int(mw[3])))
                        break

        if len(windows) == 0:
            return


        patch_generator = self.iter_crop_patches(
            info=img_info, windows=windows, img=unpadded_ori_img, no_padding=False, padding_value=padding_value
        )

        for patch, patch_info in patch_generator:




            phys_h, phys_w = int(patch.shape[1]), int(patch.shape[2])
            patch_info['height'] = phys_h
            patch_info['width'] = phys_w


            with torch.no_grad():
                patch_in = patch.unsqueeze(0).float()
                try:
                    patch_lb, lbm = letterbox_resize_tensor(
                        patch_in, dst_size=MODEL_INPUT_SIZE, padding_value=padding_value
                    )
                except TypeError:

                    patch_lb, lbm = letterbox_resize_tensor(
                        patch_in, dst_size=MODEL_INPUT_SIZE, padding_value=0.0
                    )
                patch = patch_lb.squeeze(0).contiguous()


            patch_info["patch_letterbox_meta"] = lbm


            if isinstance(lbm, dict):
                s = float(lbm.get("scale", lbm.get("ratio", lbm.get("r", 1.0))))


                pad_x = float(lbm.get("pad_x", lbm.get("pad_left", lbm.get("dw", lbm.get("padw", 0.0)))))
                pad_y = float(lbm.get("pad_y", lbm.get("pad_top", lbm.get("dh", lbm.get("padh", 0.0)))))
            else:
                s, pad_x, pad_y = 1.0, 0.0, 0.0

            patch_info['scale_x_for_interpolation'] = s
            patch_info['scale_y_for_interpolation'] = s
            patch_info['pad_x'] = pad_x
            patch_info['pad_y'] = pad_y
            patch_info['downsample_ratio'] = s


            patch_info['model_input_height'] = int(MODEL_INPUT_SIZE)
            patch_info['model_input_width'] = int(MODEL_INPUT_SIZE)

            patch_width_for_filter = int(MODEL_INPUT_SIZE)
            patch_height_for_filter = int(MODEL_INPUT_SIZE)


            if (phys_h != phys_w) and (pad_x == 0.0 and pad_y == 0.0):
                print(f"[WARN][RouteA] phys={phys_w}x{phys_h} but pad=0? meta={lbm}")



            x_start = int(patch_info['x_start'])
            y_start = int(patch_info['y_start'])
            x_end = int(patch_info.get('x_end', x_start + phys_w))
            y_end = int(patch_info.get('y_end', y_start + phys_h))
            patch_info['x_end'] = x_end
            patch_info['y_end'] = y_end

            wkey = (x_start, y_start, x_end, y_end)
            is_rel_window = (wkey in rel_window_keyset)
            patch_info['window_type'] = 'rel' if is_rel_window else 'base'

            iof_thr_use = REL_ASSIGN_IOF_THR if is_rel_window else iof_thr


            patch_det_box = self.assign_single_patch_detections(global_det_box, patch_info, iof_thr=iof_thr_use)


            if patch_det_box is None or len(patch_det_box.bbox) < 2:
                continue


            patch_target = None
            if self.training:
                patch_target = self.create_patch_target_for_training(
                    original_target=target,
                    patch_info=patch_info,
                    patch_det_box=patch_det_box
                )
                if len(patch_target) == 0:
                    print("patch_target==0")
                    continue






            if metadata_only:
                yield {
                    "patch": None,
                    "patch_info": patch_info,
                    "patch_det_box": patch_det_box,
                    "patch_feature": None,
                    "original_target": target,
                    "patch_target": patch_target,
                }
                continue

            if torch.is_tensor(patch) and (patch.device.type != 'cpu'):
                patch = patch.detach().cpu()

            if torch.is_tensor(patch) and (not patch.is_pinned()):
                patch = patch.pin_memory()

            patch_gpu = patch.to(device, non_blocking=True)






            patch_feature = self.extract_feat(img=patch_gpu.unsqueeze(0))


            yield {
                "patch": patch_gpu,
                "patch_info": patch_info,
                "patch_det_box": patch_det_box,
                "patch_feature": patch_feature,
                "original_target": target,
                "patch_target": patch_target,
            }




        torch.cuda.empty_cache()

    def get_original_image_data(self, target, img_idx, padded_img_tensor):
        """Recover original image tensors and metadata from the input batch."""
        try:

            def _unwrap_meta_container(value):
                depth = 0
                while depth < 8:
                    if value is None:
                        return None
                    if isinstance(value, (list, tuple)):
                        if len(value) == 0:
                            return None
                        value = value[0]
                        depth += 1
                        continue
                    if hasattr(value, 'data') and not isinstance(value, dict):
                        value = value.data
                        depth += 1
                        continue
                    return value
                return value

            def _pick_meta_value(*candidates, default=None):
                for source, field_names in candidates:
                    if not isinstance(source, dict):
                        continue
                    for field_name in field_names:
                        value = source.get(field_name, None)
                        if value is None:
                            continue
                        if isinstance(value, str):
                            value = value.strip()
                            if not value:
                                continue
                        return value
                return default

            img_meta = None
            stable_img_info = None
            if hasattr(target, 'extra_fields') and 'data' in target.extra_fields:
                target_data = target.extra_fields['data']
                stable_img_info = _unwrap_meta_container(target_data.get('img_info', None))
                img_meta = _unwrap_meta_container(target_data.get('img_metas', None))

            if img_meta is None:
                raise ValueError(f"failed to extract img_meta for image {img_idx} from target")

            ori_shape = img_meta.get('ori_shape', img_meta.get('img_shape', None))
            if ori_shape is None and isinstance(stable_img_info, dict):
                ori_h = stable_img_info.get('ori_height', stable_img_info.get('height', None))
                ori_w = stable_img_info.get('ori_width', stable_img_info.get('width', None))
                if ori_h is not None and ori_w is not None:
                    ori_shape = (ori_h, ori_w, 3)
            if ori_shape is None:
                raise ValueError(f"failed to resolve ori_shape for image {img_idx}")

            filename = _pick_meta_value(
                (stable_img_info, ('filename', 'ori_filename', 'img_path', 'file_name')),
                (img_meta, ('filename', 'ori_filename', 'img_path', 'file_name')),
                default=f'image_{img_idx}.jpg',
            )
            ori_filename = _pick_meta_value(
                (stable_img_info, ('ori_filename', 'filename', 'img_path', 'file_name')),
                (img_meta, ('ori_filename', 'filename', 'img_path', 'file_name')),
                default=filename,
            )
            img_path = _pick_meta_value(
                (stable_img_info, ('img_path', 'filename', 'ori_filename', 'file_name')),
                (img_meta, ('img_path', 'filename', 'ori_filename', 'file_name')),
                default=filename,
            )
            image_id = _pick_meta_value(
                (stable_img_info, ('image_id', 'id')),
                (img_meta, ('image_id', 'id')),
                default=img_idx,
            )
            stable_id = _pick_meta_value(
                (stable_img_info, ('id', 'image_id')),
                (img_meta, ('id', 'image_id')),
                default=img_idx,
            )


            img_info = {
                'height': int(_pick_meta_value((stable_img_info, ('height', 'ori_height')), default=ori_shape[0])),
                'width': int(_pick_meta_value((stable_img_info, ('width', 'ori_width')), default=ori_shape[1])),
                'id': stable_id,
                'filename': filename,
                'img_path': img_path,
                'ori_filename': ori_filename,
                'image_id': image_id,
                'ori_height': int(_pick_meta_value((stable_img_info, ('ori_height', 'height')), default=ori_shape[0])),
                'ori_width': int(_pick_meta_value((stable_img_info, ('ori_width', 'width')), default=ori_shape[1])),
                'scale_factor': img_meta.get('scale_factor', 1.0),
                'pad_shape': img_meta.get('pad_shape', ori_shape),
                'img_shape': img_meta.get('img_shape', ori_shape)
            }


            ori_h, ori_w = img_info['ori_height'], img_info['ori_width']
            unpadded_ori_img = padded_img_tensor[:, :ori_h, :ori_w]


            return img_info, unpadded_ori_img

        except Exception as e:

            if 'target' in locals() and hasattr(target, 'extra_fields'):
                print(f"target.extra_fields keys: {list(target.extra_fields.keys())}")
                if 'data' in target.extra_fields:
                    print(f"target.extra_fields['data'] keys: {list(target.extra_fields['data'].keys())}")
            raise e

    def get_sliding_window(self, img_info, sizes, gaps, img_rate_thr=0.3):
        """Generate sliding windows for the configured patch scales."""
        import numpy as np
        import itertools
        from math import ceil

        eps = 0.01
        windows = []
        width, height = img_info['width'], img_info['height']


        if not isinstance(sizes, (list, tuple)):
            sizes = [sizes]
        if not isinstance(gaps, (list, tuple)):
            gaps = [gaps]


        if len(gaps) < len(sizes):
            gaps = gaps + [gaps[-1]] * (len(sizes) - len(gaps))


        min_size = min(sizes)
        if max(width, height) < min_size * img_rate_thr:
            return np.array([[0, 0, width, height]])

        for size, gap in zip(sizes, gaps):

            if size <= gap:
                print(f"Warning: invalid size gap pair [{size} {gap}], skipping...")
                continue


            if size > max(width, height) * 1.5:
                continue


            step = size - gap


            if width <= size:
                x_num = 1
                x_start = [0]
            else:
                x_num = ceil((width - size) / step + 1)
                x_start = [step * i for i in range(x_num)]

                if len(x_start) > 1 and x_start[-1] + size > width:
                    x_start[-1] = width - size


            if height <= size:
                y_num = 1
                y_start = [0]
            else:
                y_num = ceil((height - size) / step + 1)
                y_start = [step * i for i in range(y_num)]

                if len(y_start) > 1 and y_start[-1] + size > height:
                    y_start[-1] = height - size


            start_positions = np.array(
                list(itertools.product(x_start, y_start)), dtype=np.int32)


            stop_positions = start_positions + size


            size_windows = np.concatenate([start_positions, stop_positions], axis=1)
            windows.append(size_windows)


            if len(size_windows) > 0 and max(width, height) < size * 2:
                break

        if not windows:

            return np.array([[0, 0, width, height]])


        windows = np.concatenate(windows, axis=0)


        img_in_wins = windows.copy()

        img_in_wins[:, 0::2] = np.clip(img_in_wins[:, 0::2], 0, width)
        img_in_wins[:, 1::2] = np.clip(img_in_wins[:, 1::2], 0, height)


        img_areas = (img_in_wins[:, 2] - img_in_wins[:, 0]) * \
                    (img_in_wins[:, 3] - img_in_wins[:, 1])


        win_areas = (windows[:, 2] - windows[:, 0]) * \
                    (windows[:, 3] - windows[:, 1])


        img_rates = img_areas / (win_areas + eps)


        if not (img_rates > img_rate_thr).any():
            max_rate = img_rates.max()
            img_rates[abs(img_rates - max_rate) < eps] = 1.0


        valid_windows = windows[img_rates > img_rate_thr]


        if len(valid_windows) == 0:
            valid_windows = np.array([[0, 0, width, height]])

        return valid_windows



    def iter_crop_patches(self, info, windows, img, no_padding, padding_value, target=None, global_det_box=None):
        """Yield cropped patches and their coordinate metadata."""
        try:


            original_img = img
            if original_img.numel() == 0:
                print("Warning: [Generator] Empty input image. Stopping iteration.")
                return


            windows = np.asarray(windows, dtype=np.int32)

            img_channels, img_height, img_width = original_img.shape

            for i in range(windows.shape[0]):
                try:
                    patch_info = dict()
                    patch_info['window_index'] = i
                    exclude_keys = {'id', 'width', 'height', 'ann'}
                    patch_info['ori_width'] = int(info['width'])

                    patch_info['ori_height'] = int(info['height'])
                    if 'filename' in info:
                        patch_info['filename'] = info['filename']
                        patch_info['img_path'] = info.get('img_path', info['filename'])
                    if 'ori_filename' in info:
                        patch_info['ori_filename'] = info['ori_filename']
                    if 'image_id' in info:
                        patch_info['image_id'] = info['image_id']
                    for k, v in info.items():
                        if k not in exclude_keys:
                            patch_info[k] = v


                    x_start, y_start, x_stop, y_stop = windows[i].tolist()
                    x_start = int(x_start)
                    y_start = int(y_start)
                    x_stop = int(x_stop)
                    y_stop = int(y_stop)


                    crop_x_start = max(0, x_start)
                    crop_y_start = max(0, y_start)
                    crop_x_stop = min(img_width, x_stop)
                    crop_y_stop = min(img_height, y_stop)

                    if crop_x_stop <= crop_x_start or crop_y_stop <= crop_y_start:
                        continue


                    patch_info['x_start'] = x_start
                    patch_info['y_start'] = y_start
                    patch_info['x_stop'] = x_stop
                    patch_info['y_stop'] = y_stop

                    patch_info['x_end'] = x_stop
                    patch_info['y_end'] = y_stop


                    patch = original_img[:, crop_y_start:crop_y_stop, crop_x_start:crop_x_stop]


                    if not patch.is_contiguous():
                        patch = patch.contiguous()

                    if patch.numel() == 0:
                        continue


                    target_height = y_stop - y_start
                    target_width = x_stop - x_start


                    actual_height = int(patch.shape[1])
                    actual_width = int(patch.shape[2])

                    is_padded = False
                    offset_x = 0
                    offset_y = 0


                    if not no_padding and (target_height > actual_height or target_width > actual_width):
                        padding_patch = torch.zeros(
                            (img_channels, target_height, target_width),
                            device=patch.device,
                            dtype=patch.dtype
                        )
                        if isinstance(padding_value, (int, float)):
                            padding_patch.fill_(padding_value)
                        elif isinstance(padding_value, (list, tuple)):

                            for c in range(min(img_channels, len(padding_value))):
                                padding_patch[c, :, :] = padding_value[c]


                        offset_x = max(0, -x_start)
                        offset_y = max(0, -y_start)
                        padding_patch[
                            :, offset_y:offset_y + actual_height, offset_x:offset_x + actual_width] = patch

                        patch = padding_patch
                        is_padded = True


                    patch_info['height'] = int(patch.shape[1])
                    patch_info['width'] = int(patch.shape[2])
                    patch_info['is_padded'] = is_padded
                    patch_info['pad_offset_x'] = int(offset_x)
                    patch_info['pad_offset_y'] = int(offset_y)



                    yield patch, patch_info

                except Exception as e:
                    print(f"Error processing patch {i} in generator: {e}")
                    continue

        except Exception as e:
            print(f"Error in iter_crop_patches generator: {e}")
            return



    def convert_rotated_bbox_to_poly(self,rotated_bbox):
        """Convert rotated boxes to polygon coordinates."""
        if len(rotated_bbox.shape) == 1:
            rotated_bbox = rotated_bbox.reshape(1, -1)

        cx, cy, w, h, angle = rotated_bbox[:, 0], rotated_bbox[:, 1], rotated_bbox[:, 2], rotated_bbox[:,
                                                                                          3], rotated_bbox[:, 4]

        hw = w / 2
        hh = h / 2

        corners_x = np.stack([-hw, hw, hw, -hw], axis=1)
        corners_y = np.stack([-hh, -hh, hh, hh], axis=1)

        cos_a = np.cos(angle)
        sin_a = np.sin(angle)

        rotated_x = corners_x * cos_a[:, None] - corners_y * sin_a[:, None]
        rotated_y = corners_x * sin_a[:, None] + corners_y * cos_a[:, None]

        final_x = rotated_x + cx[:, None]
        final_y = rotated_y + cy[:, None]

        poly_coords = np.empty((rotated_bbox.shape[0], 8), dtype=np.float32)
        poly_coords[:, 0::2] = final_x
        poly_coords[:, 1::2] = final_y

        return poly_coords

    def assign_single_patch_detections(self, global_det_boxes, patch_info, iof_thr=0.7):
        """Assign global detections to a single patch coordinate frame."""
        try:
            if global_det_boxes is None or len(global_det_boxes) == 0:
                return None


            x_start = float(patch_info['x_start'])
            y_start = float(patch_info['y_start'])


            x2 = patch_info.get('x_stop', patch_info.get('x_end', None))
            y2 = patch_info.get('y_stop', patch_info.get('y_end', None))
            if x2 is None or y2 is None:
                phys_w = float(patch_info.get('width', 0))
                phys_h = float(patch_info.get('height', 0))
                x2 = x_start + phys_w
                y2 = y_start + phys_h
            x_stop, y_stop = float(x2), float(y2)


            ori_img_width = float(patch_info.get('ori_width', 0))
            ori_img_height = float(patch_info.get('ori_height', 0))

            if ori_img_width <= 0 or ori_img_height <= 0:
                print(f"[WARN] Original image dimensions invalid in patch_info ({ori_img_width}x{ori_img_height}). "
                      f"Using theoretical window for IoF.")
                iof_window = np.array([[x_start, y_start, x_stop, y_stop]], dtype=np.float32)
            else:
                actual_window_x_start = max(0.0, x_start)
                actual_window_y_start = max(0.0, y_start)
                actual_window_x_stop = min(ori_img_width, x_stop)
                actual_window_y_stop = min(ori_img_height, y_stop)

                if actual_window_x_stop <= actual_window_x_start or actual_window_y_stop <= actual_window_y_start:
                    return None

                iof_window = np.array([[actual_window_x_start, actual_window_y_start,
                                        actual_window_x_stop, actual_window_y_stop]], dtype=np.float32)



            lbm = patch_info.get("patch_letterbox_meta", None)
            if lbm is not None:
                if isinstance(lbm, dict):
                    if "scale" in lbm:
                        s = float(lbm["scale"])
                    elif "ratio" in lbm:
                        s = float(lbm["ratio"])
                    else:
                        s = float(patch_info.get('scale_x_for_interpolation', 1.0))


                    pad_x = float(lbm.get("pad_x", lbm.get("pad_left", lbm.get("dw", lbm.get("padw", 0.0)))))
                    pad_y = float(lbm.get("pad_y", lbm.get("pad_top", lbm.get("dh", lbm.get("padh", 0.0)))))
                else:
                    s = float(patch_info.get('scale_x_for_interpolation', 1.0))
                    pad_x = float(patch_info.get('pad_x', 0.0))
                    pad_y = float(patch_info.get('pad_y', 0.0))

                scale_x = s
                scale_y = s
            else:
                scale_x = float(patch_info.get('scale_x_for_interpolation', 1.0))
                scale_y = float(patch_info.get('scale_y_for_interpolation', 1.0))
                pad_x = float(patch_info.get('pad_x', 0.0))
                pad_y = float(patch_info.get('pad_y', 0.0))


            bboxes_numpy = global_det_boxes.bbox.detach().cpu().numpy()
            if bboxes_numpy.shape[1] >= 5:
                poly_bboxes = self.convert_rotated_bbox_to_poly(bboxes_numpy[:, :5])
            else:
                x1 = bboxes_numpy[:, 0:1]
                y1 = bboxes_numpy[:, 1:2]
                x2b = bboxes_numpy[:, 2:3]
                y2b = bboxes_numpy[:, 3:4]
                poly_bboxes = np.concatenate([x1, y1, x2b, y1, x2b, y2b, x1, y2b], axis=1).astype(np.float32)


            iofs = bbox_overlaps_iof(poly_bboxes, iof_window)
            valid_box_indices = np.where(iofs[:, 0] >= float(iof_thr))[0]
            if valid_box_indices.size == 0:
                return None

            valid_indices_tensor = torch.as_tensor(
                valid_box_indices, dtype=torch.long, device=global_det_boxes.bbox.device
            )
            patch_bbox = global_det_boxes.bbox[valid_indices_tensor].clone()


            # Map global coordinates through the patch letterbox transform.
            if patch_bbox.shape[1] >= 5:
                patch_bbox[:, 0] = (patch_bbox[:, 0] - x_start) * scale_x + pad_x
                patch_bbox[:, 1] = (patch_bbox[:, 1] - y_start) * scale_y + pad_y
                patch_bbox[:, 2] = patch_bbox[:, 2] * scale_x
                patch_bbox[:, 3] = patch_bbox[:, 3] * scale_y

            else:
                patch_bbox[:, 0] = (patch_bbox[:, 0] - x_start) * scale_x + pad_x
                patch_bbox[:, 1] = (patch_bbox[:, 1] - y_start) * scale_y + pad_y
                patch_bbox[:, 2] = (patch_bbox[:, 2] - x_start) * scale_x + pad_x
                patch_bbox[:, 3] = (patch_bbox[:, 3] - y_start) * scale_y + pad_y


            miw = int(patch_info.get('model_input_width', 0))
            mih = int(patch_info.get('model_input_height', 0))
            if miw <= 0 or mih <= 0:
                model_input_size_from_cfg = self._cfg_get(self.ori_cfg, 'PATCHING.MODEL_INPUT_SIZE', 1024)
                if miw <= 0:
                    miw = int(model_input_size_from_cfg)
                if mih <= 0:
                    mih = int(model_input_size_from_cfg)
                print(f"[WARN] model_input_width/height not set, fallback to cfg: {miw}x{mih}")

            patch_det_box = BoxList(patch_bbox, (miw, mih), mode=global_det_boxes.mode)


            patch_det_box.add_field('original_indices', valid_indices_tensor)

            # GT-box modes: keep a dedicated GT index mapping for later patch_target alignment.
            try:
                if global_det_boxes.has_field("relation") and (not patch_det_box.has_field("original_gt_indices")):
                    patch_det_box.add_field("original_gt_indices", valid_indices_tensor)
            except Exception:
                pass


            if hasattr(global_det_boxes, 'extra_fields'):
                skip_keys = {
                    "relation",
                    "data1", "target1",
                    "patch_info",
                    "num_patch_gt_objects",
                    "original_gt_indices",
                }
                for key, value in global_det_boxes.extra_fields.items():
                    if key in skip_keys:
                        continue
                    try:
                        if isinstance(value, torch.Tensor):
                            if value.dim() > 0 and len(value) == len(global_det_boxes):
                                if key == 'boxes_per_cls':
                                    temp = value[valid_indices_tensor].clone()
                                    if temp.shape[-1] >= 5:
                                        temp[..., 0] = (temp[..., 0] - x_start) * scale_x + pad_x
                                        temp[..., 1] = (temp[..., 1] - y_start) * scale_y + pad_y
                                        temp[..., 2] = temp[..., 2] * scale_x
                                        temp[..., 3] = temp[..., 3] * scale_y
                                    else:
                                        temp[..., 0] = (temp[..., 0] - x_start) * scale_x + pad_x
                                        temp[..., 1] = (temp[..., 1] - y_start) * scale_y + pad_y
                                        temp[..., 2] = (temp[..., 2] - x_start) * scale_x + pad_x
                                        temp[..., 3] = (temp[..., 3] - y_start) * scale_y + pad_y
                                    patch_det_box.add_field(key, temp)
                                else:
                                    patch_det_box.add_field(key, value[valid_indices_tensor])
                            else:
                                patch_det_box.add_field(key, value.clone())
                        elif isinstance(value, dict):
                            if key == "data":
                                patch_det_box.add_field(key, copy.deepcopy(value))
                            else:
                                continue
                        else:
                            continue
                    except Exception as e:
                        print(f"Warning: Failed to copy field '{key}' in single-patch assignment: {str(e)}")


            if patch_det_box.has_field('pred_labels'):
                preserve_train_labels = self._preserve_sgdet_patch_training_labels()
                if not (self.training and preserve_train_labels and patch_det_box.has_field('labels')):
                    patch_det_box.add_field('labels', patch_det_box.get_field('pred_labels'))


            try:
                if patch_det_box is not None and len(patch_det_box) > 0:
                    W_norm, H_norm = global_det_boxes.size
                    if W_norm <= 0 or H_norm <= 0:
                        print(f"[WARN] global_det_boxes.size invalid ({W_norm}x{H_norm}). "
                              f"Fallback to patch_info for normalization.")
                        W_norm = float(patch_info.get('ori_width', patch_info.get('img_shape', (0, 0, 0))[1]))
                        H_norm = float(patch_info.get('ori_height', patch_info.get('img_shape', (0, 0, 0))[0]))
                        if W_norm <= 0 or H_norm <= 0:
                            raise ValueError(f"Invalid dims for GPE norm: W={W_norm}, H={H_norm}")

                    if patch_det_box.has_field('original_indices'):
                        idx_t = patch_det_box.get_field('original_indices').to(torch.long)
                        if idx_t.numel() > 0 and idx_t.max() < len(global_det_boxes.bbox):
                            bb_g = global_det_boxes.bbox[idx_t].to(torch.float32)
                            if bb_g.size(1) >= 5:
                                cx, cy, w, h = bb_g[:, 0], bb_g[:, 1], bb_g[:, 2], bb_g[:, 3]
                                gpos = torch.stack([cx / W_norm, cy / H_norm, w / W_norm, h / H_norm], dim=1)
                            else:
                                x1, y1, x2b, y2b = bb_g[:, 0], bb_g[:, 1], bb_g[:, 2], bb_g[:, 3]
                                cx = (x1 + x2b) * 0.5
                                cy = (y1 + y2b) * 0.5
                                w = (x2b - x1).clamp(min=0)
                                h = (y2b - y1).clamp(min=0)
                                gpos = torch.stack([cx / W_norm, cy / H_norm, w / W_norm, h / H_norm], dim=1)

                            disable_gpos_cfg = bool(getattr(self.ori_cfg.MODEL.ROI_RELATION_HEAD, "DISABLE_GLOBAL_POSITION", False))
                            if not disable_gpos_cfg:
                                gpos = torch.clamp(gpos, 0.0, 1.0).to(patch_det_box.bbox.device)
                                patch_det_box.add_field("global_norm_bbox", gpos)
                        else:
                            print(f"[WARN] original_indices out of bounds, skip global_norm_bbox.")
                    else:
                        print("[WARN] no original_indices, skip global_norm_bbox.")
            except Exception as e:
                import traceback
                print(f"[WARN] Failed to add global_norm_bbox: {e}\n{traceback.format_exc()}")

            return patch_det_box

        except Exception as e:
            import traceback
            print(f"Error in assign_single_patch_detections: {e}\n{traceback.format_exc()}")
            return None

    def create_patch_target_for_training(self, original_target, patch_info, patch_det_box=None):
        """Build a training target for one patch."""

        x_start = float(patch_info['x_start'])
        y_start = float(patch_info['y_start'])

        x_stop = patch_info.get('x_stop', patch_info.get('x_end', None))
        y_stop = patch_info.get('y_stop', patch_info.get('y_end', None))
        if x_stop is None or y_stop is None:
            phys_w = float(patch_info.get('width', 0))
            phys_h = float(patch_info.get('height', 0))
            x_stop = x_start + phys_w
            y_stop = y_start + phys_h
        x_stop = float(x_stop)
        y_stop = float(y_stop)


        lbm = patch_info.get("patch_letterbox_meta", None)
        if lbm is not None and isinstance(lbm, dict):
            if "scale" in lbm:
                s = float(lbm["scale"])
            elif "ratio" in lbm:
                s = float(lbm["ratio"])
            else:
                s = float(patch_info.get('scale_x_for_interpolation', 1.0))


            pad_x = float(lbm.get("pad_x", lbm.get("pad_left", lbm.get("dw", lbm.get("padw", 0.0)))))
            pad_y = float(lbm.get("pad_y", lbm.get("pad_top", lbm.get("dh", lbm.get("padh", 0.0)))))

            scale_x = s
            scale_y = s
        else:
            scale_x = float(patch_info.get('scale_x_for_interpolation', 1.0))
            scale_y = float(patch_info.get('scale_y_for_interpolation', 1.0))
            pad_x = float(patch_info.get('pad_x', 0.0))
            pad_y = float(patch_info.get('pad_y', 0.0))


        patch_width = int(patch_info.get('model_input_width', 0))
        patch_height = int(patch_info.get('model_input_height', 0))


        if patch_width <= 0 or patch_height <= 0:
            model_input_size_from_cfg = self._cfg_get(self.ori_cfg, 'PATCHING.MODEL_INPUT_SIZE', 1024)
            if patch_width <= 0:
                patch_width = int(model_input_size_from_cfg)
            if patch_height <= 0:
                patch_height = int(model_input_size_from_cfg)
            print(f"[WARN] patch_info['model_input_width/height'] not set, falling back to config: "
                  f"{patch_width}x{patch_height}")


        original_gt_bboxes = original_target.bbox.clone()
        device = original_gt_bboxes.device


        if len(original_gt_bboxes) == 0:
            return self._create_empty_patch_target(original_target, patch_info, patch_width, patch_height)



        patch_gt_bboxes = self._transform_gt_coordinates(
            original_gt_bboxes,
            x_start=x_start,
            y_start=y_start,
            scale_x=scale_x,
            scale_y=scale_y,
            pad_x=pad_x,
            pad_y=pad_y,
        )


        valid_mask = self._filter_gt_targets_for_training(
            patch_gt_bboxes, patch_width, patch_height
        )
        valid_indices = torch.where(valid_mask)[0]

        # Predcls/Sgcls patch training: align patch_target exactly to patch_det_box when available,
        # so gtbox_relsample sees the same #objects and ordering in (proposal, target).
        try:
            if patch_det_box is not None and patch_det_box.has_field("original_gt_indices"):
                idx = patch_det_box.get_field("original_gt_indices").clone().detach().to(device).long()
                idx = idx[(idx >= 0) & (idx < patch_gt_bboxes.size(0))]
                valid_indices = idx
        except Exception:
            pass

        if valid_indices.numel() == 0:
            print("WARNING: no valid GT boxes after filtering")
            return self._create_empty_patch_target(original_target, patch_info, patch_width, patch_height)


        patch_gt_bboxes_filtered = patch_gt_bboxes[valid_indices]


        patch_extra_fields = self._transform_gt_extra_fields_for_training(
            original_target, valid_indices, patch_info
        )


        patch_target = self._create_patch_target_object(
            patch_gt_bboxes_filtered, patch_width, patch_height,
            patch_extra_fields, original_target
        )


        if patch_det_box is not None:
            self._validate_gt_detection_consistency(
                patch_gt_bboxes_filtered, patch_det_box, patch_info
            )

        return patch_target

    def _create_empty_patch_target(self, original_target, patch_info, patch_width, patch_height):
        """Create an empty target for a patch without valid objects."""

        try:
            if hasattr(original_target, "bbox") and torch.is_tensor(original_target.bbox):
                device = original_target.bbox.device
            else:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        except Exception:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


        empty_bbox = torch.zeros((0, 5), dtype=torch.float32, device=device)


        try:
            patch_target = original_target.__class__(
                empty_bbox,
                (int(patch_width), int(patch_height)),
                mode=getattr(original_target, 'mode', 'xywha')
            )
        except Exception:

            class EmptyPatchTargetFallback:
                def __init__(self, bbox, size):
                    self.bbox = bbox
                    self.size = size
                    self.extra_fields = {}

                def has_field(self, field): return field in self.extra_fields

                def get_field(self, field): return self.extra_fields[field]

                def add_field(self, field, value): self.extra_fields[field] = value

            patch_target = EmptyPatchTargetFallback(empty_bbox, (int(patch_width), int(patch_height)))


        rel_dtype = torch.long
        try:
            if hasattr(original_target, "has_field") and original_target.has_field("relation"):
                rel_dtype = original_target.get_field("relation").dtype
        except Exception:
            pass

        patch_extra_fields = {
            'labels': torch.zeros((0,), dtype=torch.long, device=device),
            'relation': torch.zeros((0, 0), dtype=rel_dtype, device=device),
            'original_gt_indices': torch.zeros((0,), dtype=torch.long, device=device),
        }


        if hasattr(original_target, 'extra_fields'):
            for key, value in original_target.extra_fields.items():
                if key in patch_extra_fields:
                    continue
                if isinstance(value, torch.Tensor):
                    if value.dim() == 0:

                        continue
                    new_shape = (0,) + tuple(value.shape[1:])
                    patch_extra_fields[key] = torch.zeros(new_shape, dtype=value.dtype, device=device)


        try:
            patch_target.extra_fields = patch_extra_fields
        except Exception:

            for k, v in patch_extra_fields.items():
                try:
                    patch_target.add_field(k, v)
                except Exception:
                    pass

        return patch_target

    def _transform_gt_coordinates(self, original_bboxes, x_start, y_start, scale_x, scale_y, pad_x=0.0, pad_y=0.0):
        """Transform ground-truth boxes into patch coordinates."""
        patch_bboxes = original_bboxes.clone()


        patch_bboxes[:, 0] = (original_bboxes[:, 0] - float(x_start)) * float(scale_x) + float(pad_x)
        patch_bboxes[:, 1] = (original_bboxes[:, 1] - float(y_start)) * float(scale_y) + float(pad_y)


        patch_bboxes[:, 2] = original_bboxes[:, 2] * float(scale_x)
        patch_bboxes[:, 3] = original_bboxes[:, 3] * float(scale_y)


        patch_bboxes[:, 4] = original_bboxes[:, 4]

        return patch_bboxes




    def _filter_gt_targets_for_training(self, patch_gt_bboxes, patch_width, patch_height):
        """Filter ground-truth objects that are not valid within a patch."""
        if patch_gt_bboxes.numel() == 0:
            return torch.zeros(0, dtype=torch.bool, device=patch_gt_bboxes.device)


        cx = patch_gt_bboxes[:, 0]
        cy = patch_gt_bboxes[:, 1]
        w = patch_gt_bboxes[:, 2].clamp(min=1e-6)
        h = patch_gt_bboxes[:, 3].clamp(min=1e-6)
        angle = patch_gt_bboxes[:, 4]

        iou_threshold = 0.05
        boundary_tolerance = 0.3











        margin_x = w * boundary_tolerance
        margin_y = h * boundary_tolerance

        center_in_extended_patch = (
                (cx >= -margin_x) & (cx <= patch_width + margin_x) &
                (cy >= -margin_y) & (cy <= patch_height + margin_y)
        )


        rotated_bboxes_np = patch_gt_bboxes.cpu().numpy()
        poly_coords = self.convert_rotated_bbox_to_poly(rotated_bboxes_np)


        patch_bbox = np.array([[0, 0, patch_width, patch_height]], dtype=np.float32)


        iof = bbox_overlaps_iof(poly_coords, patch_bbox)
        iof = torch.from_numpy(iof).to(patch_gt_bboxes.device).squeeze(-1)


        half_w = w / 2
        half_h = h / 2

        intersects = (
                (cx + half_w >= -margin_x) &
                (cx - half_w <= patch_width + margin_x) &
                (cy + half_h >= -margin_y) &
                (cy - half_h <= patch_height + margin_y)
        )


        valid_mask = (iof > iou_threshold) | center_in_extended_patch | intersects

        return valid_mask

    def _transform_gt_extra_fields_for_training(self, original_target, valid_indices, patch_info):
        """Transform ground-truth auxiliary fields for patch training."""
        patch_extra_fields = {}
        device = original_target.bbox.device

        if not hasattr(original_target, 'extra_fields'):

            patch_extra_fields['labels'] = torch.zeros((len(valid_indices),), dtype=torch.long, device=device)
            patch_extra_fields['relation'] = torch.zeros((len(valid_indices), len(valid_indices)),
                                                         dtype=torch.float32, device=device)
        else:
            valid_indices_tensor = valid_indices.clone().detach().to(device).long()
            for key, value in original_target.extra_fields.items():
                if key == 'labels':

                    if isinstance(value, torch.Tensor) and len(value) == len(original_target.bbox):
                        patch_extra_fields[key] = value[valid_indices_tensor]
                    else:
                        patch_extra_fields[key] = value

                elif key == 'relation':

                    if isinstance(value, torch.Tensor) and len(value.shape) == 2:
                        if value.shape[0] == len(original_target.bbox) and value.shape[1] == len(
                                original_target.bbox):

                            patch_relation = value[valid_indices_tensor][:, valid_indices_tensor]
                            patch_extra_fields[key] = patch_relation

                        else:

                            n_gt = len(valid_indices)
                            patch_extra_fields[key] = torch.zeros((n_gt, n_gt), dtype=value.dtype, device=device)
                    else:
                        patch_extra_fields[key] = value

                elif key in ['data', 'data1', 'target1']:


                    patch_extra_fields[key] = copy.deepcopy(value)

                else:

                    if isinstance(value, torch.Tensor):
                        if value.dim() > 0 and len(value) == len(original_target.bbox):

                            patch_extra_fields[key] = value[valid_indices_tensor]
                        else:

                            patch_extra_fields[key] = value.clone()
                    else:

                        patch_extra_fields[key] = copy.deepcopy(value)





        patch_extra_fields['original_gt_indices'] = valid_indices.clone().detach().to(device)
        return patch_extra_fields

    def _create_patch_target_object(self, patch_gt_bboxes, patch_width, patch_height,
                                    patch_extra_fields, original_target):
        """Create the BoxList target used by patch training."""

        try:
            patch_target = original_target.__class__(
                patch_gt_bboxes,
                (patch_width, patch_height),
                mode=getattr(original_target, 'mode', 'xywha')
            )
        except Exception as e:
            try:
                patch_target = type(original_target)(patch_gt_bboxes, (patch_width, patch_height))
            except:

                class PatchTarget:
                    def __init__(self, bbox, size):
                        self.bbox = bbox
                        self.size = size
                        self.extra_fields = {}

                    def has_field(self, field):
                        return field in self.extra_fields

                    def get_field(self, field):
                        return self.extra_fields[field]

                    def add_field(self, field, value):
                        self.extra_fields[field] = value

                patch_target = PatchTarget(patch_gt_bboxes, (patch_width, patch_height))


        patch_target.extra_fields = patch_extra_fields


        for attr_name in ['mode', 'device']:
            if hasattr(original_target, attr_name):
                try:
                    setattr(patch_target, attr_name, getattr(original_target, attr_name))
                except:
                    pass

        return patch_target

    def _validate_gt_detection_consistency(self, patch_gt_bboxes, patch_det_box, patch_info):
        """Validate target boxes and labels after patch transformation."""
        if len(patch_det_box.bbox) == 0 or len(patch_gt_bboxes) == 0:
            print("  skip consistency check: empty GT boxes or detections")
            return

        try:

            gt_x_range = (patch_gt_bboxes[:, 0].min().item(), patch_gt_bboxes[:, 0].max().item())
            gt_y_range = (patch_gt_bboxes[:, 1].min().item(), patch_gt_bboxes[:, 1].max().item())

            det_x_range = (patch_det_box.bbox[:, 0].min().item(), patch_det_box.bbox[:, 0].max().item())
            det_y_range = (patch_det_box.bbox[:, 1].min().item(), patch_det_box.bbox[:, 1].max().item())


            x_overlap = not (gt_x_range[1] < det_x_range[0] or det_x_range[1] < gt_x_range[0])
            y_overlap = not (gt_y_range[1] < det_y_range[0] or det_y_range[1] < gt_y_range[0])



        except Exception as e:
            pass
    def transform_patch_results_to_global(self, patch_result, patch_info):
        """Map patch detections into the global image coordinate frame."""

        ori_w = patch_info['ori_width']
        ori_h = patch_info['ori_height']
        device = patch_result.bbox.device if len(patch_result) > 0 else (
            'cuda' if torch.cuda.is_available() else 'cpu'
        )

        if not isinstance(patch_result, BoxList) or len(patch_result) == 0:

            return BoxList(torch.empty((0, 5), device=device), (ori_w, ori_h), mode='xywha')

        global_bboxes = patch_result.bbox.clone()
        x_start = patch_info['x_start']
        y_start = patch_info['y_start']



        scale_x = float(patch_info.get('scale_x_for_interpolation', 1.0))
        scale_y = float(patch_info.get('scale_y_for_interpolation', 1.0))



        global_bboxes[:, 0] = (global_bboxes[:, 0] / scale_x) + x_start
        global_bboxes[:, 1] = (global_bboxes[:, 1] / scale_y) + y_start
        global_bboxes[:, 2] = global_bboxes[:, 2] / scale_x
        global_bboxes[:, 3] = global_bboxes[:, 3] / scale_y


        global_boxlist = BoxList(global_bboxes, (ori_w, ori_h), mode='xywha')
        for field, value in patch_result.extra_fields.items():
            global_boxlist.add_field(field, value)
        return global_boxlist

    def _tag_relation_result_source(self, result, source_flag):
        if result is None:
            return result
        try:
            dev = result.bbox.device if hasattr(result, 'bbox') else torch.device('cpu')
            result.add_field(
                'merge_source_flag',
                torch.as_tensor([int(source_flag)], dtype=torch.long, device=dev),
            )
        except Exception:
            pass
        return result

    def _get_relation_result_source_flag(self, result):
        try:
            if result is not None and result.has_field('merge_source_flag'):
                flag = result.get_field('merge_source_flag')
                if torch.is_tensor(flag) and flag.numel() > 0:
                    return int(flag.view(-1)[0].item())
        except Exception:
            pass
        return 0

    def merge_patch_relation_results(self, patch_results, img_info):
        """
        Merge patch results in global coords.
        If original_indices exist, dedup by original id and merge rel pairs.
        """
        if patch_results is None or len(patch_results) == 0:
            return None

        gt_mode = bool(getattr(self.ori_cfg.MODEL.ROI_RELATION_HEAD, "USE_GT_BOX", False))

        if gt_mode:
            patched_results = []
            for pr in patch_results:
                if pr is None or len(pr) == 0:
                    patched_results.append(pr)
                    continue
                try:
                    if (not pr.has_field("original_indices")) and pr.has_field("original_gt_indices"):
                        pr.add_field("original_indices", pr.get_field("original_gt_indices"))
                except Exception:
                    pass
                patched_results.append(pr)
            patch_results = patched_results

            all_have_orig = all(
                (pr is None or len(pr) == 0 or pr.has_field("original_indices"))
                for pr in patch_results
            )
            if not all_have_orig:
                missing = [
                    i for i, pr in enumerate(patch_results)
                    if pr is not None and len(pr) > 0 and not pr.has_field("original_indices")
                ]
                if missing:
                    print(
                        f"[WARN] merge_patch_relation_results: GT-box mode but missing original_indices for patch_results={missing}; dropping those results to keep rel_pair_idxs valid."
                    )
                patch_results = [
                    pr for pr in patch_results
                    if (pr is None or len(pr) == 0 or pr.has_field("original_indices"))
                ]

        all_have_orig = all(
            (pr is None or len(pr) == 0 or pr.has_field("original_indices"))
            for pr in patch_results
        )

        if not all_have_orig:
            best_pr = None
            best_n = -1
            for pr in patch_results:
                if pr is not None and len(pr) > best_n:
                    best_pr = pr
                    best_n = len(pr)
            return best_pr

        # Merge repeated observations by their global object identities.
        best_by_oid = {}
        obj_score_sums = {}
        obj_score_cnts = {}
        for pr in patch_results:
            if pr is None or len(pr) == 0:
                continue
            if not pr.has_field("original_indices"):
                continue
            orig = pr.get_field("original_indices").to(torch.long)
            b = pr.bbox.float()
            lbl = pr.get_field('pred_labels').to(torch.long)
            scr = pr.get_field('pred_scores').float()
            if orig.numel() == 0:
                continue
            for i in range(orig.numel()):
                oid = int(orig[i].item())
                if oid not in best_by_oid or float(scr[i].item()) > best_by_oid[oid][2]:
                    best_by_oid[oid] = (b[i], lbl[i], float(scr[i].item()))
                obj_score_sums[oid] = obj_score_sums.get(oid, 0.0) + float(scr[i].item())
                obj_score_cnts[oid] = obj_score_cnts.get(oid, 0) + 1

        if len(best_by_oid) == 0:
            best_pr = None
            best_n = -1
            for pr in patch_results:
                if pr is not None and len(pr) > best_n:
                    best_pr = pr
                    best_n = len(pr)
            return best_pr

        sorted_oids = sorted(best_by_oid.keys())
        merged_bboxes = torch.stack([best_by_oid[oid][0] for oid in sorted_oids], dim=0)
        merged_pred_labels = torch.stack([best_by_oid[oid][1] for oid in sorted_oids], dim=0)
        merged_pred_scores = torch.as_tensor(
            [best_by_oid[oid][2] for oid in sorted_oids],
            dtype=torch.float32,
            device=merged_bboxes.device,
        )
        merged = BoxList(merged_bboxes, (img_info['width'], img_info['height']), mode='xywha')
        merged.add_field('pred_labels', merged_pred_labels)
        merged.add_field('pred_scores', merged_pred_scores)
        merged.add_field(
            'original_indices',
            torch.as_tensor(sorted_oids, dtype=torch.long, device=merged_bboxes.device),
        )

        orig_to_idx = {oid: idx for idx, oid in enumerate(sorted_oids)}

        cfg_patching = getattr(self.ori_cfg, "PATCHING", object())
        cfg_rel_merge = getattr(cfg_patching, "RELATION_MERGE", object())
        rel_merge_mode = str(getattr(cfg_rel_merge, "MODE", "max")).lower()
        use_mean_prob_merge = rel_merge_mode in ("mean", "mean_prob", "coverage_aware", "coverage_aware_mean")
        patch_first_enable = bool(getattr(cfg_rel_merge, "PATCH_FIRST_ENABLE", False))
        fallback_policy = str(getattr(cfg_rel_merge, "FALLBACK_POLICY", "legacy")).lower()
        fallback_margin = float(getattr(cfg_rel_merge, "FALLBACK_MARGIN", 0.0))
        patch_score_guard = float(getattr(cfg_rel_merge, "PATCH_SCORE_GUARD", 0.0))

        patch_pair_scores = {}
        patch_pair_counts = {}
        fallback_pair_scores = {}
        fallback_pair_counts = {}

        def _accumulate_pair_score(score_dict, count_dict, key, score_vec):
            if key in score_dict:
                if use_mean_prob_merge:
                    score_dict[key] = score_dict[key] + score_vec
                    count_dict[key] += 1
                else:
                    score_dict[key] = torch.max(score_dict[key], score_vec)
            else:
                score_dict[key] = score_vec
                count_dict[key] = 1

        def _get_source_vec(score_dict, count_dict, key):
            if key not in score_dict:
                return None
            vec = score_dict[key]
            if use_mean_prob_merge:
                cnt = max(int(count_dict.get(key, 1)), 1)
                return vec / float(cnt)
            return vec

        def _top_foreground_score(score_vec):
            if score_vec is None or score_vec.numel() == 0:
                return float('-inf')
            if score_vec.dim() == 1 and score_vec.numel() > 1:
                return float(score_vec[1:].max().item())
            flat = score_vec.view(-1)
            if flat.numel() > 1:
                return float(flat[1:].max().item())
            return float(flat[0].item())

        for pr in patch_results:
            if pr is None or len(pr) == 0 or (not pr.has_field("rel_pair_idxs")) or (not pr.has_field("original_indices")):
                continue
            source_flag = self._get_relation_result_source_flag(pr)
            is_fallback_result = (source_flag == 1)
            score_dict = fallback_pair_scores if is_fallback_result else patch_pair_scores
            count_dict = fallback_pair_counts if is_fallback_result else patch_pair_counts

            orig = pr.get_field("original_indices").to(torch.long)
            if orig.numel() == 0:
                continue
            orig_list = orig.detach().cpu().tolist()
            local_to_global = torch.as_tensor(
                [orig_to_idx.get(int(o), -1) for o in orig_list],
                dtype=torch.long,
                device=merged_bboxes.device,
            )
            rp = pr.get_field("rel_pair_idxs").to(torch.long)
            if rp.numel() == 0:
                continue
            rs = pr.get_field("pred_rel_scores")
            for k in range(rp.size(0)):
                li0 = int(rp[k, 0].item())
                li1 = int(rp[k, 1].item())
                if li0 < 0 or li1 < 0 or li0 >= local_to_global.numel() or li1 >= local_to_global.numel():
                    continue
                gsub = int(local_to_global[li0].item())
                gobj = int(local_to_global[li1].item())
                if gsub < 0 or gobj < 0:
                    continue
                _accumulate_pair_score(score_dict, count_dict, (gsub, gobj), rs[k])

        all_pair_keys = sorted(set(patch_pair_scores.keys()) | set(fallback_pair_scores.keys()))
        final_pair_scores = {}
        final_pair_sources = {}
        final_pair_counts = {}
        final_patch_counts = {}
        final_fallback_counts = {}

        for key in all_pair_keys:
            patch_vec = _get_source_vec(patch_pair_scores, patch_pair_counts, key)
            fallback_vec = _get_source_vec(fallback_pair_scores, fallback_pair_counts, key)
            patch_cnt = int(patch_pair_counts.get(key, 0))
            fallback_cnt = int(fallback_pair_counts.get(key, 0))

            final_patch_counts[key] = patch_cnt
            final_fallback_counts[key] = fallback_cnt
            final_pair_counts[key] = patch_cnt + fallback_cnt

            chosen_vec = None
            chosen_source = None

            if patch_vec is None:
                chosen_vec = fallback_vec
                chosen_source = 1
            elif fallback_vec is None:
                chosen_vec = patch_vec
                chosen_source = 0
            else:
                patch_fg = _top_foreground_score(patch_vec)
                fallback_fg = _top_foreground_score(fallback_vec)

                if patch_first_enable and fallback_policy == "fill_only":
                    chosen_vec = patch_vec
                    chosen_source = 0
                elif patch_first_enable and fallback_policy == "margin":
                    patch_guard_hit = (patch_score_guard > 0.0 and patch_fg >= patch_score_guard)
                    fallback_can_win = (fallback_fg > patch_fg + fallback_margin)
                    if (not patch_guard_hit) and fallback_can_win:
                        chosen_vec = fallback_vec
                        chosen_source = 1
                    else:
                        chosen_vec = patch_vec
                        chosen_source = 0
                elif use_mean_prob_merge:
                    total_cnt = max(patch_cnt + fallback_cnt, 1)
                    chosen_vec = (patch_pair_scores[key] + fallback_pair_scores[key]) / float(total_cnt)
                    chosen_source = 2
                else:
                    chosen_vec = torch.max(patch_vec, fallback_vec)
                    chosen_source = 2

            final_pair_scores[key] = chosen_vec
            final_pair_sources[key] = chosen_source

        if final_pair_scores:
            merged_rel_pairs = torch.as_tensor(list(final_pair_scores.keys()), dtype=torch.long, device=merged_bboxes.device)
            merged_rel_scores = torch.stack(list(final_pair_scores.values()), dim=0)
            if merged_rel_scores.dim() == 2 and merged_rel_scores.size(1) > 1:
                rel_scores, rel_labels = merged_rel_scores[:, 1:].max(dim=1)
                rel_labels = rel_labels + 1
            else:
                rel_scores = merged_rel_scores.view(-1)
                rel_labels = torch.zeros_like(rel_scores, dtype=torch.long)

            triple_scores = rel_scores * merged_pred_scores[merged_rel_pairs[:, 0]] * merged_pred_scores[merged_rel_pairs[:, 1]]
            sort_idx = torch.argsort(triple_scores, descending=True)
            merged.add_field('rel_pair_idxs', merged_rel_pairs[sort_idx])
            merged.add_field('pred_rel_scores', merged_rel_scores[sort_idx])
            merged.add_field('pred_rel_labels', rel_labels[sort_idx])
            merged.add_field(
                'rel_pair_merge_counts',
                torch.as_tensor(
                    [final_pair_counts[(int(p[0].item()), int(p[1].item()))] for p in merged_rel_pairs[sort_idx]],
                    dtype=torch.long,
                    device=merged_bboxes.device,
                ),
            )
            merged.add_field(
                'rel_pair_patch_counts',
                torch.as_tensor(
                    [final_patch_counts[(int(p[0].item()), int(p[1].item()))] for p in merged_rel_pairs[sort_idx]],
                    dtype=torch.long,
                    device=merged_bboxes.device,
                ),
            )
            merged.add_field(
                'rel_pair_fallback_counts',
                torch.as_tensor(
                    [final_fallback_counts[(int(p[0].item()), int(p[1].item()))] for p in merged_rel_pairs[sort_idx]],
                    dtype=torch.long,
                    device=merged_bboxes.device,
                ),
            )
            merged.add_field(
                'rel_pair_merge_source',
                torch.as_tensor(
                    [final_pair_sources[(int(p[0].item()), int(p[1].item()))] for p in merged_rel_pairs[sort_idx]],
                    dtype=torch.long,
                    device=merged_bboxes.device,
                ),
            )

        return merged



    def obb2poly_le90(self, rboxes):
        """Convert OBB (x, y, w, h, angle in rad) to poly8 in le90 format."""
        N = rboxes.shape[0]
        if N == 0:
            return rboxes.new_zeros((rboxes.size(0), 8))
        x_ctr, y_ctr, width, height, angle = rboxes.select(1, 0), rboxes.select(1, 1), rboxes.select(1,
                                                                                                     2), rboxes.select(
            1, 3), rboxes.select(1, 4)
        tl_x, tl_y, br_x, br_y = -width * 0.5, -height * 0.5, width * 0.5, height * 0.5
        rects = torch.stack([tl_x, br_x, br_x, tl_x, tl_y, tl_y, br_y, br_y], dim=0).reshape(2, 4, N).permute(2, 0, 1)
        sin, cos = torch.sin(angle), torch.cos(angle)
        M = torch.stack([cos, -sin, sin, cos], dim=0).reshape(2, 2, N).permute(2, 0, 1)
        polys = M.matmul(rects).permute(2, 1, 0).reshape(-1, N).transpose(1, 0)
        polys[:, ::2] += x_ctr.unsqueeze(1)
        polys[:, 1::2] += y_ctr.unsqueeze(1)
        return polys.contiguous()

    def _obb_to_poly_le90_torch(self, rboxes):
        return self.obb2poly_le90(rboxes)

    def _poly2obb_le90_cv2_batch(self, polys8):
        """poly8[T] -> cv2.minAreaRect -> OBB(rad,le90)"""
        polys_np = polys8.detach().cpu().numpy().astype(np.float32).reshape(-1, 4, 2)
        outs = []
        for p in polys_np:
            (x, y), (w, h), a_deg = cv2.minAreaRect(p.astype(np.float32))
            a = np.deg2rad(a_deg)
            if w < h:
                w, h = h, w
                a += np.pi / 2
            while not (a < np.pi / 2 and a >= -np.pi / 2):
                a = a - np.pi if a >= np.pi / 2 else a + np.pi
            outs.append([x, y, w, h, a])
        return torch.tensor(outs, dtype=torch.float32)

    def _scale_obb_anisotropic_exact(self, boxes_cxcywh_angle, sx, sy):
        """Scale OBBs anisotropically via poly transform and minAreaRect."""
        boxes = boxes_cxcywh_angle
        if boxes.numel() == 0:
            return boxes.clone()
        device, dtype = boxes.device, boxes.dtype
        polys8 = self._obb_to_poly_le90_torch(boxes)
        polys8[:, 0::2] *= sx
        polys8[:, 1::2] *= sy
        obb_scaled = self._poly2obb_le90_cv2_batch(polys8).to(device=device, dtype=dtype)
        return obb_scaled







    def _build_fallback_subset_and_scale(self, proposals_global, rel_pairs_fb, rel_labels_fb, img_info, out_size, *, lb_meta=None):

        device = proposals_global.bbox.device
        H, W = float(img_info['height']), float(img_info['width'])
        S = float(out_size)
        use_lb = lb_meta is not None
        scale = None
        pad_left = None
        pad_top = None
        if use_lb:
            try:
                scale = float(lb_meta.get("scale", 0.0))
                pad_left = float(lb_meta.get("pad_left", 0.0))
                pad_top = float(lb_meta.get("pad_top", 0.0))
            except Exception:
                use_lb = False
        if use_lb and (scale is None or scale <= 0.0):
            use_lb = False

        # sx/sy are used as scale factors. For letterbox we use isotropic scaling.
        sx, sy = (float(scale), float(scale)) if use_lb else (S / W, S / H)

        uniq_ids = torch.unique(rel_pairs_fb.flatten()).to(device=device, dtype=torch.long)

        try:
            props_fb = proposals_global[uniq_ids];
            indexed = True
        except Exception:
            indexed = False

            props_fb = BoxList(proposals_global.bbox[uniq_ids].clone(), image_size=proposals_global.size,
                               mode=proposals_global.mode)
            if hasattr(proposals_global, "fields"):
                for f in proposals_global.fields():
                    try:
                        v = proposals_global.get_field(f)
                        if torch.is_tensor(v) and v.size(0) == proposals_global.bbox.size(0):
                            props_fb.add_field(f, v[uniq_ids])
                    except Exception:
                        pass

        # Fallback only needs object-aligned fields. Dropping triplet fields
        # avoids quadratic slicing on later proposal[pair_idx] access.
        props_fb = self._drop_triplet_fields(props_fb)

        # The fallback branch repairs residual coverage without patch-only context.
        try:
            for fld in ("global_memory", "global_memory_valid", "global_norm_bbox"):
                if props_fb.has_field(fld):
                    del props_fb.extra_fields[fld]
            props_fb.add_field(
                "disable_global_memory",
                torch.ones((len(props_fb),), dtype=torch.bool, device=device),
            )
            props_fb.add_field(
                "is_fallback_branch",
                torch.ones((len(props_fb),), dtype=torch.bool, device=device),
            )
        except Exception:
            pass

        # Keep global id mapping for later merge/dedup (critical for predcls/sgcls evaluation).
        try:
            if props_fb is not None and len(props_fb) > 0:
                if not props_fb.has_field("original_indices"):
                    props_fb.add_field("original_indices", uniq_ids.clone().detach())
                if not props_fb.has_field("original_gt_indices"):
                    props_fb.add_field("original_gt_indices", uniq_ids.clone().detach())
        except Exception:
            pass

        if props_fb.bbox.size(1) == 5:

            props_fb.bbox = self._clip_obb_to_canvas_le90(props_fb.bbox, W, H)
            if use_lb:
                props_fb.bbox[:, 0] = props_fb.bbox[:, 0] * sx + float(pad_left)
                props_fb.bbox[:, 1] = props_fb.bbox[:, 1] * sy + float(pad_top)
                props_fb.bbox[:, 2] = props_fb.bbox[:, 2] * sx
                props_fb.bbox[:, 3] = props_fb.bbox[:, 3] * sy
                props_fb.size = (int(S), int(S))

                props_fb.bbox = self._clip_obb_to_canvas_le90(props_fb.bbox, S, S)
            else:
                props_fb.bbox = self._scale_obb_anisotropic_exact(props_fb.bbox, sx, sy)
                props_fb.size = (int(S), int(S))

                props_fb.bbox = self._clip_obb_to_canvas_le90(props_fb.bbox, S, S)
        else:
            if use_lb:
                props_fb.bbox[:, [0, 2]] = props_fb.bbox[:, [0, 2]] * sx + float(pad_left)
                props_fb.bbox[:, [1, 3]] = props_fb.bbox[:, [1, 3]] * sy + float(pad_top)
                props_fb.bbox[:, [0, 2]].clamp_(0.0, float(S))
                props_fb.bbox[:, [1, 3]].clamp_(0.0, float(S))
            else:
                props_fb.bbox[:, [0, 2]] *= sx
                props_fb.bbox[:, [1, 3]] *= sy
            props_fb.size = (int(S), int(S))


        try:
            if 'boxes_per_cls' in props_fb.fields():
                bpc = props_fb.get_field('boxes_per_cls').clone()
                if bpc.dim() == 3 and bpc.size(-1) == 5:
                    flat = bpc.reshape(-1, 5)

                    flat = self._clip_obb_to_canvas_le90(flat, W, H)
                    if use_lb:
                        flat[:, 0] = flat[:, 0] * sx + float(pad_left)
                        flat[:, 1] = flat[:, 1] * sy + float(pad_top)
                        flat[:, 2] = flat[:, 2] * sx
                        flat[:, 3] = flat[:, 3] * sy
                    else:
                        flat = self._scale_obb_anisotropic_exact(flat, sx, sy)
                    flat = self._clip_obb_to_canvas_le90(flat, S, S)
                    bpc = flat.view_as(bpc)
                    props_fb.add_field('boxes_per_cls', bpc)
                elif bpc.dim() == 3 and bpc.size(-1) == 4:
                    if use_lb:
                        bpc[..., [0, 2]] = bpc[..., [0, 2]] * sx + float(pad_left)
                        bpc[..., [1, 3]] = bpc[..., [1, 3]] * sy + float(pad_top)
                    else:
                        bpc[..., [0, 2]] *= sx
                        bpc[..., [1, 3]] *= sy
                    props_fb.add_field('boxes_per_cls', bpc)
        except Exception as e:
            pass


        N = proposals_global.bbox.size(0)
        id2local = torch.full((N,), -1, dtype=torch.long, device=device)
        id2local[uniq_ids] = torch.arange(uniq_ids.numel(), device=device, dtype=torch.long)
        pairs_fb_local = id2local[rel_pairs_fb]


        labels_fb_local = rel_labels_fb
        return props_fb, pairs_fb_local, labels_fb_local


    def _rescale_result_to_full(self, result_boxlist, img_info, S, *, lb_meta=None):

        H, W = float(img_info['height']), float(img_info['width'])
        use_lb = lb_meta is not None
        scale = None
        pad_left = None
        pad_top = None
        if use_lb:
            try:
                scale = float(lb_meta.get("scale", 0.0))
                pad_left = float(lb_meta.get("pad_left", 0.0))
                pad_top = float(lb_meta.get("pad_top", 0.0))
            except Exception:
                use_lb = False
        if use_lb and (scale is None or scale <= 0.0):
            use_lb = False

        sx = W / float(S)
        sy = H / float(S)


        if use_lb:
            inv = 1.0 / float(scale)
            if result_boxlist.bbox.size(1) == 5:
                b = result_boxlist.bbox
                b[:, 0] = (b[:, 0] - float(pad_left)) * inv
                b[:, 1] = (b[:, 1] - float(pad_top)) * inv
                b[:, 2] = b[:, 2] * inv
                b[:, 3] = b[:, 3] * inv
                result_boxlist.bbox = b
                result_boxlist.size = (int(W), int(H))
            else:
                b = result_boxlist.bbox
                b[:, [0, 2]] = (b[:, [0, 2]] - float(pad_left)) * inv
                b[:, [1, 3]] = (b[:, [1, 3]] - float(pad_top)) * inv
                result_boxlist.bbox = b
                result_boxlist.size = (int(W), int(H))
        else:
            if result_boxlist.bbox.size(1) == 5:
                result_boxlist.bbox = self._scale_obb_anisotropic_exact(result_boxlist.bbox, sx, sy)
                result_boxlist.size = (int(W), int(H))
            else:
                result_boxlist.bbox[:, [0, 2]] *= sx
                result_boxlist.bbox[:, [1, 3]] *= sy
                result_boxlist.size = (int(W), int(H))


        if result_boxlist.has_field('target'):
            tgt = result_boxlist.get_field('target')
            if isinstance(tgt, BoxList):
                if use_lb:
                    inv = 1.0 / float(scale)
                    if tgt.bbox.size(1) == 5:
                        b = tgt.bbox
                        b[:, 0] = (b[:, 0] - float(pad_left)) * inv
                        b[:, 1] = (b[:, 1] - float(pad_top)) * inv
                        b[:, 2] = b[:, 2] * inv
                        b[:, 3] = b[:, 3] * inv
                        tgt.bbox = b
                        tgt.size = (int(W), int(H))
                    else:
                        b = tgt.bbox
                        b[:, [0, 2]] = (b[:, [0, 2]] - float(pad_left)) * inv
                        b[:, [1, 3]] = (b[:, [1, 3]] - float(pad_top)) * inv
                        tgt.bbox = b
                        tgt.size = (int(W), int(H))
                else:
                    if tgt.bbox.size(1) == 5:
                        tgt.bbox = self._scale_obb_anisotropic_exact(tgt.bbox, sx, sy)
                        tgt.size = (int(W), int(H))
                    else:
                        tgt.bbox[:, [0, 2]] *= sx
                        tgt.bbox[:, [1, 3]] *= sy
                        tgt.size = (int(W), int(H))
                result_boxlist.add_field('target', tgt)

        return result_boxlist

    def _clip_obb_to_canvas_le90(self, obb, W, H):
        if obb.numel() == 0:
            return obb
        polys8 = self._obb_to_poly_le90_torch(obb).clone()
        polys8[:, 0::2].clamp_(0.0, float(W))
        polys8[:, 1::2].clamp_(0.0, float(H))
        obb2 = self._poly2obb_le90_cv2_batch(polys8).to(device=obb.device, dtype=obb.dtype)

        obb2[:, 0].clamp_(0.0, float(W))
        obb2[:, 1].clamp_(0.0, float(H))
        obb2[:, 2].clamp_(0.0, float(W))
        obb2[:, 3].clamp_(0.0, float(H))
        return obb2

    def _empty_relation_result(self, img_info, device):

        W, H = int(img_info['width']), int(img_info['height'])
        is_obb = 'OBB'
        box_dim = 5 if is_obb else 4
        mode = 'xywha' if is_obb else 'xyxy'

        bbox = torch.empty((0, box_dim), dtype=torch.float32, device=device)
        out = BoxList(bbox, (W, H), mode=mode)


        num_rel_cls = int(self.ori_cfg.MODEL.ROI_RELATION_HEAD.NUM_CLASSES)

        out.add_field('pred_labels', torch.empty((0,), dtype=torch.long, device=device))
        out.add_field('pred_scores', torch.empty((0,), dtype=torch.float32, device=device))
        out.add_field('rel_pair_idxs', torch.empty((0, 2), dtype=torch.long, device=device))
        out.add_field('pred_rel_labels', torch.empty((0,), dtype=torch.long, device=device))
        out.add_field('pred_rel_scores', torch.empty((0, num_rel_cls + 1), dtype=torch.float32, device=device))
        return out






    def _build_relation_windows_greedy_np(
            self,
            img_info,
            proposals_boxlist,
            rel_pairs=None,
            rel_labels=None,
            model_input_size=2048,
            max_window_size=4096,
            overlap_ratio=0.15,
            max_extra=64,
            coverage_iof_thr=0.5,
            pad_scale=1.2,
            hybrid_iou_th=0.25,
            eps_px=None,
            grid_size=None,
            max_neighbors=512,
            min_gain_per_win=2,
            hub_topk=16,
            rel_scores=None,
            strong_thr=None,
            weak_thr=None,
    ):
        """Build relation-guided windows with the released greedy RWA policy."""


        def _to_hbb_np(boxlist):
            b = boxlist.bbox
            if b.numel() == 0:
                return np.zeros((0, 4), dtype=np.float32)
            if b.shape[-1] == 4:
                return b.detach().cpu().numpy().astype(np.float32)
            try:
                from maskrcnn_benchmark.structures.boxlist_ops import obb2poly
                polys = obb2poly(b, self.version)
                xs, ys = polys[:, 0::2], polys[:, 1::2]
                x1, y1 = xs.min(dim=1).values, ys.min(dim=1).values
                x2, y2 = xs.max(dim=1).values, ys.max(dim=1).values
                return torch.stack([x1, y1, x2, y2], dim=1).detach().cpu().numpy().astype(np.float32)
            except Exception:
                cx, cy, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
                x1 = cx - 0.5 * w
                y1 = cy - 0.5 * h
                x2 = cx + 0.5 * w
                y2 = cy + 0.5 * h
                hbb = torch.stack([x1, y1, x2, y2], dim=1)
                return hbb.detach().cpu().numpy().astype(np.float32)

        def _int_side_clamped(side, W, H):
            s = int(round(float(side)))
            return max(1, min(s, int(W), int(H)))

        def _snap_square_centered_int(union_xyxy, side, W, H):
            s = _int_side_clamped(side, W, H)
            cx = 0.5 * (float(union_xyxy[0]) + float(union_xyxy[2]))
            cy = 0.5 * (float(union_xyxy[1]) + float(union_xyxy[3]))
            x1 = int(round(cx - 0.5 * s))
            y1 = int(round(cy - 0.5 * s))
            x1 = max(0, min(x1, int(W) - s))
            y1 = max(0, min(y1, int(H) - s))
            return [x1, y1, x1 + s, y1 + s]

        def _tile_square_cover_int(union_xyxy, side, W, H, overlap):
            s = _int_side_clamped(side, W, H)
            stride = int(round(s * (1.0 - float(overlap))))
            stride = max(1, min(stride, s))
            ux1, uy1, ux2, uy2 = [float(v) for v in union_xyxy]
            x_start = max(0, (int(math.floor(ux1 / stride)) * stride))
            y_start = max(0, (int(math.floor(uy1 / stride)) * stride))
            x_last = max(0, min(int(W) - s, int(math.ceil((ux2 - s) / stride)) * stride))
            y_last = max(0, min(int(H) - s, int(math.ceil((uy2 - s) / stride)) * stride))
            wins = []
            x_cur = x_start
            while x_cur <= x_last:
                y_cur = y_start
                while y_cur <= y_last:
                    wins.append([x_cur, y_cur, x_cur + s, y_cur + s])
                    y_cur += stride
                x_cur += stride
            if not wins:
                cx = 0.5 * (ux1 + ux2)
                cy = 0.5 * (uy1 + uy2)
                x1 = max(0, min(int(round(cx - 0.5 * s)), int(W) - s))
                y1 = max(0, min(int(round(cy - 0.5 * s)), int(H) - s))
                wins = [[x1, y1, x1 + s, y1 + s]]
            return wins

        def _inflate_clip(win, W, H, m=2):
            x1, y1, x2, y2 = int(win[0]), int(win[1]), int(win[2]), int(win[3])
            return [max(0, x1 - m), max(0, y1 - m), min(W, x2 + m), min(H, y2 + m)]

        def _rect_iou_pair(a, b):
            ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
            ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
            inter = iw * ih
            aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
            bb = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
            return inter / (aa + bb - inter + 1e-6)


        if strong_thr is None:
            strong_thr = float(coverage_iof_thr)
        if weak_thr is None:
            weak_thr = float(coverage_iof_thr)
        strong_thr = float(strong_thr)
        weak_thr = float(weak_thr)


        W, H = int(img_info["width"]), int(img_info["height"])
        max_window_size = int(min(int(max_window_size), min(W, H)))

        boxes = _to_hbb_np(proposals_boxlist)
        B = boxes.shape[0]
        if B == 0:
            return np.empty((0, 4), np.int32), np.empty((0, 4), np.float32)

        centers = np.stack([(boxes[:, 0] + boxes[:, 2]) * 0.5,
                            (boxes[:, 1] + boxes[:, 3]) * 0.5], axis=1).astype(np.float32)

        S = float(model_input_size)
        if eps_px is None:
            diag = np.sqrt(np.maximum(1.0, (boxes[:, 2] - boxes[:, 0])) *
                           np.maximum(1.0, (boxes[:, 3] - boxes[:, 1])))
            med = float(np.median(diag)) if diag.size > 0 else S / 3.0
            eps_px = float(np.clip(0.5 * med, 0.15 * S, 0.5 * S))
        if grid_size is None:
            grid_size = int(max(64, round(eps_px)))

        inv = 1.0 / float(grid_size)
        cell = defaultdict(list)
        for i in range(B):
            cx, cy = centers[i]
            cell[(int(cx * inv), int(cy * inv))].append(i)

        def neighbors(i):
            cx, cy = centers[i]
            gx, gy = int(cx * inv), int(cy * inv)
            r = max(1, int(math.ceil(eps_px / float(grid_size))))
            cand = []
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    cand.extend(cell.get((gx + dx, gy + dy), []))
            if not cand:
                return []
            cand = list(set(cand))
            if i in cand:
                cand.remove(i)
            res, bi = [], boxes[i]
            for j in cand[:max_neighbors]:
                dx, dy = centers[j][0] - cx, centers[j][1] - cy
                if (dx * dx + dy * dy) <= (eps_px * eps_px):
                    res.append(j)
                elif hybrid_iou_th > 0.0 and _rect_iou_pair(bi, boxes[j]) >= hybrid_iou_th:
                    res.append(j)
            return res


        score_vec = None
        if rel_pairs is None:
            rel_edges = np.zeros((0, 2), dtype=np.int32)
        elif isinstance(rel_pairs, np.ndarray):
            rel_edges = rel_pairs.astype(np.int32)
        elif isinstance(rel_pairs, (list, tuple)):
            rel_edges = np.asarray(rel_pairs, dtype=np.int32)
        else:
            if hasattr(rel_pairs, "numel") and rel_pairs.numel() > 0:
                rp = rel_pairs.detach().long().cpu().numpy()
                if rel_labels is not None:
                    lb = rel_labels.detach().long().cpu().numpy()
                    keep = (lb > 0)
                    rp = rp[keep]
                    if rel_scores is not None:
                        rs = rel_scores.detach()[keep]
                    else:
                        rs = None
                else:
                    rs = rel_scores.detach() if rel_scores is not None else None
                rel_edges = rp.astype(np.int32)
                if rs is not None and rs.numel() == rel_edges.shape[0]:
                    score_vec = rs.float().cpu().numpy()
            else:
                rel_edges = np.zeros((0, 2), dtype=np.int32)

        if rel_edges.shape[0] == 0:
            return np.empty((0, 4), np.int32), np.empty((0, 4), np.float32)


        parent = list(range(B))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def unite(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for i in range(B):
            for j in neighbors(i):
                unite(i, j)

        for a, b in rel_edges.tolist():
            if 0 <= int(a) < B and 0 <= int(b) < B:
                unite(int(a), int(b))

        comp = defaultdict(list)
        for i in range(B):
            comp[find(i)].append(i)
        clusters = list(comp.values())



        def _clip_rect_centered_max(union_xyxy):
            ux1, uy1, ux2, uy2 = [float(v) for v in union_xyxy]
            rw = min(max(1.0, ux2 - ux1), float(max_window_size))
            rh = min(max(1.0, uy2 - uy1), float(max_window_size))
            cx = 0.5 * (ux1 + ux2)
            cy = 0.5 * (uy1 + uy2)
            x1 = max(0.0, min(cx - 0.5 * rw, float(W) - rw))
            y1 = max(0.0, min(cy - 0.5 * rh, float(H) - rh))
            return [int(round(x1)), int(round(y1)), int(round(x1 + rw)), int(round(y1 + rh))]

        cands, seen = [], set()
        for m in clusters:
            b = boxes[m]
            cmin, cmax = b[:, :2].min(axis=0), b[:, 2:].max(axis=0)
            union = [float(cmin[0]), float(cmin[1]), float(cmax[0]), float(cmax[1])]
            uw, uh = union[2] - union[0], union[3] - union[1]

            side = max(float(model_input_size), float(max(uw, uh) * pad_scale))
            if side <= float(max_window_size):
                cand_wins = [_snap_square_centered_int(union, side, W, H)]
            else:
                cand_wins = _tile_square_cover_int(union, float(max_window_size), W, H, overlap_ratio)

            for wxy in cand_wins:
                key = tuple(int(v) for v in wxy)
                if key not in seen:
                    seen.add(key)
                    cands.append((wxy, union))

        if not cands:
            return np.empty((0, 4), np.int32), np.empty((0, 4), np.float32)

        wins = np.asarray([c[0] for c in cands], dtype=np.int32)
        unions = np.asarray([c[1] for c in cands], dtype=np.float32)

        C = wins.shape[0]
        box_area = np.maximum(1.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
        iof = np.zeros((B, C), dtype=np.float32)
        for s in range(0, C, 1024):
            e = min(C, s + 1024)
            w = wins[s:e].astype(np.float32)
            wx1, wy1, wx2, wy2 = w[:, 0][None, :], w[:, 1][None, :], w[:, 2][None, :], w[:, 3][None, :]
            bx1, by1, bx2, by2 = boxes[:, 0:1], boxes[:, 1:2], boxes[:, 2:3], boxes[:, 3:4]
            ix1, iy1 = np.maximum(bx1, wx1), np.maximum(by1, wy1)
            ix2, iy2 = np.minimum(bx2, wx2), np.minimum(by2, wy2)
            iw, ih = np.maximum(0.0, ix2 - ix1), np.maximum(0.0, iy2 - iy1)
            inter = iw * ih
            iof[:, s:e] = inter / box_area[:, None]

        u = rel_edges[:, 0].astype(np.int32)
        v = rel_edges[:, 1].astype(np.int32)
        iu = iof[u]
        iv = iof[v]
        mx = np.maximum(iu, iv)
        mn = np.minimum(iu, iv)
        cover = np.logical_and(mx >= strong_thr, mn >= weak_thr)

        if score_vec is None:
            static_gain = cover.sum(axis=0).astype(np.float32)
        else:
            static_gain = (cover.astype(np.float32) * score_vec[:, None]).sum(axis=0).astype(np.float32)

        budget = int(max_extra)
        min_gain = int(max(1, min_gain_per_win))
        valid = [int(j) for j in range(C) if static_gain[j] >= (min_gain if score_vec is None else 1e-6)]
        if not valid and C > 0:
            jbest = int(np.argmax(static_gain))
            if static_gain[jbest] > 0:
                valid = [jbest]
        if not valid:
            return np.empty((0, 4), np.int32), np.empty((0, 4), np.float32)

        picked = select_relation_window_indices(
            cover=cover,
            valid_indices=valid,
            budget=budget,
            min_gain=min_gain,
            score_vec=score_vec,
        )

        if not picked:
            return np.empty((0, 4), np.int32), np.empty((0, 4), np.float32)

        picked_unique = list(dict.fromkeys(int(j) for j in picked))
        picked = np.asarray(picked_unique, dtype=np.int32)

        rel_windows = np.asarray([_inflate_clip(wins[j], W, H, m=2) for j in picked], dtype=np.int32)
        rel_unions = unions[picked].astype(np.float32)

        return rel_windows, rel_unions


    import numpy as np



    def _merge_windows_by_coverage_np(
            self,
            base_windows,
            rel_windows,
            rel_unions,
            cover_thr=0.85,
            dup_iou_thr=0.98,
            eps_gain=1e-3,


            boxes_hbb_xyxy=None,
            rel_edges_fg=None,
            iof_thr_base=0.7,
            max_add=64,


            gain_mode="visible",
            strong_thr=0.30,
            weak_thr=0.05,
            post_selection_mode="coverage_resort",
    ):
        """Merge overlapping windows while preserving relation-pair coverage."""
        import numpy as np

        base = np.asarray(base_windows, np.int32) if base_windows is not None else np.empty((0, 4), np.int32)
        if rel_windows is None or getattr(rel_windows, "size", 0) == 0:
            return base

        rel_w = np.asarray(rel_windows, np.int32)
        unions = np.asarray(rel_unions, np.float32) if rel_unions is not None else np.empty((0, 4), np.float32)

        def inter(a, b):
            ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
            ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
            return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

        def iou(a, b, eps=1e-6):
            ia = inter(a, b)
            aa = max(1.0, float(a[2] - a[0]) * float(a[3] - a[1]))
            bb = max(1.0, float(b[2] - b[0]) * float(b[3] - b[1]))
            return ia / (aa + bb - ia + eps)

        if boxes_hbb_xyxy is not None and rel_edges_fg is not None and len(rel_edges_fg) > 0:
            boxes = np.asarray(boxes_hbb_xyxy, np.float32)
            edges = np.asarray(rel_edges_fg, np.int32)

            def iof_boxes_in_windows(boxes_xyxy, wins_xyxy_int):
                B2 = boxes_xyxy.shape[0]
                C2 = wins_xyxy_int.shape[0]
                if B2 == 0 or C2 == 0:
                    return np.zeros((B2, C2), dtype=np.float32)

                boxes_f = boxes_xyxy.astype(np.float32)
                wins_f = wins_xyxy_int.astype(np.float32)

                box_area = np.maximum(
                    1.0,
                    (boxes_f[:, 2] - boxes_f[:, 0]) * (boxes_f[:, 3] - boxes_f[:, 1])
                ).astype(np.float32)

                iof = np.zeros((B2, C2), dtype=np.float32)
                step = 1024

                bx1, by1, bx2, by2 = boxes_f[:, 0:1], boxes_f[:, 1:2], boxes_f[:, 2:3], boxes_f[:, 3:4]
                for s in range(0, C2, step):
                    e = min(C2, s + step)
                    w = wins_f[s:e]
                    wx1, wy1, wx2, wy2 = w[:, 0][None, :], w[:, 1][None, :], w[:, 2][None, :], w[:, 3][None, :]
                    ix1, iy1 = np.maximum(bx1, wx1), np.maximum(by1, wy1)
                    ix2, iy2 = np.minimum(bx2, wx2), np.minimum(by2, wy2)
                    iw, ih = np.maximum(0.0, ix2 - ix1), np.maximum(0.0, iy2 - iy1)
                    inter_ = (iw * ih).astype(np.float32)
                    iof[:, s:e] = inter_ / box_area[:, None]
                return iof

            def edge_strict_mat(iof_mat, edges_uv, thr):
                """(E,C) bool : same window strict"""
                if edges_uv is None or len(edges_uv) == 0:
                    return np.zeros((0, iof_mat.shape[1]), dtype=np.bool_)
                if iof_mat.shape[1] == 0:
                    return np.zeros((edges_uv.shape[0], 0), dtype=np.bool_)
                u = edges_uv[:, 0].astype(np.int32)
                v = edges_uv[:, 1].astype(np.int32)
                return np.logical_and(iof_mat[u] >= float(thr), iof_mat[v] >= float(thr))

            def edge_visible_mat(iof_mat, edges_uv, strong_thr_, weak_thr_):
                """(E,C) bool : same window visible (strong/weak)"""
                if edges_uv is None or len(edges_uv) == 0:
                    return np.zeros((0, iof_mat.shape[1]), dtype=np.bool_)
                if iof_mat.shape[1] == 0:
                    return np.zeros((edges_uv.shape[0], 0), dtype=np.bool_)
                u = edges_uv[:, 0].astype(np.int32)
                v = edges_uv[:, 1].astype(np.int32)
                iu = iof_mat[u]
                iv = iof_mat[v]
                mx = np.maximum(iu, iv)
                mn = np.minimum(iu, iv)
                return np.logical_and(mx >= float(strong_thr_), mn >= float(weak_thr_))

            def covered_by_mode(iof_mat, edges_uv, mode, thr_strict, strong_t, weak_t):
                """(E,) bool"""
                if edges_uv is None or len(edges_uv) == 0:
                    return np.zeros((0,), dtype=np.bool_)
                if str(mode).lower() == "strict":
                    m = edge_strict_mat(iof_mat, edges_uv, thr=thr_strict)
                else:
                    m = edge_visible_mat(iof_mat, edges_uv, strong_thr_=strong_t, weak_thr_=weak_t)
                return np.any(m, axis=1) if m.shape[1] > 0 else np.zeros((edges_uv.shape[0],), dtype=np.bool_)

            merged = [bw for bw in base]


            iof_base = iof_boxes_in_windows(boxes, base)
            covered_base_strict = covered_by_mode(
                iof_base, edges, mode="strict",
                thr_strict=float(iof_thr_base),
                strong_t=float(strong_thr), weak_t=float(weak_thr)
            )
            holes_mask = ~covered_base_strict
            holes_edges = edges[holes_mask]
            n_holes = int(holes_edges.shape[0])

            if n_holes == 0:
                return np.asarray(merged, np.int32)


            iof_rel = iof_boxes_in_windows(boxes, rel_w)
            if str(gain_mode).lower() == "strict":
                mat_rel = edge_strict_mat(iof_rel, holes_edges, thr=float(iof_thr_base))
            else:
                mat_rel = edge_visible_mat(iof_rel, holes_edges, strong_thr_=float(strong_thr),
                                           weak_thr_=float(weak_thr))

            # Preserve the selected RWA policy order while dropping duplicate
            # or zero-gain relation windows.
            if str(post_selection_mode).lower() == "preserve_selected":
                remaining = np.ones((n_holes,), dtype=np.bool_)
                add_cnt = 0
                for j in range(rel_w.shape[0]):
                    if add_cnt >= int(max_add) or not np.any(remaining):
                        break
                    rw = rel_w[j]
                    if any(iou(rw, mw) >= float(dup_iou_thr) for mw in merged):
                        continue
                    newly_covered = np.logical_and(remaining, mat_rel[:, j])
                    if not np.any(newly_covered):
                        continue
                    merged.append(rw)
                    remaining = np.logical_and(remaining, ~mat_rel[:, j])
                    add_cnt += 1
                return np.asarray(merged, np.int32)


            remaining = np.ones((n_holes,), dtype=np.bool_)
            used = np.zeros((rel_w.shape[0],), dtype=np.bool_)

            add_cnt = 0
            while add_cnt < int(max_add):
                if mat_rel.shape[1] == 0:
                    break
                rem_idx = np.where(remaining)[0]
                if rem_idx.size == 0:
                    break

                gains = mat_rel[rem_idx].sum(axis=0).astype(np.int32)
                gains[used] = -1
                j = int(np.argmax(gains))
                best_gain = int(gains[j])
                if best_gain <= 0:
                    break

                rw = rel_w[j]


                if any(iou(rw, mw) >= float(dup_iou_thr) for mw in merged):
                    used[j] = True
                    continue

                merged.append(rw)
                used[j] = True
                add_cnt += 1


                hit = mat_rel[:, j]
                remaining = np.logical_and(remaining, ~hit)

            return np.asarray(merged, np.int32)


        merged = [bw for bw in base]


        if unions.size == 0:
            for rw in rel_w:
                if any(iou(rw, mw) >= float(dup_iou_thr) for mw in merged):
                    continue
                merged.append(rw)
            return np.asarray(merged, np.int32)

        def iof_u_in_w(u, w, eps=1e-6):
            ia = inter(u, w)
            ua = max(1.0, float(u[2] - u[0]) * float(u[3] - u[1]))
            return ia / (ua + eps)


        U = len(unions)
        best_cov = np.zeros((U,), dtype=np.float32)
        for i, u in enumerate(unions):
            if base.shape[0] > 0:
                covs = [iof_u_in_w(u, bw) for bw in base]
                best_cov[i] = float(np.max(covs)) if len(covs) > 0 else 0.0
            else:
                best_cov[i] = 0.0

        pairwise = (len(rel_w) == U)

        if pairwise:
            for idx, rw in enumerate(rel_w):
                u = unions[idx]
                if best_cov[idx] >= float(cover_thr):
                    continue
                cov_rw = iof_u_in_w(u, rw)
                if cov_rw <= best_cov[idx] + float(eps_gain):
                    continue
                if any(iou(rw, mw) >= float(dup_iou_thr) for mw in merged):
                    continue
                merged.append(rw)
                best_cov[idx] = max(best_cov[idx], cov_rw)
        else:
            for rw in rel_w:
                cov_rw_all = np.array([iof_u_in_w(u, rw) for u in unions], dtype=np.float32)
                mask = (best_cov < float(cover_thr))
                if not np.any(mask):
                    break
                valid_cov = np.where(mask, cov_rw_all, -1.0)
                j = int(np.argmax(valid_cov))
                cov_best = float(valid_cov[j])
                if cov_best <= best_cov[j] + float(eps_gain):
                    continue
                if any(iou(rw, mw) >= float(dup_iou_thr) for mw in merged):
                    continue
                merged.append(rw)
                best_cov[j] = max(best_cov[j], cov_best)

        return np.asarray(merged, np.int32)

    def _build_pair_adjacency(self, rel_pairs, num_boxes):
        """Build object-to-relation adjacency for candidate pairs."""
        import numpy as np
        if rel_pairs is None or rel_pairs.numel() == 0 or num_boxes <= 0:
            return [[] for _ in range(max(1, int(num_boxes)))]
        K = int(rel_pairs.size(0))
        adj = [[] for _ in range(num_boxes)]
        rp = rel_pairs.detach().cpu().numpy()
        for pid in range(K):
            u = int(rp[pid, 0]);
            v = int(rp[pid, 1])
            if u < 0 or v < 0 or u >= num_boxes or v >= num_boxes or u == v:
                continue
            adj[u].append((pid, v))
            adj[v].append((pid, u))
        return adj



    def _finalize_pair_coverage(
        self,
        img_idx,
        rel_pairs,
        rel_labels,
        covered_mask,
        positive_only=True,
    ):
        """Finalize covered and residual relation-pair sets for one image."""
        import numpy as np
        if rel_pairs is None or rel_pairs.numel() == 0 or covered_mask is None:
            cov = {
                "uncovered_idx_np": np.zeros((0,), dtype=np.int32),
            }
            if not hasattr(self, "_rel_pair_coverage"):
                self._rel_pair_coverage = {}
            self._rel_pair_coverage[img_idx] = cov
            return cov

        K = int(rel_pairs.size(0))

        if positive_only and (rel_labels is not None):
            consider = (rel_labels.detach().cpu().numpy() > 0)
        else:
            consider = np.ones((K,), dtype=bool)

        consider_idx_np = np.where(consider)[0].astype(np.int32)
        covered_consider = covered_mask[consider_idx_np]
        uncovered_local = np.where(~covered_consider)[0].astype(np.int32)
        uncovered_idx_np = consider_idx_np[uncovered_local]

        cov = {
            "uncovered_idx_np": uncovered_idx_np,
        }
        if not hasattr(self, "_rel_pair_coverage"):
            self._rel_pair_coverage = {}
        self._rel_pair_coverage[img_idx] = cov
        return cov
