# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
import numpy as np
import torch
from maskrcnn_benchmark.modeling import registry
from torch import nn
from torch.nn import functional as F
Tensor = torch.Tensor
from .model_motifs import LSTMContext, FrequencyBias

from maskrcnn_benchmark.modeling.utils import cat
from .model_msg_passing import IMPDualSideNodeGMContext

from .model_vctree import VCTreeLSTMContext
from .model_motifs import LSTMContext
from .model_motifs_with_attribute import AttributeLSTMContext
from .model_transformer import TransformerContext
from .modules.bias_module import build_bias_module
from .utils_relation import layer_init, get_box_info, get_box_pair_info,get_box_info_or,get_box_pair_info_or
# from maskrcnn_benchmark.data import get_dataset_statistics
from .model_dual_transformer import DualTransPredictor
# from extra.utils_funcion import FrequencyBias_GCL
import copy
import math
# from maskrcnn_benchmark.modeling.kl_divergence import KL_divergence
import random
from .utils_motifs import encode_orientedbox_info

from maskrcnn_benchmark.modeling.roi_heads.relation_head.utils_relation import nms_overlaps_rotated

from .utils_motifs import rel_vectors, obj_edge_vectors, to_onehot, nms_overlaps, encode_box_info 
## for penet 
from .utils_motifs import to_onehot, encode_box_info
from maskrcnn_benchmark.modeling.make_layers import make_fc


from sklearn.cluster import MiniBatchKMeans
from joblib import Parallel, delayed

from .agcn import _GraphConvolutionLayer_Collect, _GraphConvolutionLayer_Update
from sklearn.cluster import KMeans
from maskrcnn_benchmark.config import cfg
from maskrcnn_benchmark.modeling.roi_heads.relation_head.model_msg_passing import (
    PairwiseFeatureExtractor,
)
###BGNN
from maskrcnn_benchmark.modeling.roi_heads.relation_head.classifier import build_classifier

from .utils_relation import obj_prediction_nms
from maskrcnn_benchmark.structures.boxlist_ops import squeeze_tensor
### hestgg 
from maskrcnn_benchmark.structures.boxlist_ops import squeeze_tensor
from maskrcnn_benchmark.modeling.roi_heads.relation_head.model_HetSGG import HetSGG

from math import sqrt
import pandas as pd

###MLPrototype
from .model_motifs import LSTMContext, FrequencyBias
from .utils_prototype import *
from .utils_relation import layer_init
from .utils_motifs import obj_edge_vectors, rel_vectors, encode_box_info, nms_overlaps, to_onehot
from .model_Hybrid_Attention import SHA_Context, SHA_Encoder

import torch
import numpy as np


def _get_posthoc_logit_adjust_cfg(config):
    head_cfg = getattr(config.MODEL, "ROI_RELATION_HEAD", None)
    if head_cfg is None or not hasattr(head_cfg, "POSTHOC_LOGIT_ADJUST"):
        return None
    return head_cfg.POSTHOC_LOGIT_ADJUST


def _build_posthoc_logit_adjust_bias(config, statistics, num_rel_cls):
    la_cfg = _get_posthoc_logit_adjust_cfg(config)
    bias = torch.zeros(num_rel_cls, dtype=torch.float32)
    if la_cfg is None or not bool(getattr(la_cfg, "ENABLE", False)):
        return bias

    fg_matrix = statistics.get("fg_matrix", None)
    if fg_matrix is None:
        return bias
    if not torch.is_tensor(fg_matrix):
        fg_matrix = torch.as_tensor(fg_matrix)

    counts = fg_matrix.float().sum((0, 1))
    if counts.numel() != num_rel_cls:
        return bias

    eps = float(getattr(la_cfg, "EPS", 1e-6))
    tau = float(getattr(la_cfg, "TAU", 1.0))
    fg_only = bool(getattr(la_cfg, "FG_ONLY", True))
    zero_mean = bool(getattr(la_cfg, "ZERO_MEAN", True))

    if fg_only and num_rel_cls > 1:
        work = counts[1:].clamp_min(0)
        denom = work.sum().clamp(min=eps)
        dist = work / denom
        corr = -tau * torch.log(dist + eps)
        if zero_mean and corr.numel() > 0:
            corr = corr - corr.mean()
        bias[1:] = corr
        return bias

    work = counts.clamp_min(0)
    denom = work.sum().clamp(min=eps)
    dist = work / denom
    corr = -tau * torch.log(dist + eps)
    if zero_mean and corr.numel() > 0:
        corr = corr - corr.mean()
    bias[:corr.numel()] = corr[:num_rel_cls]
    return bias


def _init_posthoc_logit_adjust_state(module, config, statistics, num_rel_cls):
    la_cfg = _get_posthoc_logit_adjust_cfg(config)
    module.posthoc_logit_adjust_enable = bool(getattr(la_cfg, "ENABLE", False)) if la_cfg is not None else False
    module.posthoc_logit_adjust_apply_on_train = bool(getattr(la_cfg, "APPLY_ON_TRAIN", False)) if la_cfg is not None else False
    module.posthoc_logit_adjust_bias = _build_posthoc_logit_adjust_bias(config, statistics, num_rel_cls)


def _maybe_apply_posthoc_logit_adjustment(module, rel_dists):
    if rel_dists is None or not bool(getattr(module, "posthoc_logit_adjust_enable", False)):
        return rel_dists
    if module.training and not bool(getattr(module, "posthoc_logit_adjust_apply_on_train", False)):
        return rel_dists

    bias = getattr(module, "posthoc_logit_adjust_bias", None)
    if bias is None:
        return rel_dists
    if not torch.is_tensor(bias) or bias.numel() == 0:
        return rel_dists

    bias = bias.to(device=rel_dists.device, dtype=rel_dists.dtype)
    if bias.numel() != rel_dists.size(1):
        return rel_dists
    return rel_dists + bias.view(1, -1)


@registry.ROI_RELATION_PREDICTOR.register("HetSGG_Predictor")
class HetSGG_Predictor(nn.Module):
    def __init__(self, config, in_channels):
        super(HetSGG_Predictor, self).__init__()
        self.cfg = config
        self.num_obj_cls = config.MODEL.ROI_BOX_HEAD.NUM_CLASSES  # Duplicate
        self.num_rel_cls = config.MODEL.ROI_RELATION_HEAD.NUM_CLASSES  # Duplicate
        self.use_bias = config.MODEL.ROI_RELATION_HEAD.FREQUENCY_BAIS
        self.rel_aware_model_on = config.MODEL.ROI_RELATION_HEAD.RELATION_PROPOSAL_MODEL.SET_ON
        self.use_obj_recls_logits = config.MODEL.ROI_RELATION_HEAD.REL_OBJ_MULTI_TASK_LOSS

        self.rel_aware_loss_eval = None

        if config.MODEL.ROI_RELATION_HEAD.USE_GT_BOX:
            self.mode = "predcls" if config.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL else "sgcls"
        else:
            self.mode = "sgdet"
            
        self.obj_recls_logits_update_manner = (
            config.MODEL.ROI_RELATION_HEAD.OBJECT_CLASSIFICATION_MANNER
        )

        self.n_reltypes = config.MODEL.ROI_RELATION_HEAD.HETSGG.NUM_RELATION
        self.n_dim = config.MODEL.ROI_RELATION_HEAD.HETSGG.H_DIM
        self.n_ntypes = int(sqrt(self.n_reltypes))
        self.obj2rtype = {(i, j): self.n_ntypes*j+i for j in range(self.n_ntypes) for i in range(self.n_ntypes)}

        self.rel_classifier = build_classifier(self.num_rel_cls, self.num_rel_cls) # Linear Layer
        self.obj_classifier = build_classifier(self.num_obj_cls, self.num_obj_cls)

        self.context_layer = HetSGG(config, in_channels)
        self.pooling_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_POOLING_DIM
        _, corr_cfg = _get_corridor_cfg(config)
        self.corridor_fusion_mode = str(getattr(corr_cfg, "FUSION_MODE", "add")).lower()

        assert in_channels is not None
        if self.use_bias:
            from maskrcnn_benchmark.data import get_dataset_statistics
            statistics = get_dataset_statistics(config)
            self.freq_bias = FrequencyBias(config, statistics)
            self.freq_lambda = nn.Parameter(
                torch.Tensor([1.0]), requires_grad=False
            )  # hurt performance when set learnable


    def init_classifier_weight(self):
        # NOTE: build_classifier returns a single module, not a list.
        # Keep this for compatibility, but avoid incorrect iteration over ints/modules.
        try:
            self.obj_classifier.reset_parameters()
        except Exception:
            pass
        try:
            self.rel_classifier.reset_parameters()
        except Exception:
            pass


    def forward(
        self,
        inst_proposals,
        rel_pair_idxs,
        rel_labels,
        rel_binarys,
        roi_features,
        union_features,
        logger=None,
        is_training=None,
    ):
        if is_training is None:
            is_training = self.training

        union_main, corridor_feat, fusion_mode, corridor_weight = _split_corridor_bundle(union_features)

        # HetSGG keeps the graph/RMP trunk clean. Corridor is consumed inside
        # model_HetSGG either as a late predicate-logit residual or as an
        # explicit post-RMP edge residual, depending on HetSGG config.
        refined_obj_logits, rel_cls_logits = self.context_layer(
            roi_features,
            union_main,
            inst_proposals,
            rel_pair_idxs,
            corridor_features=corridor_feat,
            corridor_fusion_mode=fusion_mode,
            corridor_weight=corridor_weight,
            rel_gt_binarys=rel_binarys,
            logger=logger,
            is_training=is_training,
        )  # GNN
    
        if self.mode == "predcls":
            obj_labels = cat([proposal.get_field("labels") for proposal in inst_proposals], dim=0)
            refined_obj_logits = to_onehot(obj_labels, self.num_obj_cls)

        num_objs = [len(b) for b in inst_proposals]
        num_rels = [r.shape[0] for r in rel_pair_idxs]
        assert len(num_rels) == len(num_objs)
        obj_pred_logits = cat([each_prop.get_field("predict_logits") for each_prop in inst_proposals], dim=0)

        if self.use_obj_recls_logits:
            boxes_per_cls = cat([proposal.get_field("boxes_per_cls") for proposal in inst_proposals], dim=0)  # comes from post process of box_head
            # here we use the logits refinements by adding
            if self.obj_recls_logits_update_manner == "add":
                obj_pred_logits = refined_obj_logits + obj_pred_logits
            if self.obj_recls_logits_update_manner == "replace":
                obj_pred_logits = refined_obj_logits
            refined_obj_pred_labels = obj_prediction_nms(
                boxes_per_cls, obj_pred_logits, nms_thresh=0.5
            )
            obj_pred_labels = refined_obj_pred_labels
        else:
            obj_pred_labels = cat([each_prop.get_field("pred_labels") for each_prop in inst_proposals], dim=0)
        
        if self.use_bias:
            obj_pred_labels = obj_pred_labels.split(num_objs, dim=0)
            pair_preds = []
            for pair_idx, obj_pred in zip(rel_pair_idxs, obj_pred_labels):
                pair_preds.append(torch.stack((obj_pred[pair_idx[:, 0]], obj_pred[pair_idx[:, 1]]), dim=1))
            pair_pred = cat(pair_preds, dim=0)
            rel_cls_logits = rel_cls_logits + self.freq_bias.index_with_labels(pair_pred.long())

        obj_pred_logits = obj_pred_logits.split(num_objs, dim=0)
        rel_cls_logits = rel_cls_logits.split(num_rels, dim=0)
        add_losses = {}

        return obj_pred_logits, rel_cls_logits, add_losses



def make_roi_relation_predictor(cfg, in_channels):
    func = registry.ROI_RELATION_PREDICTOR[cfg.MODEL.ROI_RELATION_HEAD.PREDICTOR]
    return func(cfg, in_channels)



    
@registry.ROI_RELATION_PREDICTOR.register("RPCM")
class RPCM(nn.Module):
    def __init__(self, config, in_channels):
        super(RPCM, self).__init__()

        self.num_obj_cls = config.MODEL.ROI_BOX_HEAD.NUM_CLASSES
        self.num_att_cls = config.MODEL.ROI_ATTRIBUTE_HEAD.NUM_ATTRIBUTES
        self.num_rel_cls = config.MODEL.ROI_RELATION_HEAD.NUM_CLASSES
        self.cfg = config

        assert in_channels is not None
        self.in_channels = in_channels
        self.obj_dim = in_channels
        

        self.use_vision = config.MODEL.ROI_RELATION_HEAD.PREDICT_USE_VISION
        from maskrcnn_benchmark.data import get_dataset_statistics
        statistics = get_dataset_statistics(config)
        _init_posthoc_logit_adjust_state(self, config, statistics, self.num_rel_cls)

        obj_classes, rel_classes, att_classes = statistics['obj_classes'], statistics['rel_classes'], statistics[
            'att_classes']
        assert self.num_obj_cls == len(obj_classes)
        # assert self.num_att_cls == len(att_classes)
        assert self.num_rel_cls == len(rel_classes)
        self.obj_classes = obj_classes
        self.rel_classes = rel_classes
        self.num_obj_classes = len(obj_classes)
        
        self.hidden_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_HIDDEN_DIM 
        self.pooling_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_POOLING_DIM

        self.mlp_dim = 2048 # config.MODEL.ROI_RELATION_HEAD.PENET_MLP_DIM
        self.post_emb = nn.Linear(self.obj_dim, self.mlp_dim * 2)  

        self.embed_dim = 300 # config.MODEL.ROI_RELATION_HEAD.PENET_EMBED_DIM
        dropout_p = 0.2 # config.MODEL.ROI_RELATION_HEAD.PENET_DROPOUT
        
        # Use the passed-in config instead of the global `cfg` to avoid mismatches
        # when running different experiments (predcls/sgcls/sgdet, OBB/HBB, etc.).
        self.pairwise_feature_extractor = PairwiseFeatureExtractor(config, in_channels)
        obj_embed_vecs = obj_edge_vectors(obj_classes, wv_dir=self.cfg.GLOVE_DIR, wv_dim=self.embed_dim)  # load Glove for objects
        rel_embed_vecs = rel_vectors(rel_classes, wv_dir=config.GLOVE_DIR, wv_dim=self.embed_dim)   # load Glove for predicates
        self.obj_embed = nn.Embedding(self.num_obj_cls, self.embed_dim)
        self.rel_embed = nn.Embedding(self.num_rel_cls, self.embed_dim)
        with torch.no_grad():
            self.obj_embed.weight.copy_(obj_embed_vecs, non_blocking=True)
            self.rel_embed.weight.copy_(rel_embed_vecs, non_blocking=True)
       
        self.W_sub = MLP(self.embed_dim, self.mlp_dim // 2, self.mlp_dim, 2)
        self.W_obj = MLP(self.embed_dim, self.mlp_dim // 2, self.mlp_dim, 2)
        self.W_pred = MLP(self.embed_dim, self.mlp_dim // 2, self.mlp_dim, 2)

        self.gate_sub = nn.Linear(self.mlp_dim*2, self.mlp_dim)  
        self.gate_obj = nn.Linear(self.mlp_dim*2, self.mlp_dim)
        self.gate_pred = nn.Linear(self.mlp_dim*2, self.mlp_dim)
        self.corridor_fusion_mode = "add"
        self.rpcm_use_predictor_corridor = True
        self.rpcm_semantic_post_prior = False

        self.vis2sem = nn.Sequential(*[
            nn.Linear(self.mlp_dim, self.mlp_dim*2), nn.ReLU(True),
            nn.Dropout(dropout_p), nn.Linear(self.mlp_dim*2, self.mlp_dim)
        ])

        self.project_head = MLP(self.mlp_dim, self.mlp_dim, self.mlp_dim*2, 2)
        self.project_head2 = MLP(self.mlp_dim, self.mlp_dim, self.mlp_dim*2, 2)

        self.linear_sub = nn.Linear(self.mlp_dim, self.mlp_dim)
        self.linear_obj = nn.Linear(self.mlp_dim, self.mlp_dim)
        self.linear_pred = nn.Linear(self.mlp_dim, self.mlp_dim)
        self.linear_rel_rep = nn.Linear(self.mlp_dim, self.mlp_dim)
        self.linear_rel_rep2 = nn.Linear(self.mlp_dim, self.mlp_dim)
        
        self.norm_sub = nn.LayerNorm(self.mlp_dim)
        self.norm_obj = nn.LayerNorm(self.mlp_dim)
        self.norm_rel_rep = nn.LayerNorm(self.mlp_dim)
        self.norm_rel_rep2 = nn.LayerNorm(self.mlp_dim)

        self.dropout_sub = nn.Dropout(dropout_p)
        self.dropout_obj = nn.Dropout(dropout_p)
        self.dropout_rel_rep = nn.Dropout(dropout_p)
        self.dropout_rel_rep2 = nn.Dropout(dropout_p)
        
        self.dropout_rel = nn.Dropout(dropout_p)
        self.dropout_rel2 = nn.Dropout(dropout_p)
        self.dropout_pred = nn.Dropout(dropout_p)
       
        self.down_samp = MLP(self.pooling_dim, self.mlp_dim, self.mlp_dim, 2)

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        ##### refine object labels
        self.pos_embed = nn.Sequential(*[
            nn.Linear(9, 32), nn.BatchNorm1d(32, momentum= 0.001),
            nn.Linear(32, 128), nn.ReLU(inplace=True),
        ])

        self.type = self.cfg.Type
  
        
        self.obj_embed1 = nn.Embedding(self.num_obj_classes, self.embed_dim)
        with torch.no_grad():
            self.obj_embed1.weight.copy_(obj_embed_vecs, non_blocking=True)

        self.obj_dim = in_channels
        self.out_obj = make_fc(self.hidden_dim, self.num_obj_classes) 
        self.lin_obj_cyx = make_fc(self.obj_dim + self.embed_dim + 128, self.hidden_dim)

        if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX:
            if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
                self.mode = 'predcls'
            else:
                self.mode = 'sgcls'
        else:
            self.mode = 'sgdet'
        
        self.nms_thresh = self.cfg.TEST.RELATION.LATER_NMS_PREDICTION_THRES

        self.bias_module = build_bias_module(config, statistics)
        
    
        #####################################################################
        self.Par = config.EXP_nums 
        self.feat_update_step = config.feat_update_step

        if self.feat_update_step > 0:
            self.gcn_collect_feat = _GraphConvolutionLayer_Collect(self.mlp_dim*2, self.mlp_dim*2)
            self.gcn_update_feat = _GraphConvolutionLayer_Update(self.mlp_dim*2, self.mlp_dim*2)
        # =========================================================
        # Global Memory Injection (IMP-style): obj_gate + rel_gate
        # global_memory is injected into proposals, dim = 4096 by default
        # =========================================================
        self.global_mem_input_dim = getattr(self.cfg.MODEL.ROI_RELATION_HEAD, "GLOBAL_MEM_INPUT_DIM", 4096)

        # ---- object-side memory: project to roi_features dim (obj_dim / in_channels)
        self.global_mem_obj_proj = nn.Sequential(
            nn.Linear(self.global_mem_input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.obj_dim),
        )
        self.obj_mem_gate = nn.Sequential(
            nn.Linear(self.obj_dim * 2, 1),
            nn.Sigmoid()
        )

        # ---- semantic memory for predicate-side: project to mlp_dim (2048)
        self.global_mem_sem_proj = nn.Sequential(
            nn.Linear(self.global_mem_input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.mlp_dim),
        )

        # ---- relation prior from (mem_sub, mem_obj) -> rel_prior (mlp_dim)
        self.rel_prior_proj = nn.Sequential(
            nn.Linear(self.mlp_dim * 2, self.mlp_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.mlp_dim, self.mlp_dim),
        )

        # ---- gate between local union semantic (sem_pred) and rel_prior (IMP-style)
        self.rel_mem_gate = nn.Sequential(
            nn.Linear(self.mlp_dim * 2, 1),
            nn.Sigmoid()
        )

        self.rpcm_disable_obj_side_gm = bool(
            getattr(self.cfg.MODEL.ROI_RELATION_HEAD, "RPCM_DISABLE_OBJ_SIDE_GM", False)
        )
        self.rpcm_disable_rel_side_gm = bool(
            getattr(self.cfg.MODEL.ROI_RELATION_HEAD, "RPCM_DISABLE_REL_SIDE_GM", False)
        )
        self.rpcm_strict_disable_gm_on_fallback = False

        


    def build_dict(self,lists):
        dict_ = {}
        for i, sublist in enumerate(lists):
            for item in sublist:
                dict_[item] = i
        return dict_

    def construct_edge_data(self,obj_obj_map):

        edge_indices = obj_obj_map.nonzero(as_tuple=True)
        edge_index = torch.stack(edge_indices, dim=0)
        

        edge_value = torch.ones(edge_index.shape[1], dtype=torch.float).cuda()
        edge_value = edge_value / edge_value.sum()
        

        A = [(edge_index, edge_value)]
        

        return A

    @staticmethod
    def _proposal_field_any_true(proposals, field_name):
        for proposal in proposals or []:
            if not proposal.has_field(field_name):
                continue
            value = proposal.get_field(field_name)
            if torch.is_tensor(value):
                if value.numel() > 0 and bool(value.detach().bool().any().item()):
                    return True
            elif bool(value):
                return True
        return False








    def _get_map_idxs(self, proposals, proposal_pairs):
        rel_inds = []
        obj_num = sum([len(proposal) for proposal in proposals])
        rel_num = sum([len(proposal_pair) for proposal_pair in proposal_pairs])
        obj_obj_map = torch.zeros((obj_num, obj_num))
        pred_pred_map = torch.zeros((rel_num, rel_num)).cuda()

        offset = 0
        for proposal, proposal_pair in zip(proposals, proposal_pairs):
            rel_ind_i = proposal_pair
            obj_obj_map_i = torch.eye(len(proposal)).eq(0).float()
            obj_obj_map[offset:offset + len(proposal), offset:offset + len(proposal)] = obj_obj_map_i
            rel_ind_i += offset
            offset += len(proposal)
            rel_inds.append(rel_ind_i)

        rel_inds = torch.cat(rel_inds, 0)

        subj_pred_map = torch.zeros((obj_num, rel_inds.shape[0])).cuda()
        obj_pred_map = torch.zeros((obj_num, rel_inds.shape[0])).cuda()

        subj_pred_map.scatter_(0, rel_inds[:, 0].contiguous().view(1, -1), 1)
        obj_pred_map.scatter_(0, rel_inds[:, 1].contiguous().view(1, -1), 1)

        obj_obj_map = obj_obj_map.type_as(obj_pred_map)
        pred_pred_map = pred_pred_map.type_as(obj_pred_map)

        rel_inds_0 = rel_inds[:, 0]
        rel_inds_1 = rel_inds[:, 1]

        mask = (rel_inds_0.view(-1, 1) == rel_inds_0.view(1, -1)) | (rel_inds_1.view(-1, 1) == rel_inds_1.view(1, -1)) | (rel_inds_0.view(-1, 1) == rel_inds_1.view(1, -1)) | (rel_inds_1.view(-1, 1) == rel_inds_0.view(1, -1))

        pred_pred_map[mask] = 1
        pred_pred_map = pred_pred_map.triu() + pred_pred_map.triu(1).t()
        pred_pred_map.fill_diagonal_(0)

        return rel_inds, obj_obj_map, subj_pred_map, obj_pred_map, pred_pred_map

    def cluster_features(self,features, n_clusters):
        # 
        features_np = features.clone().detach().cpu().numpy()

        # 
        kmeans = KMeans(n_clusters=n_clusters, n_init=10,random_state=0)

        # 
        cluster_indices = kmeans.fit_predict(features_np)

        # 
        centers = torch.from_numpy(kmeans.cluster_centers_)

        #      
        subclusters = [[] for _ in range(n_clusters)]

        # 
        for i, cluster_index in enumerate(cluster_indices):
            subclusters[cluster_index].append(i+1)

        return centers.cuda(), subclusters
    
    def forward(self, proposals, rel_pair_idxs, rel_labels, rel_binarys, roi_features, union_features, logger=None ):

        add_losses = {}


        union_main, corridor_feat, fusion_mode, corridor_weight = _split_corridor_bundle(union_features)
        pairwise_union = union_main
        if corridor_feat is not None and not self.rpcm_use_predictor_corridor:
            pairwise_union = union_main + float(corridor_weight) * corridor_feat
            corridor_feat = None
            fusion_mode = "add"
        elif corridor_feat is not None:
            # Keep RPCM's visual union branch clean; let corridor enter via the
            # dedicated semantic path below.
            pairwise_union = union_main

        augment_obj_feat, rel_feats = self.pairwise_feature_extractor(
        roi_features,
        pairwise_union,
        proposals,
        rel_pair_idxs
        )

        proposal_pairs= copy.deepcopy(rel_pair_idxs)

        rel_inds, obj_obj_map, subj_pred_map, obj_pred_map, pred_pred_map = self._get_map_idxs(proposals, proposal_pairs)  # len(proposal_pairs) 2

        x_obj =  augment_obj_feat
        x_pred =  rel_feats
        obj_feats = [x_obj]
        pred_feats = [x_pred]


        for t in range(self.feat_update_step):

            source_obj = self.gcn_collect_feat(obj_feats[t], obj_feats[t], obj_obj_map, 4)

            source_rel_sub = self.gcn_collect_feat(obj_feats[t], pred_feats[t], subj_pred_map, 0)
            source_rel_obj = self.gcn_collect_feat(obj_feats[t], pred_feats[t], obj_pred_map, 1)
            source2obj_all = (source_obj + source_rel_sub + source_rel_obj) / 3

            obj_feats.append(self.gcn_update_feat(obj_feats[t], source2obj_all, 0))
            #update predicate logits


            source_sub_rel = self.gcn_collect_feat(pred_feats[t], obj_feats[t], subj_pred_map.t(), 2)
            source_obj_rel = self.gcn_collect_feat(pred_feats[t], obj_feats[t], obj_pred_map.t(), 3)
            source_rel_rel = self.gcn_collect_feat(pred_feats[t], pred_feats[t], pred_pred_map, 5)
            source2rel_all = (source_sub_rel + source_obj_rel + source_rel_rel) / 3
            pred_feats.append(self.gcn_update_feat(pred_feats[t], source2rel_all, 1))



        roi_features = obj_feats[-1]
        union_features = pred_feats[-1]
        gmem_obj = None
        # =========================================================
        # [A] Object-side Global Memory Injection (IMP-style obj_gate)
        # roi_features: (N_obj, obj_dim)

        has_gm = bool(proposals and proposals[0].has_field("global_memory"))
        strict_fallback_gm_bypass = (
            self.rpcm_strict_disable_gm_on_fallback
            and self._proposal_field_any_true(proposals, "is_fallback_branch")
        )
        relation_prior_disabled = (
            self.rpcm_disable_rel_side_gm or strict_fallback_gm_bypass
        )
        global_memory_disabled = bool(
            getattr(self.cfg.MODEL.ROI_RELATION_HEAD, "DISABLE_GLOBAL_MEMORY", False)
        )
        disable_gm_cfg = (
            bool(getattr(self.cfg.MODEL.ROI_RELATION_HEAD, "DISABLE_GLOBAL_MEMORY", False))
            or self.rpcm_disable_obj_side_gm
            or strict_fallback_gm_bypass
        )
        if (not disable_gm_cfg) and proposals and proposals[0].has_field("global_memory"):

            gmem_raw = cat([p.get_field("global_memory") for p in proposals], dim=0).to(roi_features.device)
            gmem_obj = self.global_mem_obj_proj(gmem_raw)

            o_gate = self.obj_mem_gate(torch.cat([roi_features, gmem_obj], dim=-1))
            roi_features = o_gate * roi_features + (1.0 - o_gate) * gmem_obj

        
        
        
        # refine object labels
        entity_dists, entity_preds, obj_labels = self.refine_obj_labels(roi_features, proposals)
        ##### 

        entity_rep = self.post_emb(roi_features)
        entity_rep = entity_rep.view(entity_rep.size(0), 2, self.mlp_dim)

        sub_rep = entity_rep[:, 1].contiguous().view(-1, self.mlp_dim)
        obj_rep = entity_rep[:, 0].contiguous().view(-1, self.mlp_dim)

        entity_embeds = self.obj_embed(entity_preds) # obtaining the word embedding of entities with GloVe 

        num_rels = [r.shape[0] for r in rel_pair_idxs]
        num_objs = [len(b) for b in proposals]
        assert len(num_rels) == len(num_objs)
        # =========================================================
        # [B] Prepare memory semantic features per image for relation prior
        # =========================================================
        relation_memory_available = (
            not relation_prior_disabled
            and not global_memory_disabled
            and has_gm
        )
        if relation_memory_available:
            gmem_raw_all = cat([p.get_field("global_memory") for p in proposals], dim=0).to(roi_features.device)
            gmem_sem_all = self.global_mem_sem_proj(gmem_raw_all)
        else:
            gmem_sem_all = torch.zeros((sum(num_objs), self.mlp_dim), device=roi_features.device)

        gmem_sem_splits = gmem_sem_all.split(num_objs, dim=0)


        sub_reps = sub_rep.split(num_objs, dim=0)
        obj_reps = obj_rep.split(num_objs, dim=0)
        entity_preds = entity_preds.split(num_objs, dim=0)
        entity_embeds = entity_embeds.split(num_objs, dim=0)
        fusion_so = []
        pair_preds = []
        rel_priors = []   # <--- NEW

        for pair_idx, sub_rep, obj_rep, entity_pred, entity_embed, gmem_sem, proposal in zip(
                rel_pair_idxs, sub_reps, obj_reps, entity_preds, entity_embeds, gmem_sem_splits, proposals):

            s_embed = self.W_sub(entity_embed[pair_idx[:, 0]])
            o_embed = self.W_obj(entity_embed[pair_idx[:, 1]])

            sem_sub = self.vis2sem(sub_rep[pair_idx[:, 0]])
            sem_obj = self.vis2sem(obj_rep[pair_idx[:, 1]])

            gate_sem_sub = torch.sigmoid(self.gate_sub(cat((s_embed, sem_sub), dim=-1)))
            gate_sem_obj = torch.sigmoid(self.gate_obj(cat((o_embed, sem_obj), dim=-1)))

            sub = s_embed + sem_sub * gate_sem_sub
            obj = o_embed + sem_obj * gate_sem_obj

            sub = self.norm_sub(self.dropout_sub(torch.relu(self.linear_sub(sub))) + sub)
            obj = self.norm_obj(self.dropout_obj(torch.relu(self.linear_obj(obj))) + obj)

            fusion_so.append(fusion_func(sub, obj))
            pair_preds.append(torch.stack((entity_pred[pair_idx[:, 0]], entity_pred[pair_idx[:, 1]]), dim=1))

            # =========================================================
            # [C] Relation prior from global memory (IMP-style)
            # rel_prior: (N_rel_img, mlp_dim)
            # =========================================================
            if relation_prior_disabled:
                rel_prior = sem_sub.new_zeros((pair_idx.size(0), self.mlp_dim))
            else:
                mem_sub = gmem_sem[pair_idx[:, 0]]
                mem_obj = gmem_sem[pair_idx[:, 1]]
                rel_prior = self.rel_prior_proj(torch.cat([mem_sub, mem_obj], dim=-1))
            rel_priors.append(rel_prior)

        # fusion_so = []
        # pair_preds = []
        #
        # for pair_idx, sub_rep, obj_rep, entity_pred, entity_embed, proposal in zip(rel_pair_idxs, sub_reps, obj_reps, entity_preds, entity_embeds, proposals):
        #
        #     s_embed = self.W_sub(entity_embed[pair_idx[:, 0]])  #  Ws x ts
        #     o_embed = self.W_obj(entity_embed[pair_idx[:, 1]])  #  Wo x to
        #
        #     sem_sub = self.vis2sem(sub_rep[pair_idx[:, 0]])  # h(xs)
        #     sem_obj = self.vis2sem(obj_rep[pair_idx[:, 1]])  # h(xo)
        #
        #     gate_sem_sub = torch.sigmoid(self.gate_sub(cat((s_embed, sem_sub), dim=-1)))  # gs
        #     gate_sem_obj = torch.sigmoid(self.gate_obj(cat((o_embed, sem_obj), dim=-1)))  # go
        #


        #
        #     ##### for the model convergence
        #     sub = self.norm_sub(self.dropout_sub(torch.relu(self.linear_sub(sub))) + sub)
        #     obj = self.norm_obj(self.dropout_obj(torch.relu(self.linear_obj(obj))) + obj)
        #     #####
        #
        #     fusion_so.append(fusion_func(sub, obj)) # F(s, o)
        #     pair_preds.append(torch.stack((entity_pred[pair_idx[:, 0]], entity_pred[pair_idx[:, 1]]), dim=1))

        fusion_so = cat(fusion_so, dim=0)  
        pair_pred = cat(pair_preds, dim=0) 
        ###############################
        sem_pred = self.vis2sem(self.down_samp(union_features))
        sem_corr = None
        if corridor_feat is not None and self.rpcm_use_predictor_corridor:
            sem_corr = self.vis2sem(self.down_samp(corridor_feat))
            if not self.rpcm_semantic_post_prior:
                sem_pred = _semantic_gate_fuse(
                    sem_pred,
                    sem_corr,
                    fusion_so=fusion_so,
                    fusion_mode=fusion_mode,
                    weight=corridor_weight,
                    gate_layer=getattr(self, "gate_corridor_pred", None),
                )
        sem_pred_before_rel_prior = sem_pred
        # =========================================================
        # [D] Relation-side gating: local union semantic vs memory prior
        # =========================================================
        rel_prior_all = cat(rel_priors, dim=0)
        if relation_prior_disabled:
            sem_pred = sem_pred_before_rel_prior
            r_gate = None
        else:
            r_gate = self.rel_mem_gate(torch.cat([sem_pred, rel_prior_all], dim=-1))
            sem_pred = r_gate * sem_pred + (1.0 - r_gate) * rel_prior_all
        if sem_corr is not None and self.rpcm_semantic_post_prior:
            sem_pred = _semantic_gate_fuse(
                sem_pred,
                sem_corr,
                fusion_so=fusion_so,
                fusion_mode=fusion_mode,
                weight=corridor_weight,
                gate_layer=getattr(self, "gate_corridor_pred", None),
            )
        gate_sem_pred = torch.sigmoid(self.gate_pred(cat((fusion_so, sem_pred), dim=-1)))
        rel_rep1 = fusion_so - sem_pred * gate_sem_pred

        
        predicate_proto = self.W_pred(self.rel_embed.weight)

               
        predicate_proto1 = predicate_proto
        predicate_proto_np = predicate_proto.detach().cpu().numpy()
        background_class = predicate_proto_np[0]
        other_classes = predicate_proto_np[1:]

        kmeans = KMeans(n_clusters= self.Par-1, n_init=10, random_state=0).fit(other_classes)
        labels = kmeans.labels_

        new_predicates = np.vstack((background_class, kmeans.cluster_centers_))
        predicate_proto2 = torch.Tensor(new_predicates).cuda()
        rel_rep1 = self.norm_rel_rep(self.dropout_rel_rep(torch.relu(self.linear_rel_rep(rel_rep1))) + rel_rep1)
        rel_rep1 = self.project_head(self.dropout_rel(torch.relu(rel_rep1)))   
   
        predicate_proto1 = self.project_head(self.dropout_pred(torch.relu(predicate_proto1)))
        predicate_proto2 = self.project_head(self.dropout_pred(torch.relu(predicate_proto2)))

        rel_rep_norm1 = rel_rep1 / rel_rep1.norm(dim=1, keepdim=True)  # r_norm
        predicate_proto_norm1 = predicate_proto1 / predicate_proto1.norm(dim=1, keepdim=True)  # c_norm
        predicate_proto_norm2 = predicate_proto2 / predicate_proto2.norm(dim=1, keepdim=True)
        rel_dists = rel_rep_norm1 @ predicate_proto_norm1.t() * self.logit_scale.exp()
        rel_dists = _maybe_apply_posthoc_logit_adjustment(self, rel_dists)
        ### (Prototype-based Learning  ---- cosine similarity) & (Relation Prediction)

        # the rel_dists will be used to calculate the Le_sim with the ce_loss
        entity_dists = entity_dists.split(num_objs, dim=0)
        
        
        if self.training :


            target_rpredicate_proto_norm1 = predicate_proto_norm1.clone().detach()
            target_rpredicate_proto_norm2 = predicate_proto_norm2.clone().detach()

            simil_mat1 = predicate_proto_norm1 @ target_rpredicate_proto_norm1.t()  
            simil_mat2 = predicate_proto_norm2 @ target_rpredicate_proto_norm2.t() # Semantic Matrix S = C_norm @ C_norm.T


            l21_1 = torch.norm(torch.norm(simil_mat1, p=2, dim=1), p=1) / (59*59)   

            l21_2 = torch.norm(torch.norm(simil_mat2, p=2, dim=1), p=1) / ( self.Par * self.Par ) 
            
            add_losses.update({"l21_1_loss": l21_1})  # Le_sim = ||S||_{2,1}
            add_losses.update({"l21_2_loss": l21_2})


            ### end
            
            ### Prototype Regularization  ---- Euclidean distance 51 --31 1124
            gamma2 = 7.0
            predicate_proto_a1 = predicate_proto1.unsqueeze(dim=1).expand(-1, 59, -1) 
            predicate_proto_b1 = predicate_proto1.detach().unsqueeze(dim=0).expand(59, -1, -1)
            predicate_proto_a2 = predicate_proto2.unsqueeze(dim=1).expand(-1, self.Par, -1) 
            predicate_proto_b2 = predicate_proto2.detach().unsqueeze(dim=0).expand( self.Par , -1, -1)
            proto_dis_mat1 = (predicate_proto_a1 - predicate_proto_b1).norm(dim=2) ** 2# Distance Matrix D, dij = ||ci - cj||_2^2
            proto_dis_mat2 = (predicate_proto_a2 - predicate_proto_b2).norm(dim=2) ** 2  
            
            sorted_proto_dis_mat1, _ = torch.sort(proto_dis_mat1, dim=1)
            sorted_proto_dis_mat2, _ = torch.sort(proto_dis_mat2, dim=1)
            topK_proto_dis1 = sorted_proto_dis_mat1[:, :2].sum(dim=1) / 1   # obtain d-, where k2 = 1
            topK_proto_dis2 = sorted_proto_dis_mat2[:, :2].sum(dim=1) / 1
            dist_loss_1 = torch.max(torch.zeros(59).cuda(), -topK_proto_dis1 + gamma2).mean() # Lr_euc = max(0, -(d-) + gamma2)
            dist_loss_2 = torch.max(torch.zeros( self.Par ).cuda(), -topK_proto_dis2 + gamma2).mean()
            add_losses.update({"dist_loss2_1": dist_loss_1})
            add_losses.update({"dist_loss2_2": dist_loss_2})
            ### end
            
            ###  Prototype-based Learning  ---- Euclidean distance
            rel_labels = cat(rel_labels, dim=0)
            gamma1 = 1.0
            rel_rep_expand = rel_rep1.unsqueeze(dim=1).expand(-1, 59, -1)  # r
            predicate_proto_expand = predicate_proto1.unsqueeze(dim=0).expand(rel_labels.size(0), -1, -1)  # ci
            distance_set = (rel_rep_expand - predicate_proto_expand).norm(dim=2) ** 2    # Distance Set G, gi = ||r-ci||_2^2
            mask_neg = torch.ones(rel_labels.size(0), 59).cuda()  
            mask_neg[torch.arange(rel_labels.size(0)), rel_labels] = 0
            distance_set_neg = distance_set * mask_neg
            distance_set_pos = distance_set[torch.arange(rel_labels.size(0)), rel_labels]  # gt i.e., g+;keyi jiezhe posdistance  jisuan density
            sorted_distance_set_neg, _ = torch.sort(distance_set_neg, dim=1)
            #K=max(int(0.1*len(sorted_distance_set_neg)),10)
            topK_sorted_distance_set_neg = sorted_distance_set_neg[:, :11].sum(dim=1) / 10  # obtaining g-, where k1 = 10, 
            #topK_sorted_distance_set_neg = sorted_distance_set_neg[:, :6].sum(dim=1) / 5  # obtaining g-, where k1 = 10, 
            loss_sum = torch.max(torch.zeros(rel_labels.size(0)).cuda(), distance_set_pos - topK_sorted_distance_set_neg + gamma1).mean()
            add_losses.update({"loss_dis": loss_sum})     # Le_euc = max(0, (g+) - (g-) + gamma1)


        rel_dists = rel_dists.split(num_rels, dim=0)
        return entity_dists, rel_dists, add_losses  
                



    def refine_obj_labels(self, roi_features, proposals):
        use_gt_label = self.training or self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL
        obj_labels = cat([proposal.get_field("labels") for proposal in proposals], dim=0) if use_gt_label else None
        
        if  proposals[0].bbox.shape[-1] == 5: 
            pos_embed = self.pos_embed(encode_orientedbox_info(proposals))
        else:    
            pos_embed = self.pos_embed(encode_box_info(proposals))

        # label/logits embedding will be used as input
        if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
            obj_labels = obj_labels.long()
            obj_embed = self.obj_embed1(obj_labels)
        else:
            obj_logits = cat([proposal.get_field("predict_logits") for proposal in proposals], dim=0).detach()
            obj_embed = F.softmax(obj_logits, dim=1) @ self.obj_embed1.weight
            # obj_embed = F.softmax(obj_logits, dim=1) @ self.obj_embed1.weight
        
        if  proposals[0].bbox.shape[-1] == 5: 
            assert proposals[0].mode == 'xywha'
        else:
            assert proposals[0].mode == 'xyxy'
        
        if  proposals[0].bbox.shape[-1] == 5: 
            pos_embed = self.pos_embed(encode_orientedbox_info(proposals))
        else:    
            pos_embed = self.pos_embed(encode_box_info(proposals))
        num_objs = [len(p) for p in proposals]
        obj_pre_rep_for_pred = self.lin_obj_cyx(cat([roi_features, obj_embed, pos_embed], -1))

        if self.mode == 'predcls':
            obj_labels = obj_labels.long()
            obj_preds = obj_labels
            obj_dists = to_onehot(obj_preds, self.num_obj_classes)
        else:
            obj_dists = self.out_obj(obj_pre_rep_for_pred)  # 512 -> 151
            use_decoder_nms = self.mode == 'sgdet' and not self.training ### change
            if use_decoder_nms:
                boxes_per_cls = [proposal.get_field('boxes_per_cls') for proposal in proposals]
                obj_preds = self.nms_per_cls(obj_dists, boxes_per_cls, num_objs).long()
            else:
                 obj_preds = (obj_dists[:, 1:].max(1)[1] + 1).long()
        
        return obj_dists, obj_preds, obj_labels

    def nms_per_cls(self, obj_dists, boxes_per_cls, num_objs):
        obj_dists = obj_dists.split(num_objs, dim=0)
        obj_preds = []
        for i in range(len(num_objs)):
            if ("HBB" in self.type) or ("CV" in self.type) :
               is_overlap = nms_overlaps(boxes_per_cls[i]).cpu().numpy() >= self.nms_thresh # (#box, #box, #class)
            else:
               is_overlap = nms_overlaps_rotated(boxes_per_cls[i]).cpu().numpy() >= self.nms_thresh # (#box, #box, #class)
            out_dists_sampled = F.softmax(obj_dists[i], -1).cpu().numpy()
            out_dists_sampled[:, 0] = -1

            out_label = obj_dists[i].new(num_objs[i]).fill_(0)

            for i in range(num_objs[i]):
                box_ind, cls_ind = np.unravel_index(out_dists_sampled.argmax(), out_dists_sampled.shape)
                out_label[int(box_ind)] = int(cls_ind)
                out_dists_sampled[is_overlap[box_ind,:,cls_ind], cls_ind] = 0.0
                out_dists_sampled[box_ind] = -1.0 # This way we won't re-sample

            obj_preds.append(out_label.long())
        obj_preds = torch.cat(obj_preds, dim=0)
        return obj_preds


    
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)  
        return x
    
    
def fusion_func(x, y):
    return F.relu(x + y) - (x - y) ** 2


def _get_corridor_cfg(config):
    mv_cfg = getattr(getattr(getattr(config, "MODEL", object()), "ROI_RELATION_HEAD", object()), "MULTI_VIEW", object())
    corr_cfg = getattr(mv_cfg, "CORRIDOR", object())
    return mv_cfg, corr_cfg


def _split_corridor_bundle(union_features):
    if isinstance(union_features, dict) and union_features.get("type") == "corridor_bundle":
        return (
            union_features.get("main"),
            union_features.get("corridor"),
            str(union_features.get("fusion_mode", "add")).lower(),
            float(union_features.get("weight", 1.0)),
        )
    return union_features, None, "add", 1.0


def _get_corridor_bundle_field(union_features, field_name, default=None):
    if isinstance(union_features, dict) and union_features.get("type") == "corridor_bundle":
        return union_features.get(field_name, default)
    return default


def _maybe_updim(feature, need_up_dim=False, up_dim_layer=None):
    if feature is None:
        return None
    if need_up_dim and up_dim_layer is not None:
        return up_dim_layer(feature)
    return feature


def _edge_gate_fuse(main_feat, corridor_feat, fusion_mode="add", weight=1.0, gate=None):
    if main_feat is None or corridor_feat is None:
        return main_feat
    if fusion_mode == "gated" and gate is not None:
        return main_feat + float(weight) * gate * corridor_feat
    return main_feat + float(weight) * corridor_feat


def _semantic_gate_fuse(main_sem, corridor_sem, fusion_so=None, fusion_mode="add", weight=1.0, gate_layer=None):
    if main_sem is None or corridor_sem is None:
        return main_sem
    gate = None
    if (
        fusion_mode == "gated"
        and gate_layer is not None
        and fusion_so is not None
    ):
        gate = torch.sigmoid(gate_layer(cat((fusion_so, main_sem, corridor_sem), dim=-1)))
    return _edge_gate_fuse(main_sem, corridor_sem, fusion_mode, weight, gate)




@registry.ROI_RELATION_PREDICTOR.register("PrototypeEmbeddingNetwork")
class PrototypeEmbeddingNetwork(nn.Module):
    def __init__(self, config, in_channels):
        super(PrototypeEmbeddingNetwork, self).__init__()

        self.num_obj_cls = config.MODEL.ROI_BOX_HEAD.NUM_CLASSES
        self.num_att_cls = config.MODEL.ROI_ATTRIBUTE_HEAD.NUM_ATTRIBUTES
        self.num_rel_cls = config.MODEL.ROI_RELATION_HEAD.NUM_CLASSES
        self.cfg = config

        assert in_channels is not None
        self.in_channels = in_channels
        self.obj_dim = in_channels # --0206
        
       
        self.use_vision = config.MODEL.ROI_RELATION_HEAD.PREDICT_USE_VISION
        from maskrcnn_benchmark.data import get_dataset_statistics
        statistics = get_dataset_statistics(config)
        _init_posthoc_logit_adjust_state(self, config, statistics, self.num_rel_cls)

        obj_classes, rel_classes, att_classes = statistics['obj_classes'], statistics['rel_classes'], statistics[
            'att_classes']
        assert self.num_obj_cls == len(obj_classes)
        # assert self.num_att_cls == len(att_classes)
        assert self.num_rel_cls == len(rel_classes)
        self.obj_classes = obj_classes
        self.rel_classes = rel_classes
        self.num_obj_classes = len(obj_classes)
        
        self.hidden_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_HIDDEN_DIM 
        self.pooling_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_POOLING_DIM

         #change for RS
       # self.mlp_dim = 2048 # config.MODEL.ROI_RELATION_HEAD.PENET_MLP_DIM
        self.mlp_dim = 2048

    

        ## change for RS
        # self.post_emb = nn.Linear(1024, self.mlp_dim * 2)  
        self.post_emb = nn.Linear(self.obj_dim, self.mlp_dim * 2)  

        self.embed_dim = 300 # config.MODEL.ROI_RELATION_HEAD.PENET_EMBED_DIM
        dropout_p = 0.2 # config.MODEL.ROI_RELATION_HEAD.PENET_DROPOUT
        
        
        obj_embed_vecs = obj_edge_vectors(obj_classes, wv_dir=self.cfg.GLOVE_DIR, wv_dim=self.embed_dim)  # load Glove for objects
        rel_embed_vecs = rel_vectors(rel_classes, wv_dir=config.GLOVE_DIR, wv_dim=self.embed_dim)   # load Glove for predicates
        self.obj_embed = nn.Embedding(self.num_obj_cls, self.embed_dim)
        self.rel_embed = nn.Embedding(self.num_rel_cls, self.embed_dim)
        with torch.no_grad():
            self.obj_embed.weight.copy_(obj_embed_vecs, non_blocking=True)
            self.rel_embed.weight.copy_(rel_embed_vecs, non_blocking=True)
       
        self.W_sub = MLP(self.embed_dim, self.mlp_dim // 2, self.mlp_dim, 2)
        self.W_obj = MLP(self.embed_dim, self.mlp_dim // 2, self.mlp_dim, 2)
        self.W_pred = MLP(self.embed_dim, self.mlp_dim // 2, self.mlp_dim, 2)

        self.gate_sub = nn.Linear(self.mlp_dim*2, self.mlp_dim)  
        self.gate_obj = nn.Linear(self.mlp_dim*2, self.mlp_dim)
        self.gate_pred = nn.Linear(self.mlp_dim*2, self.mlp_dim)
        _, corr_cfg = _get_corridor_cfg(config)
        penet_cfg = getattr(config.MODEL.ROI_RELATION_HEAD, "PENET", object())
        # PE-Net 0630 final path: current_orc_gate_pairgmgate.
        # Keep parameter tensors and tensor shapes stable, but freeze the internal
        # behavior to the retained submission path so old PE-Net ablations no longer
        # change runtime semantics.
        self.penet_final_variant = "current_orc_gate_pairgmgate"
        self.penet_corridor_enable = True
        self.penet_corridor_fuse_stage = "none"
        self.penet_corridor_fusion = "scalar"
        self.penet_bundle_fusion_mode = str(getattr(corr_cfg, "FUSION_MODE", "add")).lower()
        penet_alpha_init = float(getattr(penet_cfg, "CORRIDOR_ALPHA_INIT", 0.10))
        penet_alpha_init = min(max(penet_alpha_init, 1e-4), 1.0 - 1e-4)
        self.penet_corridor_alpha = nn.Parameter(
            torch.tensor(math.log(penet_alpha_init / (1.0 - penet_alpha_init)), dtype=torch.float32)
        )
        self.penet_corridor_gate_controller_enable = True
        gate_controller_alpha_init = float(
            getattr(penet_cfg, "CORRIDOR_GATE_CONTROLLER_ALPHA_INIT", 0.10)
        )
        gate_controller_alpha_init = min(max(gate_controller_alpha_init, 1e-4), 1.0 - 1e-4)
        self.penet_corridor_gate_controller_alpha = nn.Parameter(
            torch.tensor(math.log(gate_controller_alpha_init / (1.0 - gate_controller_alpha_init)), dtype=torch.float32)
        )
        self.penet_corridor_rel_residual_enable = False
        rel_residual_alpha_init = float(
            getattr(penet_cfg, "CORRIDOR_REL_RESIDUAL_ALPHA_INIT", 0.05)
        )
        rel_residual_alpha_init = min(max(rel_residual_alpha_init, 1e-4), 1.0 - 1.0e-4)
        self.penet_corridor_rel_residual_alpha = nn.Parameter(
            torch.tensor(math.log(rel_residual_alpha_init / (1.0 - rel_residual_alpha_init)), dtype=torch.float32)
        )
        self.penet_corridor_use_bundle_pair_alpha = False
        self.penet_gm_core_style = "rpcm_dual_side"
        self.penet_use_object_global_position = False
        self.penet_use_object_global_memory = False
        self.penet_use_relation_global_memory_prior = False
        self.penet_gm_pair_gate_enable = True
        gm_pair_gate_alpha_init = float(
            getattr(penet_cfg, "GM_PAIR_GATE_ALPHA_INIT", 0.10)
        )
        gm_pair_gate_alpha_init = min(max(gm_pair_gate_alpha_init, 1e-4), 1.0 - 1e-4)
        self.penet_gm_pair_gate_alpha = nn.Parameter(
            torch.tensor(math.log(gm_pair_gate_alpha_init / (1.0 - gm_pair_gate_alpha_init)), dtype=torch.float32)
        )
        self.penet_gm_pair_gate_disable_on_fallback = True
        self.penet_gm_object_use_corridor_pair_alpha = False
        self.penet_gm_pair_gate_use_corridor_pair_alpha = False
        self.penet_gm_corridor_pair_alpha_floor = 0.0
        self.penet_gm_corridor_pair_alpha_threshold = 0.0
        self.penet_relation_global_memory_post_corridor = True
        penet_needs_gate = (
            self.penet_corridor_enable
            and (
                self.penet_corridor_fusion == "gated"
                or (
                    self.penet_corridor_fusion == "match"
                    and self.penet_bundle_fusion_mode == "gated"
                )
            )
        )
        if penet_needs_gate:
            self.gate_corridor_pred = nn.Linear(self.mlp_dim * 3, self.mlp_dim)
            layer_init(self.gate_corridor_pred, xavier=True)
        if self.penet_corridor_gate_controller_enable:
            self.penet_corridor_gate_proj = nn.Linear(self.mlp_dim, self.mlp_dim)
            self.gate_corridor_controller = nn.Linear(self.mlp_dim * 3, self.mlp_dim)
            layer_init(self.penet_corridor_gate_proj, xavier=True)
            layer_init(self.gate_corridor_controller, xavier=True)
        if self.penet_corridor_rel_residual_enable:
            self.penet_corridor_rel_proj = nn.Linear(self.mlp_dim, self.mlp_dim)
            self.gate_corridor_rel = nn.Linear(self.mlp_dim * 3, self.mlp_dim)
            layer_init(self.penet_corridor_rel_proj, xavier=True)
            layer_init(self.gate_corridor_rel, xavier=True)
        if self.penet_gm_pair_gate_enable:
            self.penet_pair_gm_anchor_proj = nn.Linear(self.mlp_dim * 2, self.mlp_dim)
            self.gate_pair_gm_controller = nn.Linear(self.mlp_dim * 3, self.mlp_dim)
            layer_init(self.penet_pair_gm_anchor_proj, xavier=True)
            layer_init(self.gate_pair_gm_controller, xavier=True)

        ### for RS change 
        # self.vis2sem = nn.Sequential(*[
        #     nn.Linear(512, 512*2), nn.ReLU(True),
        #     nn.Dropout(dropout_p), nn.Linear(512*2, 512)
        # ])
        

        self.vis2sem = nn.Sequential(*[
            nn.Linear(self.mlp_dim, self.mlp_dim*2), nn.ReLU(True),
            nn.Dropout(dropout_p), nn.Linear(self.mlp_dim*2, self.mlp_dim)
        ])

        self.project_head = MLP(self.mlp_dim, self.mlp_dim, self.mlp_dim*2, 2)

        self.linear_sub = nn.Linear(self.mlp_dim, self.mlp_dim)
        self.linear_obj = nn.Linear(self.mlp_dim, self.mlp_dim)
        self.linear_pred = nn.Linear(self.mlp_dim, self.mlp_dim)
        self.linear_rel_rep = nn.Linear(self.mlp_dim, self.mlp_dim)
        
        self.norm_sub = nn.LayerNorm(self.mlp_dim)
        self.norm_obj = nn.LayerNorm(self.mlp_dim)
        self.norm_rel_rep = nn.LayerNorm(self.mlp_dim)

        self.dropout_sub = nn.Dropout(dropout_p)
        self.dropout_obj = nn.Dropout(dropout_p)
        self.dropout_rel_rep = nn.Dropout(dropout_p)
        
        self.dropout_rel = nn.Dropout(dropout_p)
        self.dropout_pred = nn.Dropout(dropout_p)
       
        # self.down_samp = MLP(self.pooling_dim, self.mlp_dim, self.mlp_dim, 2) ### for RS change 

        ## now 1024 512 512
        # self.down_samp = MLP(1024, 2048, 2048, 2)
        self.down_samp = MLP(self.pooling_dim, self.mlp_dim, self.mlp_dim, 2)

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        # refine object labels
        self.pos_embed = nn.Sequential(
            nn.Linear(9, 32),
            nn.BatchNorm1d(32, momentum=0.001),
            nn.Linear(32, 128),
            nn.ReLU(inplace=True),
        )

        # ===== Global Position (GPE): (4 -> mlp_dim) =====
        self.global_pos_fc = nn.Sequential(
            nn.Linear(4, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, self.mlp_dim),
            nn.ReLU(inplace=True)
        )

        # ===== Global Memory: (4096 -> mlp_dim)  +  gate =====

        self.global_mem_input_dim = getattr(self.cfg.MODEL.ROI_RELATION_HEAD, "GLOBAL_MEM_INPUT_DIM", 4096)


        self.global_mem_fc = nn.Sequential(
            nn.Linear(self.global_mem_input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_p),
            nn.Linear(512, self.mlp_dim),
            nn.ReLU(inplace=True),
        )


        self.gate_gmem_sub = nn.Sequential(nn.Linear(self.mlp_dim * 2, self.mlp_dim), nn.Sigmoid())
        self.gate_gmem_obj = nn.Sequential(nn.Linear(self.mlp_dim * 2, self.mlp_dim), nn.Sigmoid())


        self.gate_gmem_rel = nn.Sequential(nn.Linear(self.mlp_dim * 2, self.mlp_dim), nn.Sigmoid())
        self.penet_rel_prior_proj = nn.Sequential(
            nn.Linear(self.mlp_dim * 2, self.mlp_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.mlp_dim, self.mlp_dim),
        )
        self.penet_rel_mem_gate = nn.Sequential(
            nn.Linear(self.mlp_dim * 2, 1),
            nn.Sigmoid(),
        )

        self.obj_embed1 = nn.Embedding(self.num_obj_classes, self.embed_dim)
        with torch.no_grad():
            self.obj_embed1.weight.copy_(obj_embed_vecs, non_blocking=True)
  
        #### change for RS
        # self.obj_dim = in_channels
        self.obj_dim = in_channels
        self.out_obj = make_fc(self.hidden_dim, self.num_obj_classes) 
        self.lin_obj_cyx = make_fc(self.obj_dim + self.embed_dim + 128, self.hidden_dim)

        if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX:
            if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
                self.mode = 'predcls'
            else:
                self.mode = 'sgcls'
        else:
            self.mode = 'sgdet'
        
        self.nms_thresh = self.cfg.TEST.RELATION.LATER_NMS_PREDICTION_THRES

        self.par = 16

        self.allids = [x for x  in range(31)]

        self.type = self.cfg.Type

        self.wei = torch.FloatTensor([0.0003046222352368687, 0.007538628316553855, 0.22779721097623237, 0.008090328589242385, 0.004788360528431013, 0.008722856092222073, 0.009663001582475697, 0.11807846471412811, 0.01053165478265624, 0.018837946971245106, 0.04492701436365913, 0.006997075904319194, 0.0029003808471346655, 0.11502677471433329, 0.08842945608466789, 0.14367903563700554, 0.03163535734172965, 0.07318067598175781, 0.020896024488812486, 0.01328348283360746, 1.1510235842780039, 0.005824025923631396, 0.006198435020185267, 0.0022211519655884627, 0.0398630798984748, 0.25074527902371646, 0.25695832630312915, 0.005851050831113645, 0.8514817501713848, 0.029902235188948762, 0.05010990030250687, 0.035066604728872096, 0.24676761385401302, 0.00494885069738179, 0.03184406373426899, 0.08436249561260968, 0.05130229636277002, 0.014897093799680218, 0.012932486102513501, 1.0189563906393357, 0.07431357098312755, 31.073676505191273, 0.8178766414667756, 0.6984337647517445, 0.8514817501713848, 0.3062954318832857, 0.18133908379043306, 0.07793344731709655, 0.19497068431463968, 5.179073011596186, 0.06002435587003362, 0.017017640297374723, 0.08268500559325792, 1.5936663771966852, 1.8280066796961938, 0.23555783028442892, 0.09035130597518326, 1.1727381363507927, 10.357993709846525]).cuda()


    # def cluster_features(self, features, n_clusters):

    #     features_np = features.clone().detach().cpu().numpy()


    #     kmeans = KMeans(n_clusters=n_clusters, random_state=0)


    #     kmeans.fit(features_np)


    #     centers = torch.from_numpy(kmeans.cluster_centers_).cuda()

    #     return centers

    def cluster_features(self,features, n_clusters):

        features_np = features.clone().detach().cpu().numpy()


        kmeans = KMeans(n_clusters=n_clusters, n_init=10,random_state=0)


        cluster_indices = kmeans.fit_predict(features_np)


        centers = torch.from_numpy(kmeans.cluster_centers_)


        subclusters = [[] for _ in range(n_clusters)]


        for i, cluster_index in enumerate(cluster_indices):
            subclusters[cluster_index].append(i+1)

        return centers.cuda(), subclusters

    # def cluster_and_min(self,tensor):

    #     result = torch.zeros(tensor.shape[0])
        

    #     for i in range(tensor.shape[0]):

    #         row = tensor[i, :].clone().detach().cpu().numpy()
    #         row = row[row != 0].reshape(-1, 1)
                        

    #         kmeans = KMeans(n_clusters=2, random_state=0,n_init=10).fit(row)
            

    #         cluster_averages = [np.mean(row[kmeans.labels_ == j]) for j in range(2)]
            

    #         min_average = min(cluster_averages)
            

    #         result[i] = torch.tensor(min_average)
        
    #     return result.cuda()



    # def cluster_and_min(self,tensor):

    #     result = torch.zeros(tensor.shape[0])

    #     def process_row(i):

    #         row = tensor[i, :].clone().detach().cpu().numpy()
    #         row = row[row != 0].reshape(-1, 1)
                        

    #         kmeans = MiniBatchKMeans(n_clusters=2, random_state=0).fit(row)
            

    #         cluster_averages = [np.mean(row[kmeans.labels_ == j]) for j in range(2)]
            

    #         min_average = min(cluster_averages)
            
    #         return min_average


    #     result[:] = torch.tensor(Parallel(n_jobs=-1)(delayed(process_row)(i) for i in range(tensor.shape[0])))

    #     return result.cuda()


    def build_dict(self,lists):
        dict_ = {}
        for i, sublist in enumerate(lists):
            for item in sublist:
                dict_[item] = i
        return dict_

    def _resolve_penet_corridor_fusion(self, fusion_mode):
        mode = self.penet_corridor_fusion
        if mode == "match":
            # PE-Net is sensitive to raw visual addition because corridor enters
            # the subtractive predicate branch. Use a bounded scalar residual for
            # add-mode bundles, and a learned gate for gated bundles.
            mode = "gated" if str(fusion_mode).lower() == "gated" else "scalar"
        return mode if mode in {"add", "scalar", "gated"} else "scalar"

    def _fuse_penet_corridor_feature(
        self,
        main_feat,
        corridor_feat,
        fusion_so,
        fusion_mode,
        weight=1.0,
        pair_alpha=None,
    ):
        if (
            corridor_feat is None
            or not self.penet_corridor_enable
            or self.penet_corridor_fuse_stage in {"none", "off", "disable", "disabled"}
        ):
            return main_feat

        scaled_corridor = corridor_feat
        if self.penet_corridor_use_bundle_pair_alpha and pair_alpha is not None:
            if not torch.is_tensor(pair_alpha):
                pair_alpha = torch.as_tensor(pair_alpha, device=main_feat.device, dtype=main_feat.dtype)
            else:
                pair_alpha = pair_alpha.to(device=main_feat.device, dtype=main_feat.dtype)
            if pair_alpha.dim() == 1:
                pair_alpha = pair_alpha.unsqueeze(1)
            scaled_corridor = scaled_corridor * pair_alpha

        mode = self._resolve_penet_corridor_fusion(fusion_mode)
        if mode == "add":
            return main_feat + float(weight) * scaled_corridor

        alpha = torch.sigmoid(self.penet_corridor_alpha).to(device=main_feat.device, dtype=main_feat.dtype)
        if mode == "gated" and hasattr(self, "gate_corridor_pred") and fusion_so is not None:
            gate = torch.sigmoid(self.gate_corridor_pred(cat((fusion_so, main_feat, scaled_corridor), dim=-1)))
            return main_feat + float(weight) * alpha * gate * scaled_corridor
        return main_feat + float(weight) * alpha * scaled_corridor

    def _scale_penet_corridor_feature(self, main_feat, corridor_feat, pair_alpha=None):
        if corridor_feat is None:
            return None

        scaled_corridor = corridor_feat
        if self.penet_corridor_use_bundle_pair_alpha and pair_alpha is not None:
            if not torch.is_tensor(pair_alpha):
                pair_alpha = torch.as_tensor(pair_alpha, device=main_feat.device, dtype=main_feat.dtype)
            else:
                pair_alpha = pair_alpha.to(device=main_feat.device, dtype=main_feat.dtype)
            if pair_alpha.dim() == 1:
                pair_alpha = pair_alpha.unsqueeze(1)
            scaled_corridor = scaled_corridor * pair_alpha
        return scaled_corridor

    def _get_penet_gm_pair_scale(self, pair_alpha, ref_tensor, enabled=False):
        if (not enabled) or pair_alpha is None or ref_tensor is None:
            return None

        if not torch.is_tensor(pair_alpha):
            pair_alpha = torch.as_tensor(pair_alpha, device=ref_tensor.device, dtype=ref_tensor.dtype)
        else:
            pair_alpha = pair_alpha.to(device=ref_tensor.device, dtype=ref_tensor.dtype)

        if pair_alpha.dim() == 1:
            pair_alpha = pair_alpha.unsqueeze(1)
        elif pair_alpha.dim() > 2:
            pair_alpha = pair_alpha.view(pair_alpha.size(0), -1)

        if pair_alpha.size(1) != 1:
            pair_alpha = pair_alpha.mean(dim=1, keepdim=True)

        pair_alpha = pair_alpha.clamp(min=0.0, max=1.0)
        threshold = float(self.penet_gm_corridor_pair_alpha_threshold)
        if threshold > 0.0:
            denom = max(1.0 - threshold, 1.0e-6)
            pair_alpha = ((pair_alpha - threshold) / denom).clamp(min=0.0, max=1.0)

        floor = float(self.penet_gm_corridor_pair_alpha_floor)
        if floor > 0.0:
            pair_alpha = floor + (1.0 - floor) * pair_alpha

        return pair_alpha

    def _apply_penet_corridor_gate_controller(
        self,
        gate_logits,
        sem_pred,
        corridor_feat,
        fusion_so,
        weight=1.0,
        pair_alpha=None,
    ):
        if (
            corridor_feat is None
            or not self.penet_corridor_enable
            or not self.penet_corridor_gate_controller_enable
        ):
            return gate_logits

        scaled_corridor = self._scale_penet_corridor_feature(sem_pred, corridor_feat, pair_alpha=pair_alpha)
        controller = torch.tanh(self.penet_corridor_gate_proj(scaled_corridor))
        alpha = torch.sigmoid(self.penet_corridor_gate_controller_alpha).to(
            device=gate_logits.device, dtype=gate_logits.dtype
        )
        gate = torch.sigmoid(
            self.gate_corridor_controller(cat((fusion_so, sem_pred, controller), dim=-1))
        )
        return gate_logits + float(weight) * alpha * gate * controller

    def _apply_penet_corridor_rel_residual(
        self,
        rel_rep,
        corridor_feat,
        fusion_so,
        weight=1.0,
        pair_alpha=None,
    ):
        if (
            corridor_feat is None
            or not self.penet_corridor_enable
            or not self.penet_corridor_rel_residual_enable
        ):
            return rel_rep

        scaled_corridor = self._scale_penet_corridor_feature(rel_rep, corridor_feat, pair_alpha=pair_alpha)
        residual = torch.tanh(self.penet_corridor_rel_proj(scaled_corridor))
        alpha = torch.sigmoid(self.penet_corridor_rel_residual_alpha).to(
            device=rel_rep.device, dtype=rel_rep.dtype
        )
        gate = torch.sigmoid(
            self.gate_corridor_rel(cat((fusion_so, rel_rep, residual), dim=-1))
        )
        return rel_rep + float(weight) * alpha * gate * residual

    # ===== helper: safely fetch + project global fields =====
    def _get_global_pos_emb(self, proposals, ref_feat: torch.Tensor):
        device, dtype = ref_feat.device, ref_feat.dtype
        N = ref_feat.size(0)
        if proposals and proposals[0].has_field("global_norm_bbox"):
            global_pos = cat([p.get_field("global_norm_bbox") for p in proposals], dim=0).to(device=device, dtype=dtype)
        else:
            global_pos = torch.zeros((N, 4), device=device, dtype=dtype)
        return self.global_pos_fc(global_pos)  # (N, mlp_dim)

    def _get_global_mem_emb(self, proposals, ref_feat: torch.Tensor):
        device, dtype = ref_feat.device, ref_feat.dtype
        N = ref_feat.size(0)
        if proposals and proposals[0].has_field("global_memory"):
            gmem = cat([p.get_field("global_memory") for p in proposals], dim=0).to(device=device, dtype=dtype)
            # validity mask (prefer explicit field; fallback to non-zero rows)
            if proposals[0].has_field("global_memory_valid"):
                gmem_valid = cat([p.get_field("global_memory_valid") for p in proposals], dim=0).to(device=device)
                gmem_valid = gmem_valid.view(-1).bool()
            else:
                gmem_valid = (gmem.abs().sum(dim=1) > 0)

            # sanity
            if gmem.dim() != 2 or gmem.size(1) != self.global_mem_input_dim:

                print(f"[WARN] global_memory shape={tuple(gmem.shape)} expected (*,{self.global_mem_input_dim})")
            gmem_emb = self.global_mem_fc(gmem)  # (N, mlp_dim)
            # mask invalid rows to avoid bias-only "constant injection"
            if gmem_valid.numel() == gmem_emb.size(0):
                gmem_emb = gmem_emb * gmem_valid.to(dtype=dtype).unsqueeze(1)
            else:
                print(
                    f"[WARN] global_memory_valid shape={tuple(gmem_valid.shape)} mismatched with gmem_emb={tuple(gmem_emb.shape)}"
                )
            return gmem_emb
        else:
            return torch.zeros((N, self.mlp_dim), device=device, dtype=dtype)

    @staticmethod
    def _proposal_field_any_true(proposals, field_name):
        if not proposals:
            return False
        for proposal in proposals:
            if not proposal.has_field(field_name):
                continue
            value = proposal.get_field(field_name)
            if torch.is_tensor(value):
                if value.numel() > 0 and bool(value.bool().any().item()):
                    return True
            else:
                try:
                    if bool(value):
                        return True
                except Exception:
                    continue
        return False

    def _penet_pair_gm_gate_enabled_for_proposals(self, proposals):
        if not self.penet_gm_pair_gate_enable:
            return False
        if self._proposal_field_any_true(proposals, "disable_global_memory"):
            return False
        if self.penet_gm_pair_gate_disable_on_fallback and self._proposal_field_any_true(proposals, "is_fallback_branch"):
            return False
        return True

    def _build_penet_pair_gm_anchor(self, s_gmem, o_gmem):
        if (
            (not self.penet_gm_pair_gate_enable)
            or (not hasattr(self, "penet_pair_gm_anchor_proj"))
        ):
            return None

        pair_anchor = torch.tanh(self.penet_pair_gm_anchor_proj(cat((s_gmem, o_gmem), dim=-1)))
        pair_valid = (
            (s_gmem.abs().sum(dim=1) > 0)
            & (o_gmem.abs().sum(dim=1) > 0)
        ).to(dtype=pair_anchor.dtype, device=pair_anchor.device).unsqueeze(1)
        return pair_anchor * pair_valid

    def _apply_penet_object_global_guidance(self, sub, obj, s_gpe, o_gpe, s_gmem, o_gmem, pair_alpha=None):
        gm_pair_scale = self._get_penet_gm_pair_scale(
            pair_alpha,
            s_gmem,
            enabled=self.penet_gm_object_use_corridor_pair_alpha,
        )
        if self.penet_gm_core_style == "legacy":
            sub = sub + s_gpe
            obj = obj + o_gpe
            g_sub = self.gate_gmem_sub(cat((sub, s_gmem), dim=-1))
            g_obj = self.gate_gmem_obj(cat((obj, o_gmem), dim=-1))
            sub_delta = (1.0 - g_sub) * s_gmem
            obj_delta = (1.0 - g_obj) * o_gmem
            if gm_pair_scale is not None:
                sub_delta = sub_delta * gm_pair_scale
                obj_delta = obj_delta * gm_pair_scale
            sub = sub + sub_delta
            obj = obj + obj_delta
            return sub, obj

        if self.penet_use_object_global_position:
            sub = sub + s_gpe
            obj = obj + o_gpe
        if self.penet_use_object_global_memory:
            g_sub = self.gate_gmem_sub(cat((sub, s_gmem), dim=-1))
            g_obj = self.gate_gmem_obj(cat((obj, o_gmem), dim=-1))
            sub_delta = (1.0 - g_sub) * s_gmem
            obj_delta = (1.0 - g_obj) * o_gmem
            if gm_pair_scale is not None:
                sub_delta = sub_delta * gm_pair_scale
                obj_delta = obj_delta * gm_pair_scale
            sub = sub + sub_delta
            obj = obj + obj_delta
        return sub, obj

    def _apply_penet_relation_global_prior(self, sem_pred, rel_prior):
        if rel_prior is None:
            return sem_pred
        rel_gate = self.penet_rel_mem_gate(cat((sem_pred, rel_prior), dim=-1))
        return rel_gate * sem_pred + (1.0 - rel_gate) * rel_prior

    def _apply_penet_pair_gm_gate_bias(self, gate_logits, sem_pred, pair_gm_anchor, fusion_so, pair_alpha=None):
        if (
            pair_gm_anchor is None
            or (not self.penet_gm_pair_gate_enable)
            or (not hasattr(self, "gate_pair_gm_controller"))
        ):
            return gate_logits

        alpha = torch.sigmoid(self.penet_gm_pair_gate_alpha).to(
            device=gate_logits.device, dtype=gate_logits.dtype
        )
        gate = torch.sigmoid(
            self.gate_pair_gm_controller(cat((fusion_so, sem_pred, pair_gm_anchor), dim=-1))
        )
        gate_bias = alpha * gate * pair_gm_anchor
        gm_pair_scale = self._get_penet_gm_pair_scale(
            pair_alpha,
            gate_logits,
            enabled=self.penet_gm_pair_gate_use_corridor_pair_alpha,
        )
        if gm_pair_scale is not None:
            gate_bias = gate_bias * gm_pair_scale
        return gate_logits + gate_bias








    def forward(self, proposals, rel_pair_idxs, rel_labels, rel_binarys, roi_features, union_features, logger=None):
        add_losses = {}
        add_data = {}

        # refine object labels
        entity_dists, entity_preds = self.refine_obj_labels(roi_features, proposals)

        # visual -> two-branch entity rep
        entity_rep = self.post_emb(roi_features)
        entity_rep = entity_rep.view(entity_rep.size(0), 2, self.mlp_dim)
        sub_rep = entity_rep[:, 1].contiguous().view(-1, self.mlp_dim)
        obj_rep = entity_rep[:, 0].contiguous().view(-1, self.mlp_dim)

        # word embedding of predicted entities
        entity_embeds = self.obj_embed(entity_preds)

        # ===== Global embeddings (pos + memory) in mlp_dim =====
        global_pos_emb = self._get_global_pos_emb(proposals, roi_features)  # (N, 2048)
        global_mem_emb = self._get_global_mem_emb(proposals, roi_features)  # (N, 2048)
        corridor_pair_alpha = _get_corridor_bundle_field(union_features, "pair_alpha", None)

        # split by image
        num_rels = [r.shape[0] for r in rel_pair_idxs]
        num_objs = [len(b) for b in proposals]
        assert len(num_rels) == len(num_objs)

        sub_reps = sub_rep.split(num_objs, dim=0)
        obj_reps = obj_rep.split(num_objs, dim=0)
        entity_preds_split = entity_preds.split(num_objs, dim=0)
        entity_embeds_split = entity_embeds.split(num_objs, dim=0)

        global_pos_embs = global_pos_emb.split(num_objs, dim=0)
        global_mem_embs = global_mem_emb.split(num_objs, dim=0)
        if corridor_pair_alpha is not None:
            try:
                corridor_pair_alpha_splits = corridor_pair_alpha.split(num_rels, dim=0)
            except Exception:
                corridor_pair_alpha_splits = [None] * len(num_rels)
                print(
                    f"[WARN] PE-Net corridor pair_alpha shape={tuple(corridor_pair_alpha.shape)} "
                    f"cannot split by num_rels={num_rels}; ignore selective GM scale."
                )
        else:
            corridor_pair_alpha_splits = [None] * len(num_rels)

        fusion_so = []
        pair_preds = []
        collect_rel_priors = (
            self.penet_gm_core_style == "rpcm_dual_side"
            and self.penet_use_relation_global_memory_prior
        )
        collect_pair_gm_anchors = self._penet_pair_gm_gate_enabled_for_proposals(proposals)
        rel_priors = [] if collect_rel_priors else None
        pair_gm_anchors = [] if collect_pair_gm_anchors else None

        for pair_idx, sub_rep_i, obj_rep_i, entity_pred_i, entity_embed_i, gpe_i, gmem_i, proposal, pair_alpha_i in zip(
            rel_pair_idxs, sub_reps, obj_reps, entity_preds_split, entity_embeds_split, global_pos_embs, global_mem_embs, proposals, corridor_pair_alpha_splits
        ):
            # gpe/gmem per subject/object
            s_gpe = gpe_i[pair_idx[:, 0]]
            o_gpe = gpe_i[pair_idx[:, 1]]
            s_gmem = gmem_i[pair_idx[:, 0]]
            o_gmem = gmem_i[pair_idx[:, 1]]

            # semantic (glove) projections
            s_embed = self.W_sub(entity_embed_i[pair_idx[:, 0]])
            o_embed = self.W_obj(entity_embed_i[pair_idx[:, 1]])

            # visual -> semantic
            sem_sub = self.vis2sem(sub_rep_i[pair_idx[:, 0]])
            sem_obj = self.vis2sem(obj_rep_i[pair_idx[:, 1]])

            gate_sem_sub = torch.sigmoid(self.gate_sub(cat((s_embed, sem_sub), dim=-1)))
            gate_sem_obj = torch.sigmoid(self.gate_obj(cat((o_embed, sem_obj), dim=-1)))

            sub = s_embed + sem_sub * gate_sem_sub
            obj = o_embed + sem_obj * gate_sem_obj
            sub, obj = self._apply_penet_object_global_guidance(
                sub,
                obj,
                s_gpe,
                o_gpe,
                s_gmem,
                o_gmem,
                pair_alpha=pair_alpha_i,
            )

            # stabilize
            sub = self.norm_sub(self.dropout_sub(torch.relu(self.linear_sub(sub))) + sub)
            obj = self.norm_obj(self.dropout_obj(torch.relu(self.linear_obj(obj))) + obj)

            fusion_so.append(fusion_func(sub, obj))
            pair_preds.append(torch.stack((entity_pred_i[pair_idx[:, 0]], entity_pred_i[pair_idx[:, 1]]), dim=1))
            if rel_priors is not None:
                rel_priors.append(self.penet_rel_prior_proj(cat((s_gmem, o_gmem), dim=-1)))
            if pair_gm_anchors is not None:
                pair_gm_anchors.append(self._build_penet_pair_gm_anchor(s_gmem, o_gmem))

        fusion_so = cat(fusion_so, dim=0)
        pair_pred = cat(pair_preds, dim=0)
        rel_prior_all = cat(rel_priors, dim=0) if rel_priors else None
        pair_gm_anchor_all = cat(pair_gm_anchors, dim=0) if pair_gm_anchors else None

        union_main, corridor_feat, fusion_mode, corridor_weight = _split_corridor_bundle(union_features)

        # union / corridor visual -> semantic
        sem_pred_base = self.vis2sem(self.down_samp(union_main))
        sem_pred = sem_pred_base
        if rel_prior_all is not None and (not self.penet_relation_global_memory_post_corridor):
            sem_pred = self._apply_penet_relation_global_prior(sem_pred, rel_prior_all)
        sem_corr = None
        need_corridor_sem = (
            corridor_feat is not None
            and (
                self.penet_corridor_fuse_stage in {"sem_pred", "rel_rep", "both"}
                or self.penet_corridor_gate_controller_enable
                or self.penet_corridor_rel_residual_enable
            )
        )
        if need_corridor_sem:
            sem_corr = self.vis2sem(self.down_samp(corridor_feat))
        if sem_corr is not None and self.penet_corridor_fuse_stage in {"sem_pred", "both"}:
            sem_pred = self._fuse_penet_corridor_feature(
                sem_pred,
                sem_corr,
                fusion_so,
                fusion_mode,
                corridor_weight,
                pair_alpha=corridor_pair_alpha,
            )
        if rel_prior_all is not None and self.penet_relation_global_memory_post_corridor:
            sem_pred = self._apply_penet_relation_global_prior(sem_pred, rel_prior_all)
        sem_pred_final = sem_pred
        gate_logits_base = self.gate_pred(cat((fusion_so, sem_pred_final), dim=-1))
        gate_logits = gate_logits_base
        if sem_corr is not None:
            gate_logits = self._apply_penet_corridor_gate_controller(
                gate_logits,
                sem_pred_final,
                sem_corr,
                fusion_so,
                corridor_weight,
                pair_alpha=corridor_pair_alpha,
            )
        gate_logits = self._apply_penet_pair_gm_gate_bias(
            gate_logits,
            sem_pred_final,
            pair_gm_anchor_all,
            fusion_so,
            pair_alpha=corridor_pair_alpha,
        )
        gate_sem_pred = torch.sigmoid(gate_logits)

        rel_rep = fusion_so - sem_pred_final * gate_sem_pred
        if sem_corr is not None and self.penet_corridor_fuse_stage in {"rel_rep", "both"}:
            rel_rep = self._fuse_penet_corridor_feature(
                rel_rep,
                sem_corr,
                fusion_so,
                fusion_mode,
                corridor_weight,
                pair_alpha=corridor_pair_alpha,
            )
        if sem_corr is not None:
            rel_rep = self._apply_penet_corridor_rel_residual(
                rel_rep,
                sem_corr,
                fusion_so,
                corridor_weight,
                pair_alpha=corridor_pair_alpha,
            )
        rel_rep_final = rel_rep

        # ===== pair-level memory injection into rel_rep (NEW) =====








        #


        # ---- clean way: collect pair_mem during loop ----



        # predicate prototypes
        predicate_proto = self.W_pred(self.rel_embed.weight)

        # stabilize + project
        rel_rep = self.norm_rel_rep(self.dropout_rel_rep(torch.relu(self.linear_rel_rep(rel_rep))) + rel_rep)
        rel_rep = self.project_head(self.dropout_rel(torch.relu(rel_rep)))
        predicate_proto = self.project_head(self.dropout_pred(torch.relu(predicate_proto)))

        # normalize
        rel_rep_norm = rel_rep / rel_rep.norm(dim=1, keepdim=True)
        predicate_proto_norm = predicate_proto / predicate_proto.norm(dim=1, keepdim=True)

        # cosine logits
        rel_dists = rel_rep_norm @ predicate_proto_norm.t() * self.logit_scale.exp()
        rel_dists = _maybe_apply_posthoc_logit_adjustment(self, rel_dists)

        entity_dists_split = entity_dists.split(num_objs, dim=0)
        rel_dists_split = rel_dists.split(num_rels, dim=0)

        if self.training:
            # Prototype Regularization (cosine)
            target_rpredicate_proto_norm = predicate_proto_norm.clone().detach()
            simil_mat = predicate_proto_norm @ target_rpredicate_proto_norm.t()
            l21 = torch.norm(torch.norm(simil_mat, p=2, dim=1), p=1) / (len(self.rel_classes) * len(self.rel_classes))
            add_losses.update({"l21_loss": l21})

            # Prototype Regularization (euclidean)
            gamma2 = 7.0
            predicate_proto_a = predicate_proto.unsqueeze(dim=1).expand(-1, self.num_rel_cls, -1)
            predicate_proto_b = predicate_proto.detach().unsqueeze(dim=0).expand(self.num_rel_cls, -1, -1)
            proto_dis_mat = (predicate_proto_a - predicate_proto_b).norm(dim=2) ** 2
            sorted_proto_dis_mat, _ = torch.sort(proto_dis_mat, dim=1)
            topK_proto_dis = sorted_proto_dis_mat[:, :2].sum(dim=1) / 1
            dist_loss = torch.max(torch.zeros(self.num_rel_cls, device=predicate_proto.device), -topK_proto_dis + gamma2).mean()
            add_losses.update({"dist_loss2": dist_loss})

            # Prototype-based metric loss
            rel_labels_cat = cat(rel_labels, dim=0)
            gamma1 = 1.0
            rel_rep_expand = rel_rep.unsqueeze(dim=1).expand(-1, self.num_rel_cls, -1)
            predicate_proto_expand = predicate_proto.unsqueeze(dim=0).expand(rel_labels_cat.size(0), -1, -1)
            distance_set = (rel_rep_expand - predicate_proto_expand).norm(dim=2) ** 2

            mask_neg = torch.ones(rel_labels_cat.size(0), self.num_rel_cls, device=rel_labels_cat.device)
            mask_neg[torch.arange(rel_labels_cat.size(0)), rel_labels_cat] = 0
            distance_set_neg = distance_set * mask_neg
            distance_set_pos = distance_set[torch.arange(rel_labels_cat.size(0)), rel_labels_cat]
            sorted_distance_set_neg, _ = torch.sort(distance_set_neg, dim=1)
            topK_sorted_distance_set_neg = sorted_distance_set_neg[:, :11].sum(dim=1) / 10
            loss_sum = torch.max(torch.zeros(rel_labels_cat.size(0)).cuda(),
                                 distance_set_pos - topK_sorted_distance_set_neg + gamma1).mean()
            add_losses.update({"loss_dis": loss_sum})

        return entity_dists_split, rel_dists_split, add_losses, add_data






    def refine_obj_labels(self, roi_features, proposals):
        use_gt_label = self.training or self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL
        obj_labels = cat([proposal.get_field("labels") for proposal in proposals], dim=0) if use_gt_label else None
        
        if  proposals[0].bbox.shape[-1] == 5: 
            pos_embed = self.pos_embed(encode_orientedbox_info(proposals))
        else:    
            pos_embed = self.pos_embed(encode_box_info(proposals))


        # label/logits embedding will be used as input
        if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
            obj_labels = obj_labels.long()
            obj_embed = self.obj_embed1(obj_labels)
        else:
            obj_logits = cat([proposal.get_field("predict_logits") for proposal in proposals], dim=0).detach()


            obj_embed = F.softmax(obj_logits, dim=1) @ self.obj_embed1.weight
            # obj_embed = F.softmax(obj_logits, dim=1) @ self.obj_embed1.weight
        
        if  proposals[0].bbox.shape[-1] == 5: 
            assert proposals[0].mode == 'xywha'
        else:
            assert proposals[0].mode == 'xyxy'
        
        if  proposals[0].bbox.shape[-1] == 5: 
            pos_embed = self.pos_embed(encode_orientedbox_info(proposals))
        else:    
            pos_embed = self.pos_embed(encode_box_info(proposals))
        num_objs = [len(p) for p in proposals]
        obj_pre_rep_for_pred = self.lin_obj_cyx(cat([roi_features, obj_embed, pos_embed], -1))

        if self.mode == 'predcls':
            obj_labels = obj_labels.long()
            obj_preds = obj_labels
            obj_dists = to_onehot(obj_preds, self.num_obj_classes)
        else:
            obj_dists = self.out_obj(obj_pre_rep_for_pred)  # 512 -> 151
            use_decoder_nms = self.mode == 'sgdet' and not self.training ### change
            if use_decoder_nms:
                boxes_per_cls = [proposal.get_field('boxes_per_cls') for proposal in proposals]
                obj_preds = self.nms_per_cls(obj_dists, boxes_per_cls, num_objs).long()
            else:
                obj_preds = (obj_dists[:, 1:].max(1)[1] + 1).long()
        
        return obj_dists, obj_preds

    def nms_per_cls(self, obj_dists, boxes_per_cls, num_objs):
        obj_dists = obj_dists.split(num_objs, dim=0)
        obj_preds = []
        for i in range(len(num_objs)):
            if ("HBB" in self.type) or ("CV" in self.type) :
               is_overlap = nms_overlaps(boxes_per_cls[i]).cpu().numpy() >= self.nms_thresh # (#box, #box, #class)
            else:
               is_overlap = nms_overlaps_rotated(boxes_per_cls[i]).cpu().numpy() >= self.nms_thresh # (#box, #box, #class)
            out_dists_sampled = F.softmax(obj_dists[i], -1).cpu().numpy()
            out_dists_sampled[:, 0] = -1

            out_label = obj_dists[i].new(num_objs[i]).fill_(0)

            for i in range(num_objs[i]):
                box_ind, cls_ind = np.unravel_index(out_dists_sampled.argmax(), out_dists_sampled.shape)
                out_label[int(box_ind)] = int(cls_ind)
                out_dists_sampled[is_overlap[box_ind,:,cls_ind], cls_ind] = 0.0
                out_dists_sampled[box_ind] = -1.0 # This way we won't re-sample

            obj_preds.append(out_label.long())
        obj_preds = torch.cat(obj_preds, dim=0)
        return obj_preds

    
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)  
        return x
    
    
def fusion_func(x, y):
    return F.relu(x + y) - (x - y) ** 2






@registry.ROI_RELATION_PREDICTOR.register("TransformerPredictor")
class TransformerPredictor(nn.Module):
    def __init__(self, config, in_channels):
        super(TransformerPredictor, self).__init__()
        self.attribute_on = config.MODEL.ATTRIBUTE_ON
        # load parameters
        self.num_obj_cls = config.MODEL.ROI_BOX_HEAD.NUM_CLASSES
        self.num_att_cls = config.MODEL.ROI_ATTRIBUTE_HEAD.NUM_ATTRIBUTES
        self.num_rel_cls = config.MODEL.ROI_RELATION_HEAD.NUM_CLASSES

        assert in_channels is not None
        num_inputs = in_channels
        self.use_vision = config.MODEL.ROI_RELATION_HEAD.PREDICT_USE_VISION
        self.use_bias = config.MODEL.ROI_RELATION_HEAD.PREDICT_USE_BIAS

 

        # load class dict
        from maskrcnn_benchmark.data import get_dataset_statistics
        statistics = get_dataset_statistics(config)
        obj_classes, rel_classes, att_classes = statistics['obj_classes'], statistics['rel_classes'], statistics[
            'att_classes']
        assert self.num_obj_cls == len(obj_classes)
        # assert self.num_att_cls == len(att_classes)
        assert self.num_rel_cls == len(rel_classes)
        # module construct
        if config.BASIC_ENCODER == 'Hybrid-Attention':
            self.context_layer = SHA_Context(config, obj_classes, rel_classes, in_channels)
        else:
            self.context_layer = TransformerContext(config, obj_classes, rel_classes, in_channels)

        # post decoding
        self.hidden_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_HIDDEN_DIM
        self.pooling_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_POOLING_DIM
        self.post_emb = nn.Linear(self.hidden_dim, self.hidden_dim * 2)
        self.post_cat = nn.Linear(self.hidden_dim * 2, self.pooling_dim)
        self.rel_compress = nn.Linear(self.pooling_dim, self.num_rel_cls)
        self.ctx_compress = nn.Linear(self.hidden_dim * 2, self.num_rel_cls)

        # initialize layer parameters
        layer_init(self.post_emb, 10.0 * (1.0 / self.hidden_dim) ** 0.5, normal=True)
        layer_init(self.rel_compress, xavier=True)
        layer_init(self.ctx_compress, xavier=True)
        layer_init(self.post_cat, xavier=True)

        if self.pooling_dim != config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM:
            self.union_single_not_match = True
            self.up_dim = nn.Linear(config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM, self.pooling_dim)
            layer_init(self.up_dim, xavier=True)
        else:
            self.union_single_not_match = False

        # bias module
        self.bias_module = build_bias_module(config, statistics)
        _, corr_cfg = _get_corridor_cfg(config)
        self.corridor_fusion_mode = str(getattr(corr_cfg, "FUSION_MODE", "add")).lower()
        if self.corridor_fusion_mode == "gated":
            self.corridor_ctx_gate = nn.Linear(self.pooling_dim * 2, self.pooling_dim)
            layer_init(self.corridor_ctx_gate, xavier=True)
        _, corr_cfg = _get_corridor_cfg(config)
        self.corridor_fusion_mode = str(getattr(corr_cfg, "FUSION_MODE", "add")).lower()
        if self.corridor_fusion_mode == "gated":
            self.corridor_ctx_gate = nn.Linear(self.pooling_dim * 2, self.pooling_dim)
            layer_init(self.corridor_ctx_gate, xavier=True)


    # def forward(self, proposals, rel_pair_idxs, rel_labels, rel_binarys, roi_features, union_features, logger=None):
    def forward(self, proposals, rel_pair_idxs, rel_labels, rel_binarys, roi_features, union_features, logger=None,
                iteration=None, m=None, val=None, uni_tem=None,GLO_f = None):
        """
        Returns:
            obj_dists (list[Tensor]): logits of object label distribution
            rel_dists (list[Tensor])
            rel_pair_idxs (list[Tensor]): (num_rel, 2) index of subject and object
            union_features (Tensor): (batch_num_rel, context_pooling_dim): visual union feature of each pair
        """
        if self.attribute_on:
            obj_dists, obj_preds, att_dists, edge_ctx = self.context_layer(roi_features, proposals, logger)
        else:
            obj_dists, obj_preds, edge_ctx = self.context_layer(roi_features, proposals, logger)

        # post decode
        edge_rep = self.post_emb(edge_ctx)
        edge_rep = edge_rep.view(edge_rep.size(0), 2, self.hidden_dim)
        head_rep = edge_rep[:, 0].contiguous().view(-1, self.hidden_dim)
        tail_rep = edge_rep[:, 1].contiguous().view(-1, self.hidden_dim)

        num_rels = [r.shape[0] for r in rel_pair_idxs]
        num_objs = [len(b) for b in proposals]
        assert len(num_rels) == len(num_objs)

        head_reps = head_rep.split(num_objs, dim=0)
        tail_reps = tail_rep.split(num_objs, dim=0)
        obj_preds = obj_preds.split(num_objs, dim=0)

        # from object level feature to pairwise relation level feature
        prod_reps = []
        pair_preds = []
        for pair_idx, head_rep, tail_rep, obj_pred in zip(rel_pair_idxs, head_reps, tail_reps, obj_preds):
            prod_reps.append(torch.cat((head_rep[pair_idx[:, 0]], tail_rep[pair_idx[:, 1]]), dim=-1))
            pair_preds.append(torch.stack((obj_pred[pair_idx[:, 0]], obj_pred[pair_idx[:, 1]]), dim=1))
        prod_rep = cat(prod_reps, dim=0)
        pair_pred = cat(pair_preds, dim=0)

        ctx_gate = self.post_cat(prod_rep)

        union_main, corridor_feat, fusion_mode, corridor_weight = _split_corridor_bundle(union_features)

        # use union box and mask convolution
        if self.use_vision:
            union_main = _maybe_updim(union_main, self.union_single_not_match, self.up_dim if self.union_single_not_match else None)
            corridor_feat = _maybe_updim(corridor_feat, self.union_single_not_match, self.up_dim if self.union_single_not_match else None)
            fused_union = union_main
            if corridor_feat is not None:
                gate = None
                if fusion_mode == "gated" and hasattr(self, "corridor_ctx_gate"):
                    gate = torch.sigmoid(self.corridor_ctx_gate(torch.cat((ctx_gate, corridor_feat), dim=-1)))
                fused_union = _edge_gate_fuse(union_main, corridor_feat, fusion_mode, corridor_weight, gate)
            visual_rep = ctx_gate * fused_union

        rel_dists = self.rel_compress(visual_rep) + self.ctx_compress(prod_rep)

        gt = torch.cat(rel_labels, dim=0) if rel_labels is not None else None
        
        
        if self.use_bias:
            bias = self.bias_module.index_with_labels(pair_pred.long(), gt=gt)
            if bias is not None:
                rel_dists = rel_dists +  bias 

        obj_dists = obj_dists.split(num_objs, dim=0)
        rel_dists = rel_dists.split(num_rels, dim=0) ## [nums,class]


        add_losses = {}

        if self.attribute_on:
            att_dists = att_dists.split(num_objs, dim=0)
            return (obj_dists, att_dists), rel_dists, add_losses
        else:
                return obj_dists, rel_dists, add_losses #,num_objs,num_rels


@registry.ROI_RELATION_PREDICTOR.register("IMPPredictor")
class IMPPredictor(nn.Module):
    def __init__(self, config, in_channels):
        super(IMPPredictor, self).__init__()
        self.cfg = config
        self.num_obj_cls = config.MODEL.ROI_BOX_HEAD.NUM_CLASSES
        self.num_rel_cls = config.MODEL.ROI_RELATION_HEAD.NUM_CLASSES
        self.use_bias = False

        assert in_channels is not None

        self.imp_core_style = "dual_side_node_gm"
        self.context_layer = IMPDualSideNodeGMContext(config, self.num_obj_cls, self.num_rel_cls, in_channels)

        # post decoding
        self.pooling_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_POOLING_DIM
        self.hidden_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_HIDDEN_DIM
        self.imp_late_fuse_corridor = True

        if self.pooling_dim != config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM:
            self.union_single_not_match = True
            self.up_dim = nn.Linear(config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM, self.pooling_dim)
            layer_init(self.up_dim, xavier=True)
        else:
            self.union_single_not_match = False

        # freq 
        if self.use_bias:
            from maskrcnn_benchmark.data import get_dataset_statistics
            statistics = get_dataset_statistics(config)
            self.freq_bias = build_bias_module(config, statistics)

        if self.pooling_dim != self.hidden_dim:
            self.imp_corridor_proj = nn.Linear(self.pooling_dim, self.hidden_dim)
            layer_init(self.imp_corridor_proj, xavier=True)
        else:
            self.imp_corridor_proj = None
        self.corridor_late_gate = nn.Linear(self.hidden_dim * 2, self.hidden_dim)
        layer_init(self.corridor_late_gate, xavier=True)

    def _late_fuse_imp_aux(self, main_feat, aux_feat, fusion_mode, gate_layer=None, weight=1.0):
        if aux_feat is None:
            return main_feat
        gate = None
        if fusion_mode == "gated" and gate_layer is not None:
            gate = torch.sigmoid(gate_layer(torch.cat((main_feat, aux_feat), dim=-1)))
        return _edge_gate_fuse(main_feat, aux_feat, fusion_mode=fusion_mode, weight=weight, gate=gate)

    def forward(self, proposals, rel_pair_idxs, rel_labels, rel_binarys, roi_features, union_features, logger=None):
        """
        Returns:
            obj_dists (list[Tensor]): logits of object label distribution
            rel_dists (list[Tensor])
            rel_pair_idxs (list[Tensor]): (num_rel, 2) index of subject and object
            union_features (Tensor): (batch_num_rel, context_pooling_dim): visual union feature of each pair
        """

        union_main, corridor_feat, fusion_mode, corridor_weight = _split_corridor_bundle(union_features)
        union_main = _maybe_updim(union_main, self.union_single_not_match, self.up_dim if self.union_single_not_match else None)
        corridor_feat = _maybe_updim(corridor_feat, self.union_single_not_match, self.up_dim if self.union_single_not_match else None)

        obj_dists, rel_hidden = self.context_layer(roi_features, proposals, union_main, rel_pair_idxs, logger)

        if corridor_feat is not None and self.imp_late_fuse_corridor:
            if self.imp_corridor_proj is not None:
                corridor_hidden = self.imp_corridor_proj(corridor_feat)
            else:
                corridor_hidden = corridor_feat
            rel_hidden = self._late_fuse_imp_aux(
                rel_hidden,
                corridor_hidden,
                fusion_mode=fusion_mode,
                gate_layer=self.corridor_late_gate,
                weight=corridor_weight,
            )

        rel_dists = self.context_layer.rel_fc(rel_hidden)

        num_objs = [len(b) for b in proposals]
        num_rels = [r.shape[0] for r in rel_pair_idxs]
        assert len(num_rels) == len(num_objs)

        if self.use_bias:
            obj_preds = obj_dists.max(-1)[1]
            obj_preds = obj_preds.split(num_objs, dim=0)

            pair_preds = []
            for pair_idx, obj_pred in zip(rel_pair_idxs, obj_preds):
                pair_preds.append(torch.stack((obj_pred[pair_idx[:, 0]], obj_pred[pair_idx[:, 1]]), dim=1))
            pair_pred = cat(pair_preds, dim=0)

            rel_dists = rel_dists + self.freq_bias.index_with_labels(pair_pred.long())

        obj_dists = obj_dists.split(num_objs, dim=0)
        rel_dists = rel_dists.split(num_rels, dim=0)

        # we use obj_preds instead of pred from obj_dists
        # because in decoder_rnn, preds has been through a nms stage
        add_losses = {}

        return obj_dists, rel_dists, add_losses




@registry.ROI_RELATION_PREDICTOR.register("MotifPredictor")
class MotifPredictor(nn.Module):
    def __init__(self, config, in_channels):
        super(MotifPredictor, self).__init__()
        self.cfg = config
        self.attribute_on = config.MODEL.ATTRIBUTE_ON
        self.num_obj_cls = config.MODEL.ROI_BOX_HEAD.NUM_CLASSES
        self.num_att_cls = config.MODEL.ROI_ATTRIBUTE_HEAD.NUM_ATTRIBUTES
        self.num_rel_cls = config.MODEL.ROI_RELATION_HEAD.NUM_CLASSES

        assert in_channels is not None
        num_inputs = in_channels
        self.use_vision = config.MODEL.ROI_RELATION_HEAD.PREDICT_USE_VISION
        self.use_bias = config.MODEL.ROI_RELATION_HEAD.PREDICT_USE_BIAS   # PREDICT_USE_BIAS

        # load class dict
        from maskrcnn_benchmark.data import get_dataset_statistics
        statistics = get_dataset_statistics(config)
        obj_classes, rel_classes, att_classes = statistics['obj_classes'], statistics['rel_classes'], statistics[
            'att_classes']
        assert self.num_obj_cls == len(obj_classes)
        # assert self.num_att_cls == len(att_classes)
        assert self.num_rel_cls == len(rel_classes)
        # init contextual lstm encoding
        if self.attribute_on:
            self.context_layer = AttributeLSTMContext(config, obj_classes, att_classes, rel_classes, in_channels)
        else:
            self.context_layer = LSTMContext(config, obj_classes, rel_classes, in_channels)

        # post decoding
        self.hidden_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_HIDDEN_DIM
        self.pooling_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_POOLING_DIM
        self.post_emb = nn.Linear(self.hidden_dim, self.hidden_dim * 2)
        self.post_cat = nn.Linear(self.hidden_dim * 2, self.pooling_dim)
        self.rel_compress = nn.Linear(self.pooling_dim, self.num_rel_cls, bias=True)

        # initialize layer parameters
        layer_init(self.post_emb, 10.0 * (1.0 / self.hidden_dim) ** 0.5, normal=True)
        layer_init(self.post_cat, xavier=True)
        layer_init(self.rel_compress, xavier=True)

        if self.pooling_dim != config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM:
            self.union_single_not_match = True
            self.up_dim = nn.Linear(config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM, self.pooling_dim)
            layer_init(self.up_dim, xavier=True)
        else:
            self.union_single_not_match = False

        # bias module
        self.bias_module = build_bias_module(config, statistics)
        _, corr_cfg = _get_corridor_cfg(config)
        self.corridor_fusion_mode = str(getattr(corr_cfg, "FUSION_MODE", "add")).lower()
        if self.corridor_fusion_mode == "gated":
            self.corridor_ctx_gate = nn.Linear(self.pooling_dim * 2, self.pooling_dim)
            layer_init(self.corridor_ctx_gate, xavier=True)
    def forward(self, proposals, rel_pair_idxs, rel_labels, rel_binarys, roi_features, union_features, logger=None,ite = None,
                m=None, uni_tem=None, bce = None, val = None,vae = None, s1_index = None):

        """
        Returns:
            obj_dists (list[Tensor]): logits of object label distribution
            rel_dists (list[Tensor])
            rel_pair_idxs (list[Tensor]): (num_rel, 2) index of subject and object
            union_features (Tensor): (batch_num_rel, context_pooling_dim): visual union feature of each pair
        """

        # encode context infomation
        if self.attribute_on:
            obj_dists, obj_preds, att_dists, edge_ctx = self.context_layer(roi_features, proposals, logger)
        else:
            obj_dists, obj_preds, edge_ctx, _ = self.context_layer(roi_features, proposals, logger)

        # post decode
        edge_rep = self.post_emb(edge_ctx)
        edge_rep = edge_rep.view(edge_rep.size(0), 2, self.hidden_dim)
        head_rep = edge_rep[:, 0].contiguous().view(-1, self.hidden_dim)
        tail_rep = edge_rep[:, 1].contiguous().view(-1, self.hidden_dim)

        num_rels = [r.shape[0] for r in rel_pair_idxs]
        num_objs = [len(b) for b in proposals]
        assert len(num_rels) == len(num_objs)

        head_reps = head_rep.split(num_objs, dim=0)
        tail_reps = tail_rep.split(num_objs, dim=0)
        obj_preds = obj_preds.split(num_objs, dim=0)

        prod_reps = []
        pair_preds = []
        for pair_idx, head_rep, tail_rep, obj_pred in zip(rel_pair_idxs, head_reps, tail_reps, obj_preds):
            prod_reps.append(torch.cat((head_rep[pair_idx[:, 0]], tail_rep[pair_idx[:, 1]]), dim=-1))
            pair_preds.append(torch.stack((obj_pred[pair_idx[:, 0]], obj_pred[pair_idx[:, 1]]), dim=1))
        prod_rep = cat(prod_reps, dim=0)
        pair_pred = cat(pair_preds, dim=0)

        prod_rep = self.post_cat(prod_rep)

        union_main, corridor_feat, fusion_mode, corridor_weight = _split_corridor_bundle(union_features)
        if self.use_vision:
            union_main = _maybe_updim(union_main, self.union_single_not_match, self.up_dim if self.union_single_not_match else None)
            corridor_feat = _maybe_updim(corridor_feat, self.union_single_not_match, self.up_dim if self.union_single_not_match else None)
            fused_union = union_main
            if corridor_feat is not None:
                gate = None
                if fusion_mode == "gated" and hasattr(self, "corridor_ctx_gate"):
                    gate = torch.sigmoid(self.corridor_ctx_gate(torch.cat((prod_rep, corridor_feat), dim=-1)))
                fused_union = _edge_gate_fuse(union_main, corridor_feat, fusion_mode, corridor_weight, gate)
            prod_rep = prod_rep * fused_union

        rel_dists = self.rel_compress(prod_rep)


        gt = torch.cat(rel_labels, dim=0) if rel_labels is not None else None
        if self.use_bias:   
            bias = self.bias_module.index_with_labels(pair_pred.long(), gt=gt)
            if bias is not None:
                rel_dists = rel_dists + bias


        obj_dists = obj_dists.split(num_objs, dim=0)
        rel_dists = rel_dists.split(num_rels, dim=0)

        # we use obj_preds instead of pred from obj_dists
        # because in decoder_rnn, preds has been through a nms stage
        add_losses = {}

        if self.attribute_on:
            att_dists = att_dists.split(num_objs, dim=0)
            return (obj_dists, att_dists), rel_dists, add_losses
        else:
            return obj_dists, rel_dists, add_losses



@registry.ROI_RELATION_PREDICTOR.register("VCTreePredictor")
class VCTreePredictor(nn.Module):
    def __init__(self, config, in_channels):
        super(VCTreePredictor, self).__init__()
        self.attribute_on = config.MODEL.ATTRIBUTE_ON
        self.num_obj_cls = config.MODEL.ROI_BOX_HEAD.NUM_CLASSES
        self.num_att_cls = config.MODEL.ROI_ATTRIBUTE_HEAD.NUM_ATTRIBUTES
        self.num_rel_cls = config.MODEL.ROI_RELATION_HEAD.NUM_CLASSES

        assert in_channels is not None
        num_inputs = in_channels

        # load class dict
        from maskrcnn_benchmark.data import get_dataset_statistics
        statistics = get_dataset_statistics(config)
        obj_classes, rel_classes, att_classes = statistics['obj_classes'], statistics['rel_classes'], statistics[
            'att_classes']
        assert self.num_obj_cls == len(obj_classes)
        # assert self.num_att_cls == len(att_classes)
        assert self.num_rel_cls == len(rel_classes)
        # init contextual lstm encoding
        self.context_layer = VCTreeLSTMContext(config, obj_classes, rel_classes, statistics, in_channels)

        # post decoding
        self.hidden_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_HIDDEN_DIM
        self.pooling_dim = config.MODEL.ROI_RELATION_HEAD.CONTEXT_POOLING_DIM
        self.post_emb = nn.Linear(self.hidden_dim, self.hidden_dim * 2)
        self.post_cat = nn.Linear(self.hidden_dim * 2, self.pooling_dim)

        # learned-mixin
        # self.uni_gate = nn.Linear(self.pooling_dim, self.num_rel_cls)
        # self.frq_gate = nn.Linear(self.pooling_dim, self.num_rel_cls)
        self.ctx_compress = nn.Linear(self.pooling_dim, self.num_rel_cls)
        # self.uni_compress = nn.Linear(self.pooling_dim, self.num_rel_cls)
        # layer_init(self.uni_gate, xavier=True)
        # layer_init(self.frq_gate, xavier=True)
        layer_init(self.ctx_compress, xavier=True)
        # layer_init(self.uni_compress, xavier=True)

        # initialize layer parameters 
        layer_init(self.post_emb, 10.0 * (1.0 / self.hidden_dim) ** 0.5, normal=True)
        layer_init(self.post_cat, xavier=True)

        if self.pooling_dim != config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM:
            self.union_single_not_match = True
            self.up_dim = nn.Linear(config.MODEL.ROI_BOX_HEAD.MLP_HEAD_DIM, self.pooling_dim)
            layer_init(self.up_dim, xavier=True)
        else:
            self.union_single_not_match = False

        # bias module
        self.bias_module = build_bias_module(config, statistics)
        self.freq_bias = FrequencyBias(config, statistics)
        _, corr_cfg = _get_corridor_cfg(config)
        self.corridor_fusion_mode = str(getattr(corr_cfg, "FUSION_MODE", "add")).lower()
        if self.corridor_fusion_mode == "gated":
            self.corridor_ctx_gate = nn.Linear(self.pooling_dim * 2, self.pooling_dim)
            layer_init(self.corridor_ctx_gate, xavier=True)

    def forward(self, proposals, rel_pair_idxs, rel_labels, rel_binarys, roi_features, union_features, logger=None):
        """
        Returns:
            obj_dists (list[Tensor]): logits of object label distribution
            rel_dists (list[Tensor])
            rel_pair_idxs (list[Tensor]): (num_rel, 2) index of subject and object
            union_features (Tensor): (batch_num_rel, context_pooling_dim): visual union feature of each pair
        """

        # encode context infomation
        obj_dists, obj_preds, edge_ctx, binary_preds = self.context_layer(roi_features, proposals, rel_pair_idxs, logger)

        # post decode
        edge_rep = F.relu(self.post_emb(edge_ctx))
        edge_rep = edge_rep.view(edge_rep.size(0), 2, self.hidden_dim)
        head_rep = edge_rep[:, 0].contiguous().view(-1, self.hidden_dim)
        tail_rep = edge_rep[:, 1].contiguous().view(-1, self.hidden_dim)

        num_rels = [r.shape[0] for r in rel_pair_idxs]
        num_objs = [len(b) for b in proposals]
        assert len(num_rels) == len(num_objs)

        head_reps = head_rep.split(num_objs, dim=0)
        tail_reps = tail_rep.split(num_objs, dim=0)
        obj_preds = obj_preds.split(num_objs, dim=0)
        
        prod_reps = []
        pair_preds = []
        for pair_idx, head_rep, tail_rep, obj_pred in zip(rel_pair_idxs, head_reps, tail_reps, obj_preds):
            prod_reps.append( torch.cat((head_rep[pair_idx[:,0]], tail_rep[pair_idx[:,1]]), dim=-1) )
            pair_preds.append( torch.stack((obj_pred[pair_idx[:,0]], obj_pred[pair_idx[:,1]]), dim=1) )
        prod_rep = cat(prod_reps, dim=0)
        pair_pred = cat(pair_preds, dim=0)

        prod_rep = self.post_cat(prod_rep)

        # learned-mixin Gate
        #uni_gate = torch.tanh(self.uni_gate(self.drop(prod_rep)))
        #frq_gate = torch.tanh(self.frq_gate(self.drop(prod_rep)))

        union_main, corridor_feat, fusion_mode, corridor_weight = _split_corridor_bundle(union_features)
        union_main = _maybe_updim(union_main, self.union_single_not_match, self.up_dim if self.union_single_not_match else None)
        corridor_feat = _maybe_updim(corridor_feat, self.union_single_not_match, self.up_dim if self.union_single_not_match else None)
        if corridor_feat is not None:
            gate = None
            if fusion_mode == "gated" and hasattr(self, "corridor_ctx_gate"):
                gate = torch.sigmoid(self.corridor_ctx_gate(torch.cat((prod_rep, corridor_feat), dim=-1)))
            union_main = _edge_gate_fuse(union_main, corridor_feat, fusion_mode, corridor_weight, gate)

        ctx_dists = self.ctx_compress(prod_rep * union_main)
        #uni_dists = self.uni_compress(self.drop(union_features))
       
       ## change  frq_dists = self.freq_bias.index_with_labels(pair_pred.long())
        rel_dists = ctx_dists # + frq_dists
        
        #rel_dists = ctx_dists + uni_gate * uni_dists + frq_gate * frq_dists

        obj_dists = obj_dists.split(num_objs, dim=0)
        rel_dists = rel_dists.split(num_rels, dim=0)

        # we use obj_preds instead of pred from obj_dists
        # because in decoder_rnn, preds has been through a nms stage
        add_losses = {}

        if self.training:
            binary_loss = []
            for bi_gt, bi_pred in zip(rel_binarys, binary_preds):
                bi_gt = (bi_gt > 0).float()
                binary_loss.append(F.binary_cross_entropy_with_logits(bi_pred, bi_gt))
            add_losses["binary_loss"] = sum(binary_loss) / len(binary_loss)

        return obj_dists, rel_dists, add_losses
