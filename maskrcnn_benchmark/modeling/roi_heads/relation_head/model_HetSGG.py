import os
import sys
import json
sys.path.append('')
import numpy as np
from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.conv import MessagePassing
from torch import Tensor
from torch_scatter import scatter, segment_csr, gather_csr
from torch_scatter import scatter_add


from maskrcnn_benchmark.modeling.roi_heads.relation_head.utils_motifs import encode_box_info
from maskrcnn_benchmark.modeling.roi_heads.relation_head.model_msg_passing import PairwiseFeatureExtractor

from maskrcnn_benchmark.modeling.roi_heads.relation_head.classifier import build_classifier




class HetSGG(torch.nn.Module):
    def __init__(self, cfg, in_channels):
        super(HetSGG, self).__init__()
        
        self.cfg = cfg
        self.n_reltypes = cfg.MODEL.ROI_RELATION_HEAD.HETSGG.NUM_RELATION
        self.n_ntypes = int(sqrt(self.n_reltypes))
        self.num_bases = cfg.MODEL.ROI_RELATION_HEAD.HETSGG.N_BASES
        self.dim = cfg.MODEL.ROI_RELATION_HEAD.HETSGG.H_DIM
        self.score_update_step = cfg.MODEL.ROI_RELATION_HEAD.HETSGG.SCORE_UPDATE_STEP
        self.feat_update_step = cfg.MODEL.ROI_RELATION_HEAD.HETSGG.FEATURE_UPDATE_STEP
        self.geometry_feat_dim = 128
        self.hidden_dim = cfg.MODEL.ROI_RELATION_HEAD.HETSGG.H_DIM
        num_classes_obj = cfg.MODEL.ROI_BOX_HEAD.NUM_CLASSES
        num_classes_pred = cfg.MODEL.ROI_RELATION_HEAD.NUM_CLASSES
        
        labels_file = os.environ.get(
            "STAR_LABELS_FILE",
            os.path.join(os.environ.get("STAR_DATA_ROOT", "datasets"), "labels.json"),
        )
        self.vg_cat_dict = json.load(open(labels_file, 'r'))

        self.vg_map_arr = self.compute_category_mapping_array()

        if cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX:
            self.mode = 'predcls' if cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL else 'sgcls'
        else:
            self.mode = "sgdet"

        self.obj2rtype = {(i, j): self.n_ntypes*j+i for j in range(self.n_ntypes) for i in range(self.n_ntypes)}

        self.gt2pred = []

        self.pairwise_feature_extractor = PairwiseFeatureExtractor(cfg, in_channels)
        het_cfg = cfg.MODEL.ROI_RELATION_HEAD.HETSGG
        self.pooling_dim = self.pairwise_feature_extractor.pooling_dim
        self.global_mem_input_dim = getattr(cfg.MODEL.ROI_RELATION_HEAD, "GLOBAL_MEM_INPUT_DIM", 4096)
        # HetSGG final retained path: rmprelattn_gated_sendergmscore_patchcorr.
        # Keep alpha-init tensors and module shapes stable, but freeze the
        # semantic runtime behavior to the retained submission path so legacy
        # HetSGG ablation keys no longer change execution semantics here.
        self.hetsgg_final_variant = "rmprelattn_gated_sendergmscore_patchcorr"
        self.corridor_fuse_stage = "none"
        self.corridor_logit_fusion = "scalar"
        self.corridor_logit_alpha_init = float(getattr(het_cfg, "CORRIDOR_LOGIT_ALPHA_INIT", 0.05))
        self.corridor_edge_fusion = "scalar"
        self.corridor_edge_alpha_init = float(getattr(het_cfg, "CORRIDOR_EDGE_ALPHA_INIT", 0.05))
        self.object_side_gm_enable = False
        self.object_side_gm_fusion = "gated"
        self.sender_side_gm_enable = True
        self.sender_side_gm_fusion = "gated"
        self.sender_side_gm_score_only = True
        self.corridor_rmp_attn_enable = True
        self.corridor_rmp_attn_alpha_init = float(getattr(het_cfg, "CORRIDOR_RMP_ATTN_ALPHA_INIT", 0.05))
        self.corridor_rmp_rel_enable = True
        self.corridor_rmp_rel_fusion = "gated"
        self.corridor_rmp_rel_alpha_init = float(getattr(het_cfg, "CORRIDOR_RMP_REL_ALPHA_INIT", 0.05))

        self.rel_embedding = nn.Sequential(
            nn.Linear(self.pairwise_feature_extractor.pooling_dim, self.dim*2),
            nn.ReLU(True),
            nn.Linear(self.dim*2, self.dim),
            nn.ReLU(True) 
        )
        self.corridor_rel_embedding = nn.Sequential(
            nn.Linear(self.pairwise_feature_extractor.pooling_dim, self.dim*2),
            nn.ReLU(True),
            nn.Linear(self.dim*2, self.dim),
            nn.ReLU(True)
        )
        self.obj_embedding = nn.Sequential(
            nn.Linear(self.pairwise_feature_extractor.pooling_dim, self.dim*2),
            nn.ReLU(True),
            nn.Linear(self.dim*2, self.dim),
            nn.ReLU(True)
             
        )

        self.rel_classifier = build_classifier(self.hidden_dim, num_classes_pred)
        self.obj_classifier = build_classifier(self.hidden_dim, num_classes_obj)
        self.corridor_classifier = build_classifier(self.hidden_dim, num_classes_pred)
        self.object_gm_proj = nn.Sequential(
            nn.Linear(self.global_mem_input_dim, self.dim * 2),
            nn.ReLU(True),
            nn.Linear(self.dim * 2, self.dim),
            nn.ReLU(True),
        )
        self.object_gm_gate = nn.Linear(self.dim * 2, 1)
        self.sender_gm_proj = nn.Sequential(
            nn.Linear(self.global_mem_input_dim, self.dim * 2),
            nn.ReLU(True),
            nn.Linear(self.dim * 2, self.dim),
            nn.ReLU(True),
        )
        self.sender_gm_gate = nn.Linear(self.dim * 2, 1)
        alpha = min(max(self.corridor_logit_alpha_init, 1e-4), 1.0 - 1e-4)
        alpha_logit = np.log(alpha / (1.0 - alpha))
        self.corridor_logit_alpha = nn.Parameter(torch.tensor(alpha_logit, dtype=torch.float32))
        if self.corridor_logit_fusion == "gated":
            self.corridor_logit_gate = nn.Linear(self.dim * 2, 1)
        else:
            self.corridor_logit_gate = None
        edge_alpha = min(max(self.corridor_edge_alpha_init, 1e-4), 1.0 - 1e-4)
        edge_alpha_logit = np.log(edge_alpha / (1.0 - edge_alpha))
        self.corridor_edge_alpha = nn.Parameter(torch.tensor(edge_alpha_logit, dtype=torch.float32))
        if self.corridor_edge_fusion == "gated":
            self.corridor_edge_gate = nn.Linear(self.dim * 2, 1)
        else:
            self.corridor_edge_gate = None
        rmp_attn_alpha = min(max(self.corridor_rmp_attn_alpha_init, 1e-4), 1.0 - 1e-4)
        rmp_attn_alpha_logit = np.log(rmp_attn_alpha / (1.0 - rmp_attn_alpha))
        self.corridor_rmp_attn_alpha = nn.Parameter(torch.tensor(rmp_attn_alpha_logit, dtype=torch.float32))
        self.corridor_rmp_attn_bias = nn.Linear(self.dim, 2)
        rmp_rel_alpha = min(max(self.corridor_rmp_rel_alpha_init, 1e-4), 1.0 - 1e-4)
        rmp_rel_alpha_logit = np.log(rmp_rel_alpha / (1.0 - rmp_rel_alpha))
        self.corridor_rmp_rel_alpha = nn.Parameter(torch.tensor(rmp_rel_alpha_logit, dtype=torch.float32))
        if self.corridor_rmp_rel_fusion == "gated":
            self.corridor_rmp_rel_gate = nn.Linear(self.dim * 2, 1)
        else:
            self.corridor_rmp_rel_gate = None

        if self.feat_update_step > 0:
            self.rmp = RMPLayer(self.dim, self.dim, self.dim, self.dim, self.num_bases, self.n_reltypes, cfg=cfg)
       
        if self.score_update_step > 0:
            self.rmp_score = RMPLayer(num_classes_obj, num_classes_pred, num_classes_obj, num_classes_pred, num_bases=self.num_bases, num_relations=self.n_reltypes, cfg=cfg)

        self.init_classifier_weight()


    def init_classifier_weight(self):
        self.rel_classifier.reset_parameters()
        self.obj_classifier.reset_parameters()
        self.corridor_classifier.reset_parameters()
        nn.init.xavier_uniform_(self.object_gm_proj[0].weight)
        nn.init.constant_(self.object_gm_proj[0].bias, 0.0)
        nn.init.xavier_uniform_(self.object_gm_proj[2].weight)
        nn.init.constant_(self.object_gm_proj[2].bias, 0.0)
        nn.init.xavier_uniform_(self.object_gm_gate.weight)
        nn.init.constant_(self.object_gm_gate.bias, 2.0)
        nn.init.xavier_uniform_(self.sender_gm_proj[0].weight)
        nn.init.constant_(self.sender_gm_proj[0].bias, 0.0)
        nn.init.xavier_uniform_(self.sender_gm_proj[2].weight)
        nn.init.constant_(self.sender_gm_proj[2].bias, 0.0)
        nn.init.xavier_uniform_(self.sender_gm_gate.weight)
        nn.init.constant_(self.sender_gm_gate.bias, 2.0)
        if self.corridor_logit_gate is not None:
            nn.init.xavier_uniform_(self.corridor_logit_gate.weight)
            nn.init.constant_(self.corridor_logit_gate.bias, -2.0)
        if self.corridor_edge_gate is not None:
            nn.init.xavier_uniform_(self.corridor_edge_gate.weight)
            nn.init.constant_(self.corridor_edge_gate.bias, -2.0)
        nn.init.xavier_uniform_(self.corridor_rmp_attn_bias.weight)
        nn.init.constant_(self.corridor_rmp_attn_bias.bias, 0.0)
        if self.corridor_rmp_rel_gate is not None:
            nn.init.xavier_uniform_(self.corridor_rmp_rel_gate.weight)
            nn.init.constant_(self.corridor_rmp_rel_gate.bias, -2.0)

    def _load_global_memory(self, proposals, ref_tensor, enable_flag, proj_layer):
        if not enable_flag:
            feat = torch.zeros((ref_tensor.shape[0], self.dim), device=ref_tensor.device, dtype=ref_tensor.dtype)
            valid = torch.zeros((ref_tensor.shape[0],), device=ref_tensor.device, dtype=torch.bool)
            return feat, valid

        disable_gm_cfg = bool(getattr(self.cfg.MODEL.ROI_RELATION_HEAD, "DISABLE_GLOBAL_MEMORY", False))
        disable_gm_prop = bool(proposals and proposals[0].has_field("disable_global_memory"))
        if disable_gm_cfg or disable_gm_prop or not (proposals and proposals[0].has_field("global_memory")):
            feat = torch.zeros((ref_tensor.shape[0], self.dim), device=ref_tensor.device, dtype=ref_tensor.dtype)
            valid = torch.zeros((ref_tensor.shape[0],), device=ref_tensor.device, dtype=torch.bool)
            return feat, valid

        gmem = torch.cat([proposal.get_field("global_memory") for proposal in proposals], dim=0).to(
            device=ref_tensor.device,
            dtype=ref_tensor.dtype,
        )
        if gmem.dim() != 2 or gmem.size(1) != self.global_mem_input_dim:
            feat = torch.zeros((ref_tensor.shape[0], self.dim), device=ref_tensor.device, dtype=ref_tensor.dtype)
            valid = torch.zeros((ref_tensor.shape[0],), device=ref_tensor.device, dtype=torch.bool)
            return feat, valid

        if proposals and proposals[0].has_field("global_memory_valid"):
            valid = torch.cat([proposal.get_field("global_memory_valid") for proposal in proposals], dim=0).to(
                device=ref_tensor.device
            ).view(-1).bool()
        else:
            valid = (gmem.abs().sum(dim=1) > 0)

        feat = proj_layer(gmem)
        feat = feat * valid.to(dtype=feat.dtype).unsqueeze(1)
        return feat, valid

    def _load_object_side_global_memory(self, proposals, ref_tensor):
        return self._load_global_memory(
            proposals,
            ref_tensor,
            self.object_side_gm_enable,
            self.object_gm_proj,
        )

    def _load_sender_side_global_memory(self, proposals, ref_tensor):
        return self._load_global_memory(
            proposals,
            ref_tensor,
            self.sender_side_gm_enable,
            self.sender_gm_proj,
        )

    def _fuse_local_with_aux(self, local_feat, aux_feat, valid_mask, fusion_mode, gate_layer):
        if aux_feat is None or valid_mask is None:
            return local_feat
        valid_f = valid_mask.to(dtype=local_feat.dtype).unsqueeze(1)
        if fusion_mode == "add":
            return local_feat + aux_feat * valid_f
        if fusion_mode == "replace":
            return local_feat * (1.0 - valid_f) + aux_feat * valid_f

        gate = torch.sigmoid(gate_layer(torch.cat((local_feat, aux_feat), dim=-1)))
        gate = gate * valid_f + (1.0 - valid_f)
        return gate * local_feat + (1.0 - gate) * aux_feat

    def _fuse_object_side_anchor(self, local_feat, aux_feat, valid_mask):
        return self._fuse_local_with_aux(
            local_feat,
            aux_feat,
            valid_mask,
            self.object_side_gm_fusion,
            self.object_gm_gate,
        )

    def _fuse_sender_side_anchor(self, local_feat, aux_feat, valid_mask):
        return self._fuse_local_with_aux(
            local_feat,
            aux_feat,
            valid_mask,
            self.sender_side_gm_fusion,
            self.sender_gm_gate,
        )

    def _apply_corridor_edge_residual(self, ef, corridor_edge, corridor_weight):
        if (
            corridor_edge is None
            or self.corridor_fuse_stage != "post_rmp_edge"
            or ef.numel() == 0
        ):
            return ef

        corridor_hidden = self.corridor_rel_embedding(corridor_edge)
        if self.corridor_edge_fusion == "add":
            return ef + float(corridor_weight) * corridor_hidden

        alpha = torch.sigmoid(self.corridor_edge_alpha).to(
            device=ef.device,
            dtype=ef.dtype,
        )
        if self.corridor_edge_fusion == "gated" and self.corridor_edge_gate is not None:
            gate_input = torch.cat((ef, corridor_hidden), dim=-1)
            gate = torch.sigmoid(self.corridor_edge_gate(gate_input)).to(dtype=ef.dtype)
            return ef + float(corridor_weight) * alpha * gate * corridor_hidden

        return ef + float(corridor_weight) * alpha * corridor_hidden

    def _build_corridor_rmp_attn_bias(self, corridor_hidden, corridor_weight):
        if (
            corridor_hidden is None
            or not self.corridor_rmp_attn_enable
            or corridor_hidden.numel() == 0
        ):
            return None

        alpha = torch.sigmoid(self.corridor_rmp_attn_alpha).to(
            device=corridor_hidden.device,
            dtype=corridor_hidden.dtype,
        )
        return float(corridor_weight) * alpha * self.corridor_rmp_attn_bias(corridor_hidden)

    def _apply_corridor_rmp_rel_residual(self, ef, corridor_hidden, corridor_weight):
        if (
            corridor_hidden is None
            or not self.corridor_rmp_rel_enable
            or ef.numel() == 0
        ):
            return ef

        if self.corridor_rmp_rel_fusion == "add":
            return ef + float(corridor_weight) * corridor_hidden

        alpha = torch.sigmoid(self.corridor_rmp_rel_alpha).to(
            device=ef.device,
            dtype=ef.dtype,
        )
        if self.corridor_rmp_rel_fusion == "gated" and self.corridor_rmp_rel_gate is not None:
            gate_input = torch.cat((ef, corridor_hidden), dim=-1)
            gate = torch.sigmoid(self.corridor_rmp_rel_gate(gate_input)).to(dtype=ef.dtype)
            return ef + float(corridor_weight) * alpha * gate * corridor_hidden

        return ef + float(corridor_weight) * alpha * corridor_hidden

    def _apply_corridor_logits(self, pred_class_logits, ef, corridor_edge, corridor_weight):
        if (
            corridor_edge is None
            or self.corridor_fuse_stage != "post_logits"
            or self.corridor_fuse_stage in {"none", "off", "disable", "disabled"}
            or pred_class_logits.numel() == 0
        ):
            return pred_class_logits

        corridor_hidden = self.corridor_rel_embedding(corridor_edge)
        corridor_logits = self.corridor_classifier(corridor_hidden)
        if self.corridor_logit_fusion == "add":
            return pred_class_logits + float(corridor_weight) * corridor_logits

        alpha = torch.sigmoid(self.corridor_logit_alpha).to(
            device=pred_class_logits.device,
            dtype=pred_class_logits.dtype,
        )
        if self.corridor_logit_fusion == "gated" and self.corridor_logit_gate is not None:
            gate_input = torch.cat((ef, corridor_hidden), dim=-1)
            gate = torch.sigmoid(self.corridor_logit_gate(gate_input)).to(dtype=pred_class_logits.dtype)
            return pred_class_logits + float(corridor_weight) * alpha * gate * corridor_logits

        return pred_class_logits + float(corridor_weight) * alpha * corridor_logits


    def compute_category_mapping_array(self):
        key = list(self.vg_cat_dict['labelidx_to_catidx'].keys())
        value = list(self.vg_cat_dict['labelidx_to_catidx'].values())
        vg_map_arr = np.array([key, value], dtype = int).transpose()
        vg_map_arr = np.array(vg_map_arr[np.argsort(vg_map_arr[:,0])])
        return torch.LongTensor(vg_map_arr).cuda()


    def forward(self,      
        inst_features,
        rel_union_features,
        proposals,
        rel_pair_inds,
        corridor_features=None,
        corridor_fusion_mode="add",
        corridor_weight=1.0,
        rel_gt_binarys=None,
        logger=None, is_training=True):

        nf, ef = self.pairwise_feature_extractor( 
            inst_features,
            rel_union_features,
            proposals,
            rel_pair_inds,
        )

        corridor_edge = None
        corridor_hidden = None
        if corridor_features is not None:
            corridor_edge = corridor_features
            if self.pairwise_feature_extractor.rel_feat_dim_not_match:
                corridor_edge = self.pairwise_feature_extractor.rel_feature_up_dim(corridor_edge)
            corridor_hidden = self.corridor_rel_embedding(corridor_edge)
        
        g_rel, etype_rel, etype_rel_inv = self._get_map_idxs(proposals, rel_pair_inds, is_training)


        edge_type_list = [etype_rel, etype_rel_inv]

        nf = self.obj_embedding(nf) # Node Feature
        ef = self.rel_embedding(ef) # Edge Feature
        ef = self._apply_corridor_rmp_rel_residual(
            ef,
            corridor_hidden,
            corridor_weight,
        )
        object_gm_feat, object_gm_valid = self._load_object_side_global_memory(proposals, nf)
        if self.object_side_gm_enable:
            nf = self._fuse_object_side_anchor(nf, object_gm_feat, object_gm_valid)
        sender_gm_feat, sender_gm_valid = self._load_sender_side_global_memory(proposals, nf)
        corridor_attn_bias = self._build_corridor_rmp_attn_bias(
            corridor_hidden,
            corridor_weight,
        )

        for _ in range(self.feat_update_step):
            sender_nf = None
            sender_attn_nf = None
            if self.sender_side_gm_enable:
                fused_sender_nf = self._fuse_sender_side_anchor(nf, sender_gm_feat, sender_gm_valid)
                if self.sender_side_gm_score_only:
                    sender_attn_nf = fused_sender_nf
                else:
                    sender_nf = fused_sender_nf
            nf, ef = self.rmp(
                g_rel,
                nf,
                ef,
                edge_type_list,
                sender_nf=sender_nf,
                sender_attn_nf=sender_attn_nf,
                corridor_attn_bias=corridor_attn_bias,
            )
            nf = F.elu(nf)
            ef = F.elu(ef)

        ef_for_pred = self._apply_corridor_edge_residual(
            ef,
            corridor_edge,
            corridor_weight,
        )

        # Relationship Classifier
        pred_class_logits = self.rel_classifier(ef_for_pred)
        obj_class_logits = self.obj_classifier(nf)

        # Logit Layer
        for _ in range(self.score_update_step):
            obj_class_logits, pred_class_logits = self.rmp_score(g_rel, obj_class_logits, pred_class_logits, edge_type_list)
            obj_class_logits = F.elu(obj_class_logits)
            pred_class_logits = F.elu(pred_class_logits)

        pred_class_logits = self._apply_corridor_logits(
            pred_class_logits,
            ef,
            corridor_edge,
            corridor_weight,
        )

        return obj_class_logits, pred_class_logits


    def spatial_embedding(self, proposals):
        """
        Compute the Spatial Information for each proposal
        """
        pos_embed = []
        for proposal in proposals:
            pos_embed.append(encode_box_info([proposals,]))
        pos_embed = torch.cat(pos_embed)
        return pos_embed


    def _get_map_idxs(self, proposals, rel_pair_inds, is_training):

        offset = 0
        rel_inds = []

        edge_types = []
        edge_types_inv = []
        
        for proposal, rel_pair_ind in zip(proposals, rel_pair_inds):

            # Generate Graph
            rel_ind_i = rel_pair_ind.detach().clone()
            rel_ind_i += offset
            rel_inds.append(rel_ind_i)

            # Get Node Type for each entity
            if self.mode in ['sgcls', 'sgdet']:
                proposal_category = proposal.extra_fields['category_scores'].max(1)[1].detach()
            else:
                proposal_category = self.vg_map_arr[proposal.extra_fields['labels'].long(), 1]
            

            edge_type = torch.LongTensor([self.obj2rtype[(s.item(),d.item())] for (s, d) in proposal_category[rel_ind_i.detach()-offset]])
            edge_type_inv = torch.LongTensor([self.obj2rtype[(d.item(), s.item())] for (s, d) in proposal_category[rel_ind_i.detach()-offset]])

            edge_types.append(edge_type)
            edge_types_inv.append(edge_type_inv)

            offset += len(proposal)

        rel_inds = torch.cat(rel_inds, 0).T
       
        edge_types = torch.cat(edge_types).cuda()
        edge_types_inv = torch.cat(edge_types_inv).cuda()

        return rel_inds, edge_types, edge_types_inv


class RMPLayer(MessagePassing):

    def __init__(self, node_in_channels, edge_in_channels, node_out_channels, edge_out_channels, num_bases, num_relations, cfg, bias=False):
        super(RMPLayer, self).__init__()

        self.node_in_channels = node_in_channels
        self.edge_in_channels = edge_in_channels
        self.node_out_channels = node_out_channels
        self.edge_out_channels = edge_out_channels
        self.bias = bias

        self.num_relations = num_relations
        self.num_bases = num_bases
        self.n_ntypes = int(sqrt(self.num_relations))

        self.obj2rtype = {(i, j): self.n_ntypes*j+i for j in range(self.n_ntypes) for i in range(self.n_ntypes)}
        self.rtype2obj = dict(zip(self.obj2rtype.values(), self.obj2rtype.keys()))

        # Check Dimension
        self.sub2rel_basis = nn.Parameter(torch.Tensor(num_bases, node_in_channels, edge_out_channels))
        self.sub2rel_att =  nn.Parameter(torch.Tensor(num_relations, num_bases))

        self.entity2rel_attn = nn.Linear(edge_out_channels, 1, bias = False)

        
        self.obj2rel_basis = nn.Parameter(torch.Tensor(num_bases, node_in_channels, edge_out_channels))
        self.obj2rel_att =  nn.Parameter(torch.Tensor(num_relations, num_bases)) 

        self.rel2obj_basis = nn.Parameter(torch.Tensor(num_bases, edge_in_channels, node_out_channels))
        self.rel2obj_att = nn.Parameter(torch.Tensor(num_relations, num_bases))
        self.rel2obj_attn = nn.ModuleList([nn.Linear(node_out_channels, 1) for _ in range(self.num_relations)])
        
        self.rel2sub_basis = nn.Parameter(torch.Tensor(num_bases, edge_in_channels, node_out_channels))
        self.rel2sub_att = nn.Parameter(torch.Tensor(num_relations, num_bases))
        self.rel2sub_attn = nn.ModuleList([nn.Linear(node_out_channels, 1) for _ in range(self.num_relations)])

        self.reset_parameters()


    def reset_parameters(self):
        
        layers = [self.sub2rel_basis.data, self.sub2rel_att,
                    self.obj2rel_basis.data, self.obj2rel_att,
                    self.rel2sub_basis.data, self.rel2sub_att,
                    self.rel2obj_basis.data, self.rel2obj_att,
                    self.entity2rel_attn.weight.data
                    ]

        for layer in layers:
            nn.init.xavier_uniform_(layer)

        if self.bias:

            biases = [self.sub2rel_bias, self.obj2rel_bias, self.rel2sub_bias, self.rel2obj_bias, self.skip_bias]

            for bias in biases:
                stdv = 1. / sqrt(bias.shape[0])
                bias.data.uniform_(-stdv, stdv)
            

    def forward(
        self,
        edge_index,
        nf,
        ef,
        edge_type_list,
        size=None,
        sender_nf=None,
        sender_attn_nf=None,
        corridor_attn_bias=None,
    ):

        return self.propagate(
            edge_index,
            nf,
            ef,
            edge_type_list,
            sender_nf=sender_nf,
            sender_attn_nf=sender_attn_nf,
            corridor_attn_bias=corridor_attn_bias,
        )



    def message(self, edgeindex_i, x_i, x_j, x_ij, edge_type, message_type):
        
        edge_mask = torch.zeros((edge_type.size(0), self.num_relations)).cuda()
        for i in range(self.num_relations):
            edge_mask[:, i] += (edge_type == i).float().cuda()
            
        if message_type == 'sub2rel':

            W = torch.matmul(self.sub2rel_att, self.sub2rel_basis.view(self.num_bases, -1))
            W = W.view(self.num_relations, self.node_in_channels, self.edge_out_channels)

            src_feat = torch.mul(x_j.unsqueeze(2), edge_mask.unsqueeze(1))
            message = src_feat

            Message = []
            for rel in range(self.num_relations):
                W_r = W[rel, ...]
                m_r = torch.matmul(message[..., rel], W_r)
                Message.append(m_r)

        elif message_type == 'obj2rel':
            W = torch.matmul(self.obj2rel_att, self.obj2rel_basis.view(self.num_bases, -1))
            W = W.view(self.num_relations, self.node_in_channels, self.edge_out_channels)

            src_feat = torch.mul(x_j.unsqueeze(2), edge_mask.unsqueeze(1))
            message = src_feat

            Message = []
            for rel in range(self.num_relations):
                W_r = W[rel, ...]
                m_r = torch.matmul(message[..., rel], W_r)

                Message.append(m_r)  
            

        elif message_type == 'rel2sub':
            W = torch.matmul(self.rel2sub_att, self.rel2sub_basis.view(self.num_bases, -1))
            W = W.view(self.num_relations, self.edge_in_channels, self.node_out_channels)

            src_feat = torch.mul(x_ij.unsqueeze(2), edge_mask.unsqueeze(1))
            message = src_feat
            Message = []
            for rel in range(self.num_relations):
                W_r = W[rel, ...]
                m_r = torch.matmul(message[..., rel], W_r)
                eij_r = F.leaky_relu(self.rel2sub_attn[rel](m_r))
                eij_r += (edge_mask[:, rel, None]-1) * 1e8
                alpha_ij_r = self.softmax(eij_r, edgeindex_i)
                alpha_ij_r *= edge_mask[:, rel, None]
                Message.append(alpha_ij_r*m_r)
        elif message_type == 'rel2obj':
            W = torch.matmul(self.rel2obj_att, self.rel2obj_basis.view(self.num_bases, -1))
            W = W.view(self.num_relations, self.edge_in_channels, self.node_out_channels)

            src_feat = torch.mul(x_ij.unsqueeze(2), edge_mask.unsqueeze(1))
            message = src_feat
            Message = []
            for rel in range(self.num_relations):
                W_r = W[rel, ...]
                m_r = torch.matmul(message[..., rel], W_r)
                eij_r = F.leaky_relu(self.rel2obj_attn[rel](m_r))
                eij_r += (edge_mask[:, rel, None]-1) * 1e8
                alpha_ij_r = self.softmax(eij_r, edgeindex_i)
                alpha_ij_r *= edge_mask[:, rel, None]
                Message.append(alpha_ij_r*m_r)

        return torch.stack(Message, -1)



    def aggregate(self, inputs: Tensor, index: Tensor,
                  ptr = None,
                  dim_size = None) -> Tensor:
        if ptr is not None:
            ptr = self.expand_left(ptr, dim=self.node_dim, dims=inputs.dim())
            return segment_csr(inputs, ptr, reduce=self.aggr)
        else:
            return scatter(inputs, index, dim=self.node_dim, dim_size=dim_size, reduce = 'sum')

    def expand_left(self, src: torch.Tensor, dim: int, dims: int) -> torch.Tensor:
        for _ in range(dims + dim if dim < 0 else dim):
            src = src.unsqueeze(0)
        return src


    def propagate(
        self,
        edge_index,
        nf,
        ef,
        edge_type_list,
        size=None,
        sender_nf=None,
        sender_attn_nf=None,
        corridor_attn_bias=None,
    ):
        size = self.__check_input__(edge_index, size)
   
        # Define dst(i) and src (j)
        x_i = nf[edge_index[1, :]]; x_j=nf[edge_index[0, :]]; x_ij=ef

        sender_value_source = nf if sender_nf is None else sender_nf
        sender_score_source = sender_value_source if sender_attn_nf is None else sender_attn_nf
        sub2rel_x_j = sender_value_source[edge_index[0, :]]
        obj2rel_x_j = sender_value_source[edge_index[1, :]]

        edge_type_rel, edge_type_rel_inv = edge_type_list

        # Generate Relation Embedding
        sub2rel_msg = torch.sum(self.message(edge_index[1, :], None, sub2rel_x_j, x_ij, edge_type_rel, 'sub2rel'), -1)
        obj2rel_msg = torch.sum(self.message(edge_index[0, :], None, obj2rel_x_j, x_ij, edge_type_rel_inv, 'obj2rel') , -1)

        if sender_attn_nf is None:
            sub2rel_score_msg = sub2rel_msg
            obj2rel_score_msg = obj2rel_msg
        else:
            sub2rel_score_x_j = sender_score_source[edge_index[0, :]]
            obj2rel_score_x_j = sender_score_source[edge_index[1, :]]
            sub2rel_score_msg = torch.sum(
                self.message(edge_index[1, :], None, sub2rel_score_x_j, x_ij, edge_type_rel, 'sub2rel'),
                -1,
            )
            obj2rel_score_msg = torch.sum(
                self.message(edge_index[0, :], None, obj2rel_score_x_j, x_ij, edge_type_rel_inv, 'obj2rel'),
                -1,
            )

        # Relation Proposal Update
        sub2rel_score = self.entity2rel_attn(sub2rel_score_msg)
        obj2rel_score = self.entity2rel_attn(obj2rel_score_msg)
        entity_cat_msg = torch.cat([sub2rel_score, obj2rel_score], 1)
        if corridor_attn_bias is not None:
            entity_cat_msg = entity_cat_msg + corridor_attn_bias.to(
                device=entity_cat_msg.device,
                dtype=entity_cat_msg.dtype,
            )
        entity_cat_msg = F.leaky_relu(entity_cat_msg)
        entity_score = torch.softmax(entity_cat_msg, 1)
        msg = sub2rel_msg * entity_score[:,0].view(-1,1) + obj2rel_msg * entity_score[:,1].view(-1,1)
        rel_embedding = x_ij + msg
        
        sub_msg = self.message(edge_index[0, :], x_i, None, rel_embedding, edge_type_rel_inv, 'rel2sub')
        obj_msg = self.message(edge_index[1, :], x_j, None, rel_embedding, edge_type_rel, 'rel2obj')

        # Aggregate
        node_mask_sub = torch.zeros((nf.size(0), self.num_relations)).cuda()
        node_mask_obj = torch.zeros((nf.size(0), self.num_relations)).cuda()
        sub_agg = []
        obj_agg = []

        for rel in range(self.num_relations):
            sub_agg.append(self.aggregate(sub_msg[..., rel], index = edge_index[0, :], ptr= None, dim_size=nf.size(0)))
            obj_agg.append(self.aggregate(obj_msg[..., rel], index = edge_index[1, :], ptr= None, dim_size=nf.size(0)))
            node_mask_sub[:, rel] += self.aggregate((edge_type_rel_inv == rel).float()[..., None], index=edge_index[0, :], ptr=None, dim_size=nf.size(0)).squeeze()
            node_mask_obj[:, rel] += self.aggregate((edge_type_rel == rel).float()[..., None], index=edge_index[1, :], ptr=None, dim_size=nf.size(0)).squeeze()
       
        node_mask_sub_gt = node_mask_sub.gt(0).float()
        node_mask_obj_gt = node_mask_obj.gt(0).float()

        sub_agg = torch.stack(sub_agg, -1)
        obj_agg = torch.stack(obj_agg, -1)
        

        node_mask_sub_sum = node_mask_sub_gt.sum(1).view(-1,1)
        node_mask_sub_sum[node_mask_sub_sum == 0.0] = 1.0
        node_mask_obj_sum = node_mask_obj_gt.sum(1).view(-1,1)
        node_mask_obj_sum[node_mask_obj_sum == 0.0] = 1.0
        sub_agg = torch.sum(sub_agg, -1) / node_mask_sub_sum
        obj_agg = torch.sum(obj_agg, -1) / node_mask_obj_sum

        # Update
        node_embedding = nf + (sub_agg + obj_agg)/2

        return node_embedding, rel_embedding


    def maybe_num_nodes(self, edge_index, num_nodes=None):
        if num_nodes is not None:
            return num_nodes
        elif isinstance(edge_index, Tensor):
            return int(edge_index.max()) + 1 if edge_index.numel() > 0 else 0
        else:
            return max(edge_index.size(0), edge_index.size(1))


    def softmax(self, src: Tensor, index= None,
            ptr = None, num_nodes = None,
            dim: int = 0) -> Tensor:
   
        if ptr is not None:
            dim = dim + src.dim() if dim < 0 else dim
            size = ([1] * dim) + [-1]
            ptr = ptr.view(size)
            src_max = gather_csr(segment_csr(src, ptr, reduce='max'), ptr)
            out = (src - src_max).exp()
            out_sum = gather_csr(segment_csr(out, ptr, reduce='sum'), ptr)
        elif index is not None:
            N = self.maybe_num_nodes(index, num_nodes)
            src_max = scatter(src, index, dim, dim_size=N, reduce='max')
            src_max = src_max.index_select(dim, index)
            out = (src - src_max).exp()
            out_sum = scatter(out, index, dim, dim_size=N, reduce='sum')
            out_sum = out_sum.index_select(dim, index)
        else:
            raise NotImplementedError

        return out / (out_sum + 1e-16)

    def __repr__(self):
        return '{}({}, {}, num_relations={})'.format(
            self.__class__.__name__, self.in_channels, self.out_channels,
            self.num_relations)
