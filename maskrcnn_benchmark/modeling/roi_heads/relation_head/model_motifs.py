# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
from maskrcnn_benchmark.modeling import registry
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import PackedSequence
from torch.nn import functional as F
from maskrcnn_benchmark.modeling.utils import cat
from .utils_motifs import obj_edge_vectors, center_x, sort_by_score, to_onehot, get_dropout_mask, nms_overlaps, encode_box_info
from .utils_motifs import encode_orientedbox_info
from .utils_relation import nms_overlaps_rotated


class SafeBatchNorm1d(nn.BatchNorm1d):
    """
    Drop-in replacement for BatchNorm1d that avoids crashing when the effective
    batch size is 1 during training (e.g., a patch contains only one object).

    For N==1 in training mode, it falls back to inference-style normalization
    using running stats (i.e., no batch-stat computation).
    """

    def forward(self, input):
        if self.training and input.dim() >= 2:
            values_per_channel = input.numel() // input.size(1)
            if values_per_channel <= 1:
                if self.running_mean is None or self.running_var is None:
                    return input
                return F.batch_norm(
                    input,
                    self.running_mean,
                    self.running_var,
                    self.weight,
                    self.bias,
                    False,
                    self.momentum if self.momentum is not None else 0.0,
                    self.eps,
                )
        return super().forward(input)
class FrequencyBias(nn.Module):
    """
    The goal of this is to provide a simplified way of computing
    P(predicate | obj1, obj2, img).
    """

    def __init__(self, cfg, statistics, eps=1e-3):
        super(FrequencyBias, self).__init__()
        pred_dist = statistics['pred_dist'].float()
        assert pred_dist.size(0) == pred_dist.size(1)

        self.num_objs = pred_dist.size(0)
        self.num_rels = pred_dist.size(2)
        pred_dist = pred_dist.view(-1, self.num_rels)

        self.obj_baseline = nn.Embedding(self.num_objs*self.num_objs, self.num_rels)
        with torch.no_grad():
            self.obj_baseline.weight.copy_(pred_dist, non_blocking=True)

    def index_with_labels(self, labels):
        """
        :param labels: [batch_size, 2] 
        :return: 
        """
        return self.obj_baseline(labels[:, 0] * self.num_objs + labels[:, 1])

    def index_with_probability(self, pair_prob):
        """
        :param labels: [batch_size, num_obj, 2] 
        :return: 
        """
        batch_size, num_obj, _ = pair_prob.shape

        joint_prob = pair_prob[:,:,0].contiguous().view(batch_size, num_obj, 1) * pair_prob[:,:,1].contiguous().view(batch_size, 1, num_obj)

        return joint_prob.view(batch_size, num_obj*num_obj)  @ self.obj_baseline.weight

    def forward(self, labels):
        # implement through index_with_labels
        return self.index_with_labels(labels)


class DecoderRNN(nn.Module):
    def __init__(self, config, obj_classes, embed_dim, inputs_dim, hidden_dim, rnn_drop):
        super(DecoderRNN, self).__init__()
        self.cfg = config
        self.obj_classes = obj_classes
        self.embed_dim = embed_dim

        obj_embed_vecs = obj_edge_vectors(['start'] + self.obj_classes, wv_dir=self.cfg.GLOVE_DIR, wv_dim=embed_dim)
        self.obj_embed = nn.Embedding(len(self.obj_classes)+1, embed_dim)
        with torch.no_grad():
            self.obj_embed.weight.copy_(obj_embed_vecs, non_blocking=True)

        self.hidden_size = hidden_dim
        self.inputs_dim = inputs_dim
        self.input_size = self.inputs_dim + self.embed_dim
        self.nms_thresh = self.cfg.TEST.RELATION.LATER_NMS_PREDICTION_THRES
        self.rnn_drop=rnn_drop

        self.input_linearity = torch.nn.Linear(self.input_size, 6 * self.hidden_size, bias=True)
        self.state_linearity = torch.nn.Linear(self.hidden_size, 5 * self.hidden_size, bias=True)
        self.out_obj = nn.Linear(self.hidden_size, len(self.obj_classes))
        
        self.init_parameters()

    def init_parameters(self):
        # Use sensible default initializations for parameters.
        with torch.no_grad():
            torch.nn.init.constant_(self.state_linearity.bias, 0.0)
            torch.nn.init.constant_(self.input_linearity.bias, 0.0)

    def lstm_equations(self, timestep_input, previous_state, previous_memory, dropout_mask=None):
        """
        Does the hairy LSTM math
        :param timestep_input:
        :param previous_state:
        :param previous_memory:
        :param dropout_mask:
        :return:
        """
        # Do the projections for all the gates all at once.
        projected_input = self.input_linearity(timestep_input)
        projected_state = self.state_linearity(previous_state)

        # Main LSTM equations using relevant chunks of the big linear
        # projections of the hidden state and inputs.
        input_gate = torch.sigmoid(projected_input[:, 0 * self.hidden_size:1 * self.hidden_size] +
                                   projected_state[:, 0 * self.hidden_size:1 * self.hidden_size])
        forget_gate = torch.sigmoid(projected_input[:, 1 * self.hidden_size:2 * self.hidden_size] +
                                    projected_state[:, 1 * self.hidden_size:2 * self.hidden_size])
        memory_init = torch.tanh(projected_input[:, 2 * self.hidden_size:3 * self.hidden_size] +
                                 projected_state[:, 2 * self.hidden_size:3 * self.hidden_size])
        output_gate = torch.sigmoid(projected_input[:, 3 * self.hidden_size:4 * self.hidden_size] +
                                    projected_state[:, 3 * self.hidden_size:4 * self.hidden_size])
        memory = input_gate * memory_init + forget_gate * previous_memory
        timestep_output = output_gate * torch.tanh(memory)

        highway_gate = torch.sigmoid(projected_input[:, 4 * self.hidden_size:5 * self.hidden_size] +
                                         projected_state[:, 4 * self.hidden_size:5 * self.hidden_size])
        highway_input_projection = projected_input[:, 5 * self.hidden_size:6 * self.hidden_size]
        timestep_output = highway_gate * timestep_output + (1 - highway_gate) * highway_input_projection

        # Only do dropout if the dropout prob is > 0.0 and we are in training mode.
        if dropout_mask is not None and self.training:
            timestep_output = timestep_output * dropout_mask
        return timestep_output, memory

    def forward(self, inputs, initial_state=None, labels=None, boxes_for_nms=None,OBB=  None):
        if not isinstance(inputs, PackedSequence):
            raise ValueError('inputs must be PackedSequence but got %s' % (type(inputs)))

        assert isinstance(inputs, PackedSequence)
        sequence_tensor, batch_lengths, _, _ = inputs
        batch_size = batch_lengths[0]

        # We're just doing an LSTM decoder here so ignore states, etc
        if initial_state is None:
            previous_memory = sequence_tensor.new().resize_(batch_size, self.hidden_size).fill_(0)
            previous_state = sequence_tensor.new().resize_(batch_size, self.hidden_size).fill_(0)
        else:
            assert len(initial_state) == 2
            previous_memory = initial_state[1].squeeze(0)
            previous_state = initial_state[0].squeeze(0)

        previous_obj_embed = self.obj_embed.weight[0, None].expand(batch_size, self.embed_dim)

        if self.rnn_drop > 0.0:
            dropout_mask = get_dropout_mask(self.rnn_drop, previous_memory.size(), previous_memory.device)
        else:
            dropout_mask = None

        # Only accumulating label predictions here, discarding everything else
        out_dists = []
        out_commitments = []

        end_ind = 0
        for i, l_batch in enumerate(batch_lengths):
            start_ind = end_ind
            end_ind = end_ind + l_batch

            if previous_memory.size(0) != l_batch:
                previous_memory = previous_memory[:l_batch]
                previous_state = previous_state[:l_batch]
                previous_obj_embed = previous_obj_embed[:l_batch]
                if dropout_mask is not None:
                    dropout_mask = dropout_mask[:l_batch]

            timestep_input = torch.cat((sequence_tensor[start_ind:end_ind], previous_obj_embed), 1)

            previous_state, previous_memory = self.lstm_equations(timestep_input, previous_state,
                                                                  previous_memory, dropout_mask=dropout_mask)

            pred_dist = self.out_obj(previous_state)
            out_dists.append(pred_dist)

            if self.training:
                labels_to_embed = labels[start_ind:end_ind].clone()
                labels_to_embed = labels_to_embed.long()
                # Whenever labels are 0 set input to be our max prediction
                nonzero_pred = pred_dist[:, 1:].max(1)[1] + 1
                is_bg = (labels_to_embed == 0).nonzero()
                # is_bg = (labels_to_embed == 0).nonzero(as_tuple=True)[0]
                if is_bg.dim() > 0:
                    labels_to_embed[is_bg.squeeze(1)] = nonzero_pred[is_bg.squeeze(1)]
                out_commitments.append(labels_to_embed)
                previous_obj_embed = self.obj_embed(labels_to_embed+1)
            else:
                assert l_batch == 1
                out_dist_sample = F.softmax(pred_dist, dim=1)
                best_ind = out_dist_sample[:, 1:].max(1)[1] + 1
                out_commitments.append(best_ind)
                previous_obj_embed = self.obj_embed(best_ind+1)

        # Do NMS here as a post-processing step
        if boxes_for_nms is not None and not self.training:
            if OBB:
                is_overlap = nms_overlaps_rotated(boxes_for_nms).view(
                    boxes_for_nms.size(0), boxes_for_nms.size(0), boxes_for_nms.size(1)
                ).cpu().numpy() >= self.nms_thresh
            else:
                is_overlap = nms_overlaps(boxes_for_nms).view(
                    boxes_for_nms.size(0), boxes_for_nms.size(0), boxes_for_nms.size(1)
                ).cpu().numpy() >= self.nms_thresh

            out_dists_sampled = F.softmax(torch.cat(out_dists,0), 1).cpu().numpy()
            out_dists_sampled[:,0] = 0

            out_commitments = out_commitments[0].new(len(out_commitments)).fill_(0)

            for i in range(out_commitments.size(0)):
                box_ind, cls_ind = np.unravel_index(out_dists_sampled.argmax(), out_dists_sampled.shape)
                out_commitments[int(box_ind)] = int(cls_ind)
                out_dists_sampled[is_overlap[box_ind,:,cls_ind], cls_ind] = 0.0
                out_dists_sampled[box_ind] = -1.0 # This way we won't re-sample

            out_commitments = out_commitments
        else:
            out_commitments = torch.cat(out_commitments, 0)

        return torch.cat(out_dists, 0), out_commitments


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence, pad_packed_sequence, pack_padded_sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence



class LSTMContext(nn.Module):
    """
    Modified from neural-motifs to encode contexts for each objects
    + Global position embedding (global_norm_bbox)
    + Global memory embedding (global_memory, default 4096-dim)
    + Edge-side gating to handle "visual vacuum"

    【关键修正】
    - 当 proposals 不带 global_memory（或显式禁用）时：
      1) 不走 global_mem_embed_layer / mem_to_obj / edge_mem_gate（彻底跳过记忆分支，避免 bias 影响兜底）
      2) 仍然补一个全 0 的 global_mem_feat 参与拼接以保持维度一致
      3) x_fused = x
    """

    def __init__(self, config, obj_classes, rel_classes, in_channels):
        super(LSTMContext, self).__init__()
        self.cfg = config
        self.obj_classes = obj_classes
        self.rel_classes = rel_classes
        self.num_obj_classes = len(obj_classes)

        # mode
        if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX:
            if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
                self.mode = 'predcls'
            else:
                self.mode = 'sgcls'
        else:
            self.mode = 'sgdet'

        # word embedding
        self.embed_dim = self.cfg.MODEL.ROI_RELATION_HEAD.EMBED_DIM
        obj_embed_vecs = obj_edge_vectors(self.obj_classes, wv_dir=self.cfg.GLOVE_DIR, wv_dim=self.embed_dim)
        self.obj_embed1 = nn.Embedding(self.num_obj_classes, self.embed_dim)
        self.obj_embed2 = nn.Embedding(self.num_obj_classes, self.embed_dim)
        with torch.no_grad():
            self.obj_embed1.weight.copy_(obj_embed_vecs, non_blocking=True)
            self.obj_embed2.weight.copy_(obj_embed_vecs, non_blocking=True)

        # local position embedding (9 -> 128)
        self.pos_embed = nn.Sequential(
            nn.Linear(9, 32),
            SafeBatchNorm1d(32, momentum=0.001),
            nn.Linear(32, 128),
            nn.ReLU(inplace=True),
        )
        self.local_pos_dim = 128

        # global position embedding (4 -> global_pos_embed_dim)
        self.global_pos_embed_dim = getattr(self.cfg.MODEL.ROI_RELATION_HEAD, 'GLOBAL_POS_EMBED_DIM', 64)
        self.global_pos_embed_layer = nn.Linear(4, self.global_pos_embed_dim)

        # global memory embedding: (GLOBAL_MEM_INPUT_DIM -> GLOBAL_MEM_EMBED_DIM)
        self.global_mem_input_dim = getattr(self.cfg.MODEL.ROI_RELATION_HEAD, "GLOBAL_MEM_INPUT_DIM", 4096)
        self.global_mem_embed_dim = getattr(self.cfg.MODEL.ROI_RELATION_HEAD, "GLOBAL_MEM_EMBED_DIM", 128)
        self.global_mem_embed_layer = nn.Sequential(
            nn.Linear(self.global_mem_input_dim, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.global_mem_embed_dim),
            nn.ReLU(inplace=True),
        )

        # object & relation context
        self.obj_dim = in_channels
        self.dropout_rate = self.cfg.MODEL.ROI_RELATION_HEAD.CONTEXT_DROPOUT_RATE
        self.hidden_dim = self.cfg.MODEL.ROI_RELATION_HEAD.CONTEXT_HIDDEN_DIM
        self.nl_obj = self.cfg.MODEL.ROI_RELATION_HEAD.CONTEXT_OBJ_LAYER
        self.nl_edge = self.cfg.MODEL.ROI_RELATION_HEAD.CONTEXT_REL_LAYER
        assert self.nl_obj > 0 and self.nl_edge > 0

        # object LSTM: input = x + obj_embed + local_pos
        self.obj_ctx_rnn = nn.LSTM(
            input_size=self.obj_dim + self.embed_dim + self.local_pos_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.nl_obj,
            dropout=self.dropout_rate if self.nl_obj > 1 else 0,
            bidirectional=True
        )

        self.decoder_rnn = DecoderRNN(
            self.cfg, self.obj_classes,
            embed_dim=self.embed_dim,
            inputs_dim=self.hidden_dim + self.obj_dim + self.embed_dim + self.local_pos_dim,
            hidden_dim=self.hidden_dim,
            rnn_drop=self.dropout_rate
        )

        # ====== Edge-side gating: make LSTM robust to "visual vacuum" ======
        # project mem (128) to obj_dim (e.g., 4096) so it can substitute/assist x
        self.mem_to_obj = nn.Linear(self.global_mem_embed_dim, self.obj_dim)
        # gate uses [x, mem_feat] -> scalar in (0,1)
        self.edge_mem_gate = nn.Sequential(
            nn.Linear(self.obj_dim + self.global_mem_embed_dim, 1),
            nn.Sigmoid()
        )

        # edge LSTM input: obj_embed2 + x_fused + obj_ctx + global_pos + global_mem_feat
        self.edge_in_dim = (
            self.embed_dim +
            self.obj_dim +
            self.hidden_dim +
            self.global_pos_embed_dim +
            self.global_mem_embed_dim
        )

        self.edge_ctx_rnn = nn.LSTM(
            input_size=self.edge_in_dim,
            hidden_size=self.hidden_dim,
            num_layers=self.nl_edge,
            dropout=self.dropout_rate if self.nl_edge > 1 else 0,
            bidirectional=True
        )

        # map bi-hidden -> hidden
        self.lin_obj_h = nn.Linear(self.hidden_dim * 2, self.hidden_dim)
        self.lin_edge_h = nn.Linear(self.hidden_dim * 2, self.hidden_dim)

        # causal analysis buffers
        self.average_ratio = 0.0005
        self.effect_analysis = config.MODEL.ROI_RELATION_HEAD.CAUSAL.EFFECT_ANALYSIS
        if self.effect_analysis:
            self.register_buffer(
                "untreated_dcd_feat",
                torch.zeros(self.hidden_dim + self.obj_dim + self.embed_dim + self.local_pos_dim)
            )
            self.register_buffer(
                "untreated_obj_feat",
                torch.zeros(self.obj_dim + self.embed_dim + self.local_pos_dim)
            )
            # untreated edge base (no obj_ctx): obj_embed2 + x_fused + global_pos + global_mem
            self.register_buffer(
                "untreated_edg_feat",
                torch.zeros(self.embed_dim + self.obj_dim + self.global_pos_embed_dim + self.global_mem_embed_dim)
            )

    def sort_rois(self, proposals):
        c_x = center_x(proposals)
        scores = c_x / (c_x.max() + 1)
        return sort_by_score(proposals, scores)

    def moving_average(self, holder, input):
        assert len(input.shape) == 2
        with torch.no_grad():
            holder = holder * (1 - self.average_ratio) + self.average_ratio * input.mean(0).view(-1)
        return holder

    def obj_ctx(self, obj_feats, proposals, obj_labels=None, boxes_per_cls=None, ctx_average=False, OBB=None):
        perm, inv_perm, ls_transposed = self.sort_rois(proposals)

        obj_inp_rep = obj_feats[perm].contiguous()
        input_packed = PackedSequence(obj_inp_rep, ls_transposed)

        encoder_rep = self.obj_ctx_rnn(input_packed)[0][0]
        encoder_rep = self.lin_obj_h(encoder_rep)

        batch_size = encoder_rep.shape[0]

        if (not self.training) and self.effect_analysis and ctx_average:
            decoder_inp = self.untreated_dcd_feat.view(1, -1).expand(batch_size, -1)
        else:
            decoder_inp = torch.cat((obj_inp_rep, encoder_rep), 1)

        if self.training and self.effect_analysis:
            self.untreated_dcd_feat = self.moving_average(self.untreated_dcd_feat, decoder_inp)

        if self.mode != 'predcls':
            decoder_inp = PackedSequence(decoder_inp, ls_transposed)
            obj_dists, obj_preds = self.decoder_rnn(
                decoder_inp,
                labels=obj_labels[perm] if obj_labels is not None else None,
                boxes_for_nms=boxes_per_cls[perm] if boxes_per_cls is not None else None,
                OBB=OBB
            )
            obj_preds = obj_preds[inv_perm]
            obj_dists = obj_dists[inv_perm]
        else:
            assert obj_labels is not None
            obj_preds = obj_labels
            obj_dists = to_onehot(obj_preds, self.num_obj_classes)

        encoder_rep = encoder_rep[inv_perm]
        return obj_dists, obj_preds, encoder_rep, perm, inv_perm, ls_transposed

    def edge_ctx(self, inp_feats, perm, inv_perm, ls_transposed):
        edge_input_packed = PackedSequence(inp_feats[perm], ls_transposed)
        edge_reps = self.edge_ctx_rnn(edge_input_packed)[0][0]
        edge_reps = self.lin_edge_h(edge_reps)
        edge_ctx = edge_reps[inv_perm]
        return edge_ctx

    def forward(self, x, proposals, rel_pair_idxs, logger=None, all_average=False, ctx_average=False):
        # labels for DecoderRNN
        if self.training or self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX:
            obj_labels = cat([proposal.get_field("labels") for proposal in proposals], dim=0)
        else:
            obj_labels = None

        # obj embedding1
        if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
            obj_embed = self.obj_embed1(obj_labels.long())
        else:
            obj_logits = cat([proposal.get_field("predict_logits") for proposal in proposals], dim=0).detach()
            obj_embed = F.softmax(obj_logits, dim=1) @ self.obj_embed1.weight

        # local box encoding
        if proposals[0].bbox.shape[-1] == 5:
            assert proposals[0].mode == 'xywha'
            TEMP = encode_orientedbox_info(proposals)
            OBB = True
        else:
            assert proposals[0].mode == 'xyxy'
            TEMP = encode_box_info(proposals)
            OBB = False

        # ===== NaN/Inf checks: TEMP =====
        if not torch.isfinite(TEMP).all():
            msg = (
                f"!!!!! [NaN/Inf Check] Input TEMP to pos_embed contains NaN/Inf. "
                f"Stats: shape={TEMP.shape}, mean={TEMP.mean().item():.4f}, std={TEMP.std().item():.4f}, "
                f"min={TEMP.min().item():.4f}, max={TEMP.max().item():.4f} !!!!!"
            )
            if logger is not None:
                logger.error(msg)
            else:
                print(msg)
        if logger is not None:
            logger.debug(
                f"  [DEBUG] pos_embed input TEMP stats: shape={TEMP.shape}, mean={TEMP.mean().item():.4f}, "
                f"std={TEMP.std().item():.4f}, min={TEMP.min().item():.4f}, max={TEMP.max().item():.4f}"
            )
        else:
            print(
                f"  [DEBUG] pos_embed input TEMP stats: shape={TEMP.shape}, mean={TEMP.mean().item():.4f}, "
                f"std={TEMP.std().item():.4f}, min={TEMP.min().item():.4f}, max={TEMP.max().item():.4f}"
            )

        # local position embed
        local_pos_embed = self.pos_embed(TEMP)  # (N,128)
        N = local_pos_embed.size(0)

        # global position embed
        if proposals and proposals[0].has_field("global_norm_bbox"):
            global_raw_pos = cat([p.get_field("global_norm_bbox") for p in proposals], dim=0)
            global_raw_pos = global_raw_pos.to(device=x.device, dtype=x.dtype)
            global_pos_embed_processed = self.global_pos_embed_layer(global_raw_pos)  # (N, G)
        else:
            if logger is not None:
                logger.warning("global_norm_bbox field missing in proposals. Filling with zeros.")
            else:
                print("Warning: global_norm_bbox field missing in proposals. Filling with zeros.")
            global_pos_embed_processed = torch.zeros((N, self.global_pos_embed_dim), device=x.device, dtype=x.dtype)

        # =========================
        # global memory embed (修正：可彻底禁用)
        # =========================
        disable_gm_cfg = bool(getattr(self.cfg.MODEL.ROI_RELATION_HEAD, "DISABLE_GLOBAL_MEMORY", False))
        disable_gm_prop = bool(proposals and proposals[0].has_field("disable_global_memory"))
        use_gm = (not disable_gm_cfg) and (not disable_gm_prop) and (proposals and proposals[0].has_field("global_memory"))
        mem_valid = None

        if use_gm:
            global_mem_raw = cat([p.get_field("global_memory") for p in proposals], dim=0)
            global_mem_raw = global_mem_raw.to(device=x.device, dtype=x.dtype)  # critical

            # Some pipelines fill missing global_memory rows with all-zeros (e.g., sparse memory_full).
            # Because Linear layers have bias, a zero-vector can leak into a non-zero constant feature
            # and corrupt gating ("constant injection"). Guard it with a per-row valid mask.
            if proposals and proposals[0].has_field("global_memory_valid"):
                mem_valid = cat([p.get_field("global_memory_valid") for p in proposals], dim=0)
                mem_valid = mem_valid.to(device=x.device)
                mem_valid = mem_valid.to(dtype=torch.bool)
            else:
                mem_valid = (global_mem_raw.abs().sum(dim=1) > 0)

            # shape sanity check (optional but helpful)
            if global_mem_raw.dim() != 2 or global_mem_raw.size(1) != self.global_mem_input_dim:
                msg = f"[ERROR] global_memory shape mismatch: got {tuple(global_mem_raw.shape)}, expected (*,{self.global_mem_input_dim})"
                if logger is not None:
                    logger.error(msg)
                else:
                    print(msg)

            in_feat = self.global_mem_embed_layer[0].in_features
            # print("[GM DEBUG] global_mem_raw:", tuple(global_mem_raw.shape), "linear in_features:", in_feat)
            # print("[DBG] global_mem_raw:", tuple(global_mem_raw.shape), global_mem_raw.dtype, global_mem_raw.device)
            first_linear = self.global_mem_embed_layer[0]
            # print("[DBG] linear weight:", tuple(first_linear.weight.shape), "in_features=", first_linear.in_features)

            global_mem_feat = self.global_mem_embed_layer(global_mem_raw)  # (N, M)
            if mem_valid is not None:
                mem_valid_f = mem_valid.to(dtype=global_mem_feat.dtype).unsqueeze(1)
                global_mem_feat = global_mem_feat * mem_valid_f
        else:
            # 修正点：兜底/无记忆时，直接补 0，不走任何记忆分支（避免 bias 改写 x）
            if logger is not None:
                logger.warning("global_memory missing/disabled in proposals. Filling with zeros and bypass gating.")
            else:
                print("Warning: global_memory missing/disabled in proposals. Filling with zeros and bypass gating.")
            global_mem_feat = torch.zeros((N, self.global_mem_embed_dim), device=x.device, dtype=x.dtype)

        # ===== NaN/Inf checks: pos_embed output =====
        if not torch.isfinite(local_pos_embed).all():
            msg = (
                f"!!!!! [NaN/Inf Check] Output local_pos_embed contains NaN/Inf. "
                f"Stats: shape={local_pos_embed.shape}, mean={local_pos_embed.mean().item():.4f}, "
                f"std={local_pos_embed.std().item():.4f}, min={local_pos_embed.min().item():.4f}, "
                f"max={local_pos_embed.max().item():.4f} !!!!!"
            )
            if logger is not None:
                logger.error(msg)
            else:
                print(msg)
        if logger is not None:
            logger.debug(
                f"  [DEBUG] pos_embed output stats: shape={local_pos_embed.shape}, mean={local_pos_embed.mean().item():.4f}, "
                f"std={local_pos_embed.std().item():.4f}, min={local_pos_embed.min().item():.4f}, max={local_pos_embed.max().item():.4f}"
            )
        else:
            print(
                f"  [DEBUG] pos_embed output stats: shape={local_pos_embed.shape}, mean={local_pos_embed.mean().item():.4f}, "
                f"std={local_pos_embed.std().item():.4f}, min={local_pos_embed.min().item():.4f}, max={local_pos_embed.max().item():.4f}"
            )

        # boxes_per_cls for sgdet inference
        boxes_per_cls = None
        if self.mode == 'sgdet' and (not self.training):
            boxes_per_cls = cat([proposal.get_field('boxes_per_cls') for proposal in proposals], dim=0)

        # ---------------------------------------------------------------------
        # Object context (Blind to global pos/mem)
        # ---------------------------------------------------------------------
        batch_size = x.shape[0]
        if all_average and self.effect_analysis and (not self.training):
            obj_pre_rep = self.untreated_obj_feat.view(1, -1).expand(batch_size, -1)
        else:
            obj_pre_rep = cat((x, obj_embed, local_pos_embed), -1)

        obj_dists, obj_preds, obj_ctx, perm, inv_perm, ls_transposed = self.obj_ctx(
            obj_pre_rep, proposals, obj_labels, boxes_per_cls, ctx_average=ctx_average, OBB=OBB
        )

        # ---------------------------------------------------------------------
        # Edge pre-rep with gating (robust to visual vacuum)
        # ---------------------------------------------------------------------
        obj_embed2 = self.obj_embed2(obj_preds.long())

        # 修正点：只有 use_gm=True 才做 mem_to_obj + gate，否则 x_fused=x
        if use_gm:
            # Fuse x with memory (in obj_dim space)
            x_mem = self.mem_to_obj(global_mem_feat)  # (N, obj_dim)
            gate = self.edge_mem_gate(torch.cat([x, global_mem_feat], dim=-1))  # (N,1)
            # If memory is invalid for some rows, force gate=1 and x_mem=0 so x_fused==x.
            if mem_valid is not None:
                mem_valid_f = mem_valid.to(dtype=gate.dtype).unsqueeze(1)
                x_mem = x_mem * mem_valid_f
                gate = gate * mem_valid_f + (1.0 - mem_valid_f)
            x_fused = gate * x + (1.0 - gate) * x_mem
        else:
            x_fused = x

        # effect analysis inference
        if (all_average or ctx_average) and self.effect_analysis and (not self.training):
            edge_input_base = self.untreated_edg_feat.view(1, -1).expand(x.shape[0], -1)
            obj_rel_rep = cat((edge_input_base, obj_ctx), dim=-1)
        else:
            obj_rel_rep = cat(
                (obj_embed2, x_fused, obj_ctx, global_pos_embed_processed, global_mem_feat),
                dim=-1
            )

        # sanity check for edge input dim (optional)
        if obj_rel_rep.size(1) != self.edge_in_dim:
            msg = f"[ERROR] obj_rel_rep dim mismatch: got {obj_rel_rep.size(1)}, expected {self.edge_in_dim}"
            if logger is not None:
                logger.error(msg)
            else:
                print(msg)

        edge_ctx = self.edge_ctx(obj_rel_rep, perm=perm, inv_perm=inv_perm, ls_transposed=ls_transposed)

        # update moving averages for causal analysis (train)
        if self.training and self.effect_analysis:
            self.untreated_obj_feat = self.moving_average(self.untreated_obj_feat, obj_pre_rep)
            current_edg_feat = cat((obj_embed2, x_fused, global_pos_embed_processed, global_mem_feat), -1)
            self.untreated_edg_feat = self.moving_average(self.untreated_edg_feat, current_edg_feat)

        # (optional) you can log gate stats once per iter if needed
        # if logger is None and use_gm:
        #     print("[GATE] mean", gate.mean().item(), "std", gate.std().item(), "min", gate.min().item(), "max", gate.max().item())

        return obj_dists, obj_preds, edge_ctx, None

# 依赖你工程里已有的：cat, to_onehot, center_x, sort_by_score,
# # obj_edge_vectors, DecoderRNN, encode_box_info, encode_orientedbox_info
#
# class LSTMContext(nn.Module):
#     """
#     Modified from neural-motifs to encode contexts for each objects
#     + Global position embedding (global_norm_bbox)
#     + Global memory embedding (global_memory, default 4096-dim)
#     + Edge-side gating to handle "visual vacuum"
#     """
#
#     def __init__(self, config, obj_classes, rel_classes, in_channels):
#         super(LSTMContext, self).__init__()
#         self.cfg = config
#         self.obj_classes = obj_classes
#         self.rel_classes = rel_classes
#         self.num_obj_classes = len(obj_classes)
#
#         # mode
#         if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX:
#             if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
#                 self.mode = 'predcls'
#             else:
#                 self.mode = 'sgcls'
#         else:
#             self.mode = 'sgdet'
#
#         # word embedding
#         self.embed_dim = self.cfg.MODEL.ROI_RELATION_HEAD.EMBED_DIM
#         obj_embed_vecs = obj_edge_vectors(self.obj_classes, wv_dir=self.cfg.GLOVE_DIR, wv_dim=self.embed_dim)
#         self.obj_embed1 = nn.Embedding(self.num_obj_classes, self.embed_dim)
#         self.obj_embed2 = nn.Embedding(self.num_obj_classes, self.embed_dim)
#         with torch.no_grad():
#             self.obj_embed1.weight.copy_(obj_embed_vecs, non_blocking=True)
#             self.obj_embed2.weight.copy_(obj_embed_vecs, non_blocking=True)
#
#         # local position embedding (9 -> 128)
#         self.pos_embed = nn.Sequential(
#             nn.Linear(9, 32),
#             nn.BatchNorm1d(32, momentum=0.001),
#             nn.Linear(32, 128),
#             nn.ReLU(inplace=True),
#         )
#         self.local_pos_dim = 128
#
#         # global position embedding (4 -> global_pos_embed_dim)
#         self.global_pos_embed_dim = getattr(self.cfg.MODEL.ROI_RELATION_HEAD, 'GLOBAL_POS_EMBED_DIM', 64)
#         self.global_pos_embed_layer = nn.Linear(4, self.global_pos_embed_dim)
#
#         # global memory embedding: (GLOBAL_MEM_INPUT_DIM -> GLOBAL_MEM_EMBED_DIM)
#         self.global_mem_input_dim = getattr(self.cfg.MODEL.ROI_RELATION_HEAD, "GLOBAL_MEM_INPUT_DIM", 4096)
#         self.global_mem_embed_dim = getattr(self.cfg.MODEL.ROI_RELATION_HEAD, "GLOBAL_MEM_EMBED_DIM", 128)
#         self.global_mem_embed_layer = nn.Sequential(
#             nn.Linear(self.global_mem_input_dim, 512),
#             nn.ReLU(inplace=True),
#             nn.Linear(512, self.global_mem_embed_dim),
#             nn.ReLU(inplace=True),
#         )
#
#         # object & relation context
#         self.obj_dim = in_channels
#         self.dropout_rate = self.cfg.MODEL.ROI_RELATION_HEAD.CONTEXT_DROPOUT_RATE
#         self.hidden_dim = self.cfg.MODEL.ROI_RELATION_HEAD.CONTEXT_HIDDEN_DIM
#         self.nl_obj = self.cfg.MODEL.ROI_RELATION_HEAD.CONTEXT_OBJ_LAYER
#         self.nl_edge = self.cfg.MODEL.ROI_RELATION_HEAD.CONTEXT_REL_LAYER
#         assert self.nl_obj > 0 and self.nl_edge > 0
#
#         # object LSTM: input = x + obj_embed + local_pos
#         self.obj_ctx_rnn = nn.LSTM(
#             input_size=self.obj_dim + self.embed_dim + self.local_pos_dim,
#             hidden_size=self.hidden_dim,
#             num_layers=self.nl_obj,
#             dropout=self.dropout_rate if self.nl_obj > 1 else 0,
#             bidirectional=True
#         )
#
#         self.decoder_rnn = DecoderRNN(
#             self.cfg, self.obj_classes,
#             embed_dim=self.embed_dim,
#             inputs_dim=self.hidden_dim + self.obj_dim + self.embed_dim + self.local_pos_dim,
#             hidden_dim=self.hidden_dim,
#             rnn_drop=self.dropout_rate
#         )
#
#         # ====== Edge-side gating: make LSTM robust to "visual vacuum" ======
#         # project mem (128) to obj_dim (e.g., 4096) so it can substitute/assist x
#         self.mem_to_obj = nn.Linear(self.global_mem_embed_dim, self.obj_dim)
#         # gate uses [x, mem_feat] -> scalar in (0,1)
#         self.edge_mem_gate = nn.Sequential(
#             nn.Linear(self.obj_dim + self.global_mem_embed_dim, 1),
#             nn.Sigmoid()
#         )
#
#         # edge LSTM input: obj_embed2 + x_fused + obj_ctx + global_pos + global_mem_feat
#         self.edge_in_dim = (
#             self.embed_dim +
#             self.obj_dim +
#             self.hidden_dim +
#             self.global_pos_embed_dim +
#             self.global_mem_embed_dim
#         )
#
#         self.edge_ctx_rnn = nn.LSTM(
#             input_size=self.edge_in_dim,
#             hidden_size=self.hidden_dim,
#             num_layers=self.nl_edge,
#             dropout=self.dropout_rate if self.nl_edge > 1 else 0,
#             bidirectional=True
#         )
#
#         # map bi-hidden -> hidden
#         self.lin_obj_h = nn.Linear(self.hidden_dim * 2, self.hidden_dim)
#         self.lin_edge_h = nn.Linear(self.hidden_dim * 2, self.hidden_dim)
#
#         # causal analysis buffers
#         self.average_ratio = 0.0005
#         self.effect_analysis = config.MODEL.ROI_RELATION_HEAD.CAUSAL.EFFECT_ANALYSIS
#         if self.effect_analysis:
#             self.register_buffer(
#                 "untreated_dcd_feat",
#                 torch.zeros(self.hidden_dim + self.obj_dim + self.embed_dim + self.local_pos_dim)
#             )
#             self.register_buffer(
#                 "untreated_obj_feat",
#                 torch.zeros(self.obj_dim + self.embed_dim + self.local_pos_dim)
#             )
#             # untreated edge base (no obj_ctx): obj_embed2 + x_fused + global_pos + global_mem
#             self.register_buffer(
#                 "untreated_edg_feat",
#                 torch.zeros(self.embed_dim + self.obj_dim + self.global_pos_embed_dim + self.global_mem_embed_dim)
#             )
#
#     def sort_rois(self, proposals):
#         c_x = center_x(proposals)
#         scores = c_x / (c_x.max() + 1)
#         return sort_by_score(proposals, scores)
#
#     def moving_average(self, holder, input):
#         assert len(input.shape) == 2
#         with torch.no_grad():
#             holder = holder * (1 - self.average_ratio) + self.average_ratio * input.mean(0).view(-1)
#         return holder
#
#     def obj_ctx(self, obj_feats, proposals, obj_labels=None, boxes_per_cls=None, ctx_average=False, OBB=None):
#         perm, inv_perm, ls_transposed = self.sort_rois(proposals)
#
#         obj_inp_rep = obj_feats[perm].contiguous()
#         input_packed = PackedSequence(obj_inp_rep, ls_transposed)
#
#         encoder_rep = self.obj_ctx_rnn(input_packed)[0][0]
#         encoder_rep = self.lin_obj_h(encoder_rep)
#
#         batch_size = encoder_rep.shape[0]
#
#         if (not self.training) and self.effect_analysis and ctx_average:
#             decoder_inp = self.untreated_dcd_feat.view(1, -1).expand(batch_size, -1)
#         else:
#             decoder_inp = torch.cat((obj_inp_rep, encoder_rep), 1)
#
#         if self.training and self.effect_analysis:
#             self.untreated_dcd_feat = self.moving_average(self.untreated_dcd_feat, decoder_inp)
#
#         if self.mode != 'predcls':
#             decoder_inp = PackedSequence(decoder_inp, ls_transposed)
#             obj_dists, obj_preds = self.decoder_rnn(
#                 decoder_inp,
#                 labels=obj_labels[perm] if obj_labels is not None else None,
#                 boxes_for_nms=boxes_per_cls[perm] if boxes_per_cls is not None else None,
#                 OBB=OBB
#             )
#             obj_preds = obj_preds[inv_perm]
#             obj_dists = obj_dists[inv_perm]
#         else:
#             assert obj_labels is not None
#             obj_preds = obj_labels
#             obj_dists = to_onehot(obj_preds, self.num_obj_classes)
#
#         encoder_rep = encoder_rep[inv_perm]
#         return obj_dists, obj_preds, encoder_rep, perm, inv_perm, ls_transposed
#
#     def edge_ctx(self, inp_feats, perm, inv_perm, ls_transposed):
#         edge_input_packed = PackedSequence(inp_feats[perm], ls_transposed)
#         edge_reps = self.edge_ctx_rnn(edge_input_packed)[0][0]
#         edge_reps = self.lin_edge_h(edge_reps)
#         edge_ctx = edge_reps[inv_perm]
#         return edge_ctx
#
#     def forward(self, x, proposals, rel_pair_idxs, logger=None, all_average=False, ctx_average=False):
#         # labels for DecoderRNN
#         if self.training or self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX:
#             obj_labels = cat([proposal.get_field("labels") for proposal in proposals], dim=0)
#         else:
#             obj_labels = None
#
#         # obj embedding1
#         if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
#             obj_embed = self.obj_embed1(obj_labels.long())
#         else:
#             obj_logits = cat([proposal.get_field("predict_logits") for proposal in proposals], dim=0).detach()
#             obj_embed = F.softmax(obj_logits, dim=1) @ self.obj_embed1.weight
#
#         # local box encoding
#         if proposals[0].bbox.shape[-1] == 5:
#             assert proposals[0].mode == 'xywha'
#             TEMP = encode_orientedbox_info(proposals)
#             OBB = True
#         else:
#             assert proposals[0].mode == 'xyxy'
#             TEMP = encode_box_info(proposals)
#             OBB = False
#
#         # ===== NaN/Inf checks: TEMP =====
#         if not torch.isfinite(TEMP).all():
#             msg = (
#                 f"!!!!! [NaN/Inf Check] Input TEMP to pos_embed contains NaN/Inf. "
#                 f"Stats: shape={TEMP.shape}, mean={TEMP.mean().item():.4f}, std={TEMP.std().item():.4f}, "
#                 f"min={TEMP.min().item():.4f}, max={TEMP.max().item():.4f} !!!!!"
#             )
#             if logger is not None:
#                 logger.error(msg)
#             else:
#                 print(msg)
#         if logger is not None:
#             logger.debug(
#                 f"  [DEBUG] pos_embed input TEMP stats: shape={TEMP.shape}, mean={TEMP.mean().item():.4f}, "
#                 f"std={TEMP.std().item():.4f}, min={TEMP.min().item():.4f}, max={TEMP.max().item():.4f}"
#             )
#         else:
#             print(
#                 f"  [DEBUG] pos_embed input TEMP stats: shape={TEMP.shape}, mean={TEMP.mean().item():.4f}, "
#                 f"std={TEMP.std().item():.4f}, min={TEMP.min().item():.4f}, max={TEMP.max().item():.4f}"
#             )
#
#         # local position embed
#         local_pos_embed = self.pos_embed(TEMP)  # (N,128)
#         N = local_pos_embed.size(0)
#
#         # global position embed
#         if proposals and proposals[0].has_field("global_norm_bbox"):
#             global_raw_pos = cat([p.get_field("global_norm_bbox") for p in proposals], dim=0)
#             global_raw_pos = global_raw_pos.to(device=x.device, dtype=x.dtype)
#             global_pos_embed_processed = self.global_pos_embed_layer(global_raw_pos)  # (N, G)
#         else:
#             if logger is not None:
#                 logger.warning("global_norm_bbox field missing in proposals. Filling with zeros.")
#             else:
#                 print("Warning: global_norm_bbox field missing in proposals. Filling with zeros.")
#             global_pos_embed_processed = torch.zeros((N, self.global_pos_embed_dim), device=x.device, dtype=x.dtype)
#
#         # global memory embed
#         if proposals[0].has_field("global_memory"):
#             global_mem_raw = cat([p.get_field("global_memory") for p in proposals], dim=0)
#             global_mem_raw = global_mem_raw.to(device=x.device, dtype=x.dtype)  # critical
#             # shape sanity check (optional but helpful)
#             if global_mem_raw.dim() != 2 or global_mem_raw.size(1) != self.global_mem_input_dim:
#                 msg = f"[ERROR] global_memory shape mismatch: got {tuple(global_mem_raw.shape)}, expected (*,{self.global_mem_input_dim})"
#                 if logger is not None:
#                     logger.error(msg)
#                 else:
#                     print(msg)
#             in_feat = self.global_mem_embed_layer[0].in_features
#             print("[GM DEBUG] global_mem_raw:", tuple(global_mem_raw.shape), "linear in_features:", in_feat)
#             print("[DBG] global_mem_raw:", tuple(global_mem_raw.shape), global_mem_raw.dtype, global_mem_raw.device)
#             first_linear = self.global_mem_embed_layer[0]
#             print("[DBG] linear weight:", tuple(first_linear.weight.shape), "in_features=", first_linear.in_features)
#
#             global_mem_feat = self.global_mem_embed_layer(global_mem_raw)  # (N, M)
#         else:
#             if logger is not None:
#                 logger.warning("global_memory field missing in proposals. Filling with zeros.")
#             else:
#                 print("Warning: global_memory field missing in proposals. Filling with zeros.")
#             global_mem_feat = torch.zeros((N, self.global_mem_embed_dim), device=x.device, dtype=x.dtype)
#
#         # ===== NaN/Inf checks: pos_embed output =====
#         if not torch.isfinite(local_pos_embed).all():
#             msg = (
#                 f"!!!!! [NaN/Inf Check] Output local_pos_embed contains NaN/Inf. "
#                 f"Stats: shape={local_pos_embed.shape}, mean={local_pos_embed.mean().item():.4f}, "
#                 f"std={local_pos_embed.std().item():.4f}, min={local_pos_embed.min().item():.4f}, "
#                 f"max={local_pos_embed.max().item():.4f} !!!!!"
#             )
#             if logger is not None:
#                 logger.error(msg)
#             else:
#                 print(msg)
#         if logger is not None:
#             logger.debug(
#                 f"  [DEBUG] pos_embed output stats: shape={local_pos_embed.shape}, mean={local_pos_embed.mean().item():.4f}, "
#                 f"std={local_pos_embed.std().item():.4f}, min={local_pos_embed.min().item():.4f}, max={local_pos_embed.max().item():.4f}"
#             )
#         else:
#             print(
#                 f"  [DEBUG] pos_embed output stats: shape={local_pos_embed.shape}, mean={local_pos_embed.mean().item():.4f}, "
#                 f"std={local_pos_embed.std().item():.4f}, min={local_pos_embed.min().item():.4f}, max={local_pos_embed.max().item():.4f}"
#             )
#
#         # boxes_per_cls for sgdet inference
#         boxes_per_cls = None
#         if self.mode == 'sgdet' and (not self.training):
#             boxes_per_cls = cat([proposal.get_field('boxes_per_cls') for proposal in proposals], dim=0)
#
#         # ---------------------------------------------------------------------
#         # Object context (Blind to global pos/mem)
#         # ---------------------------------------------------------------------
#         batch_size = x.shape[0]
#         if all_average and self.effect_analysis and (not self.training):
#             obj_pre_rep = self.untreated_obj_feat.view(1, -1).expand(batch_size, -1)
#         else:
#             obj_pre_rep = cat((x, obj_embed, local_pos_embed), -1)
#
#         obj_dists, obj_preds, obj_ctx, perm, inv_perm, ls_transposed = self.obj_ctx(
#             obj_pre_rep, proposals, obj_labels, boxes_per_cls, ctx_average=ctx_average, OBB=OBB
#         )
#
#         # ---------------------------------------------------------------------
#         # Edge pre-rep with gating (robust to visual vacuum)
#         # ---------------------------------------------------------------------
#         obj_embed2 = self.obj_embed2(obj_preds.long())
#
#         # Fuse x with memory (in obj_dim space)
#         x_mem = self.mem_to_obj(global_mem_feat)  # (N, obj_dim)
#         gate = self.edge_mem_gate(torch.cat([x, global_mem_feat], dim=-1))  # (N,1)
#         x_fused = gate * x + (1.0 - gate) * x_mem
#
#         # effect analysis inference
#         if (all_average or ctx_average) and self.effect_analysis and (not self.training):
#             edge_input_base = self.untreated_edg_feat.view(1, -1).expand(x.shape[0], -1)
#             obj_rel_rep = cat((edge_input_base, obj_ctx), dim=-1)
#         else:
#             obj_rel_rep = cat(
#                 (obj_embed2, x_fused, obj_ctx, global_pos_embed_processed, global_mem_feat),
#                 dim=-1
#             )
#
#         # sanity check for edge input dim (optional)
#         if obj_rel_rep.size(1) != self.edge_in_dim:
#             msg = f"[ERROR] obj_rel_rep dim mismatch: got {obj_rel_rep.size(1)}, expected {self.edge_in_dim}"
#             if logger is not None:
#                 logger.error(msg)
#             else:
#                 print(msg)
#
#         edge_ctx = self.edge_ctx(obj_rel_rep, perm=perm, inv_perm=inv_perm, ls_transposed=ls_transposed)
#
#         # update moving averages for causal analysis (train)
#         if self.training and self.effect_analysis:
#             self.untreated_obj_feat = self.moving_average(self.untreated_obj_feat, obj_pre_rep)
#             current_edg_feat = cat((obj_embed2, x_fused, global_pos_embed_processed, global_mem_feat), -1)
#             self.untreated_edg_feat = self.moving_average(self.untreated_edg_feat, current_edg_feat)
#
#         # (optional) you can log gate stats once per iter if needed
#         # if logger is None:
#         #     print("[GATE] mean", gate.mean().item(), "std", gate.std().item(), "min", gate.min().item(), "max", gate.max().item())
#
#         return obj_dists, obj_preds, edge_ctx, None


#
# class LSTMContext(nn.Module):
#     """
#     Modified from neural-motifs to encode contexts for each objects
#     """
#
#     def __init__(self, config, obj_classes, rel_classes, in_channels):
#         super(LSTMContext, self).__init__()
#         self.cfg = config
#         self.obj_classes = obj_classes
#         self.rel_classes = rel_classes
#         self.num_obj_classes = len(obj_classes)
#
#         # mode
#         if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX:
#             if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
#                 self.mode = 'predcls'
#             else:
#                 self.mode = 'sgcls'
#         else:
#             self.mode = 'sgdet'
#
#         # word embedding
#         self.embed_dim = self.cfg.MODEL.ROI_RELATION_HEAD.EMBED_DIM
#         obj_embed_vecs = obj_edge_vectors(self.obj_classes, wv_dir=self.cfg.GLOVE_DIR, wv_dim=self.embed_dim)
#         self.obj_embed1 = nn.Embedding(self.num_obj_classes, self.embed_dim)
#         self.obj_embed2 = nn.Embedding(self.num_obj_classes, self.embed_dim)
#         with torch.no_grad():
#             self.obj_embed1.weight.copy_(obj_embed_vecs, non_blocking=True)
#             self.obj_embed2.weight.copy_(obj_embed_vecs, non_blocking=True)
#
#         # position embedding (局部位置编码)
#         # 假设 encode_box_info/encode_orientedbox_info 输出 9 维特征 (x1, y1, x2, y2, w, h, area, ratio, angle)
#         self.pos_embed = nn.Sequential(*[
#             nn.Linear(9, 32), nn.BatchNorm1d(32, momentum=0.001),
#             nn.Linear(32, 128), nn.ReLU(inplace=True),
#         ])
#
#         # global position embedding (全局位置编码)
#         # 4 是 global_norm_bbox 的维度 (cx, cy, w, h)
#         self.global_pos_embed_dim = getattr(self.cfg.MODEL.ROI_RELATION_HEAD, 'GLOBAL_POS_EMBED_DIM', 64)  # 可配置维度
#         self.global_pos_embed_layer = nn.Linear(4, self.global_pos_embed_dim)
#         # 🌟 3. 全局记忆编码 (新增)
#         # 假设注入的 memory 是 512 维，我们投影到 128 维以平衡计算
#         self.global_mem_input_dim = getattr(self.cfg.MODEL.ROI_RELATION_HEAD, "GLOBAL_MEM_INPUT_DIM", 4096)
#         self.global_mem_embed_dim = getattr(self.cfg.MODEL.ROI_RELATION_HEAD, "GLOBAL_MEM_EMBED_DIM", 128)
#
#         self.global_mem_embed_layer = nn.Sequential(
#             nn.Linear(self.global_mem_input_dim, 512),
#             nn.ReLU(inplace=True),
#             nn.Linear(512, self.global_mem_embed_dim),
#             nn.ReLU(inplace=True),
#         )
#
#         # object & relation context
#         self.obj_dim = in_channels
#         self.dropout_rate = self.cfg.MODEL.ROI_RELATION_HEAD.CONTEXT_DROPOUT_RATE
#         self.hidden_dim = self.cfg.MODEL.ROI_RELATION_HEAD.CONTEXT_HIDDEN_DIM
#         self.nl_obj = self.cfg.MODEL.ROI_RELATION_HEAD.CONTEXT_OBJ_LAYER
#         self.nl_edge = self.cfg.MODEL.ROI_RELATION_HEAD.CONTEXT_REL_LAYER
#         assert self.nl_obj > 0 and self.nl_edge > 0
#         # 物体 LSTM (感知局部)
#         self.obj_ctx_rnn = torch.nn.LSTM(
#             input_size=self.obj_dim + self.embed_dim + 128,  # 视觉 + 语义 + 局部位置
#             hidden_size=self.hidden_dim,
#             num_layers=self.nl_obj,
#             dropout=self.dropout_rate if self.nl_obj > 1 else 0,
#             bidirectional=True)
#         self.decoder_rnn = DecoderRNN(self.cfg, self.obj_classes, embed_dim=self.embed_dim,
#                                       inputs_dim=self.hidden_dim + self.obj_dim + self.embed_dim + 128,
#                                       # obj_inp_rep + encoder_rep
#                                       hidden_dim=self.hidden_dim,
#                                       rnn_drop=self.dropout_rate)
#         # 关键修改：edge_ctx_rnn 的 input_size 包含嵌入后的全局位置维度
#         # self.edge_ctx_rnn = torch.nn.LSTM(
#         #     input_size=self.embed_dim + self.hidden_dim + self.obj_dim + self.global_pos_embed_dim,
#         #     # 语义 + 上下文 + 视觉 + 嵌入后的全局位置
#         #     hidden_size=self.hidden_dim,
#         #     num_layers=self.nl_edge,
#         #     dropout=self.dropout_rate if self.nl_edge > 1 else 0,
#         #     bidirectional=True)
#         self.edge_ctx_rnn = torch.nn.LSTM(
#             input_size=self.embed_dim + self.hidden_dim + self.obj_dim + self.global_pos_embed_dim + self.global_mem_embed_dim,
#             hidden_size=self.hidden_dim, num_layers=self.nl_edge, bidirectional=True)
#
#         # map bidirectional hidden states of dimension self.hidden_dim*2 to self.hidden_dim
#         self.lin_obj_h = nn.Linear(self.hidden_dim * 2, self.hidden_dim)
#         self.lin_edge_h = nn.Linear(self.hidden_dim * 2, self.hidden_dim)
#
#         # untreated average features
#         self.average_ratio = 0.0005
#         self.effect_analysis = config.MODEL.ROI_RELATION_HEAD.CAUSAL.EFFECT_ANALYSIS
#         # Causal Analysis (注意：这里需要更新 untreated_edg_feat 的维度)
#         self.effect_analysis = config.MODEL.ROI_RELATION_HEAD.CAUSAL.EFFECT_ANALYSIS
#         if self.effect_analysis:
#             self.register_buffer("untreated_dcd_feat", torch.zeros(self.hidden_dim + self.obj_dim + self.embed_dim + 128))
#             self.register_buffer("untreated_obj_feat", torch.zeros(self.obj_dim + self.embed_dim + 128))
#             # 维度更新：语义 + 视觉 + 全局位置 + 全局记忆
#             self.register_buffer("untreated_edg_feat",
#                                  torch.zeros(self.embed_dim + self.obj_dim + self.global_pos_embed_dim + self.global_mem_embed_dim))
#         #
#         # if self.effect_analysis:
#         #     # untreated_dcd_feat 的维度与 decoder_inp 匹配
#         #     self.register_buffer("untreated_dcd_feat",
#         #                          torch.zeros(self.hidden_dim + self.obj_dim + self.embed_dim + 128))
#         #     # untreated_obj_feat 的维度与 obj_pre_rep 匹配
#         #     self.register_buffer("untreated_obj_feat", torch.zeros(self.obj_dim + self.embed_dim + 128))
#         #     # 关键修改：untreated_edg_feat 的维度与 obj_rel_rep 的一部分匹配 (obj_embed2 + x + global_pos_embed_processed)
#         #     self.register_buffer("untreated_edg_feat",
#         #                          torch.zeros(self.embed_dim + self.obj_dim + self.global_pos_embed_dim))
#
#     def sort_rois(self, proposals):
#         # 假设 center_x 和 sort_by_score 已定义
#         c_x = center_x(proposals)
#         # leftright order
#         scores = c_x / (c_x.max() + 1)
#         return sort_by_score(proposals, scores)
#
#     def obj_ctx(self, obj_feats, proposals, obj_labels=None, boxes_per_cls=None, ctx_average=False, OBB=None):
#         """
#         Object context and object classification.
#         :param obj_feats: [num_obj, img_dim + object embedding0 dim]
#         :param obj_labels: [num_obj] the GT labels of the image
#         :param box_priors: [num_obj, 4] boxes. We'll use this for NMS
#         :param boxes_per_cls
#         :return: obj_dists: [num_obj, #classes] new probability distribution.
#                  obj_preds: argmax of that distribution.
#                  obj_final_ctx: [num_obj, #feats] For later!
#         """
#         # Sort by the confidence of the maximum detection.
#         perm, inv_perm, ls_transposed = self.sort_rois(proposals)
#         # Pass object features, sorted by score, into the encoder LSTM
#         obj_inp_rep = obj_feats[perm].contiguous()
#         input_packed = PackedSequence(obj_inp_rep, ls_transposed)
#         encoder_rep = self.obj_ctx_rnn(input_packed)[0][0]
#         encoder_rep = self.lin_obj_h(encoder_rep)  # map to hidden_dim
#
#         # untreated decoder input
#         batch_size = encoder_rep.shape[0]
#
#         if (not self.training) and self.effect_analysis and ctx_average:
#             decoder_inp = self.untreated_dcd_feat.view(1, -1).expand(batch_size, -1)
#         else:
#             decoder_inp = torch.cat((obj_inp_rep, encoder_rep), 1)
#
#         if self.training and self.effect_analysis:
#             self.untreated_dcd_feat = self.moving_average(self.untreated_dcd_feat, decoder_inp)
#
#         # Decode in order
#         if self.mode != 'predcls':
#             decoder_inp = PackedSequence(decoder_inp, ls_transposed)
#             obj_dists, obj_preds = self.decoder_rnn(
#                 decoder_inp,  # obj_dists[perm],
#                 labels=obj_labels[perm] if obj_labels is not None else None,
#                 boxes_for_nms=boxes_per_cls[perm] if boxes_per_cls is not None else None,
#                 OBB=OBB
#             )
#             obj_preds = obj_preds[inv_perm]
#             obj_dists = obj_dists[inv_perm]
#         else:
#             assert obj_labels is not None
#             obj_preds = obj_labels
#             obj_dists = to_onehot(obj_preds, self.num_obj_classes)
#         encoder_rep = encoder_rep[inv_perm]
#
#         return obj_dists, obj_preds, encoder_rep, perm, inv_perm, ls_transposed
#
#     def edge_ctx(self, inp_feats, perm, inv_perm, ls_transposed):
#         """
#         Object context and object classification.
#         :param obj_feats: [num_obj, img_dim + object embedding0 dim]
#         :return: edge_ctx: [num_obj, #feats] For later!
#         """
#         edge_input_packed = PackedSequence(inp_feats[perm], ls_transposed)
#         edge_reps = self.edge_ctx_rnn(edge_input_packed)[0][0]
#         edge_reps = self.lin_edge_h(edge_reps)  # map to hidden_dim
#
#         edge_ctx = edge_reps[inv_perm]
#         return edge_ctx
#
#     def moving_average(self, holder, input):
#         assert len(input.shape) == 2
#         with torch.no_grad():
#             holder = holder * (1 - self.average_ratio) + self.average_ratio * input.mean(0).view(-1)
#         return holder
#
#     def forward(self, x, proposals, rel_pair_idxs, logger=None, all_average=False, ctx_average=False):
#         # labels will be used in DecoderRNN during training (for nms)
#         if self.training or self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX:
#             obj_labels = cat([proposal.get_field("labels") for proposal in proposals], dim=0)
#         else:
#             obj_labels = None
#
#         if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
#             obj_embed = self.obj_embed1(obj_labels.long())
#         else:
#             obj_logits = cat([proposal.get_field("predict_logits") for proposal in proposals], dim=0).detach()
#             obj_embed = F.softmax(obj_logits, dim=1) @ self.obj_embed1.weight
#
#         if proposals[0].bbox.shape[-1] == 5:
#             assert proposals[0].mode == 'xywha'
#             TEMP = encode_orientedbox_info(proposals)
#             OBB = True
#         else:
#             assert proposals[0].mode == 'xyxy'
#             TEMP = encode_box_info(proposals)
#             OBB = False
#
#         # ====== 新增排查代码 (TEMP) ======
#         if not torch.isfinite(TEMP).all():
#             msg = f"!!!!! [NaN/Inf Check] Input TEMP to pos_embed contains NaN/Inf. Stats: shape={TEMP.shape}, mean={TEMP.mean().item():.4f}, std={TEMP.std().item():.4f}, min={TEMP.min().item():.4f}, max={TEMP.max().item():.4f} !!!!!"
#             if logger is not None:
#                 logger.error(msg)
#             else:
#                 print(msg)
#         if logger is not None:
#             logger.debug(
#                 f"  [DEBUG] pos_embed input TEMP stats: shape={TEMP.shape}, mean={TEMP.mean().item():.4f}, std={TEMP.std().item():.4f}, min={TEMP.min().item():.4f}, max={TEMP.max().item():.4f}")
#         else:
#             print(
#                 f"  [DEBUG] pos_embed input TEMP stats: shape={TEMP.shape}, mean={TEMP.mean().item():.4f}, std={TEMP.std().item():.4f}, min={TEMP.min().item():.4f}, max={TEMP.max().item():.4f}")
#         # ==========================
#
#         # 1. 计算局部位置编码 (N, 128)
#         local_pos_embed = self.pos_embed(TEMP)
#
#         # 2. 获取并处理全局位置编码 (N, 4) -> (N, self.global_pos_embed_dim)
#         if proposals and proposals[0].has_field("global_norm_bbox"):
#             global_raw_pos_embed = cat([p.get_field("global_norm_bbox") for p in proposals], dim=0)
#             global_raw_pos_embed = global_raw_pos_embed.to(local_pos_embed.device)
#             # --- 【重点修改】通过线性层嵌入全局位置编码 ---
#             global_pos_embed_processed = self.global_pos_embed_layer(global_raw_pos_embed)
#             # -----------------------------------------------
#         else:
#             # 兜底：如果缺失（如测试阶段或Patch代码bug），补0
#             if logger is not None:
#                 logger.warning("global_norm_bbox field missing in proposals. Filling with zeros.")
#             else:
#                 print("Warning: global_norm_bbox field missing in proposals. Filling with zeros.")
#             # 确保兜底的维度也与处理后的维度一致
#             global_pos_embed_processed = torch.zeros((local_pos_embed.size(0), self.global_pos_embed_dim),
#                                                      device=local_pos_embed.device)
#         # 🌟 3. 全局记忆注入 (新添加项)
#
#         if proposals[0].has_field("global_memory"):
#             global_mem_raw = cat([p.get_field("global_memory") for p in proposals], dim=0)
#             # 【修正 1】调用正确的属性名 self.global_mem_embed_layer
#             global_mem_feat = self.global_mem_embed_layer(global_mem_raw)
#         else:
#             print("Warning: global_memory field missing in proposals. Filling with zeros.")
#             global_mem_feat = torch.zeros((x.size(0), self.global_mem_embed_dim), device=x.device)
#
#         # 3. 构建 LSTM 输入特征
#         batch_size = x.shape[0]
#         if all_average and self.effect_analysis and (not self.training):
#             obj_pre_rep = self.untreated_obj_feat.view(1, -1).expand(batch_size, -1)
#         else:
#             # obj_pre_rep 只包含: 视觉(x) + 语义(obj_embed) + 局部几何(local_pos_embed)
#             obj_pre_rep = cat((x, obj_embed, local_pos_embed), -1)
#
#         pos_embed = local_pos_embed  # 保持这个变量名，它代表局部位置编码
#         # ====== 新增排查代码 (pos_embed) ======
#         if not torch.isfinite(pos_embed).all():
#             msg = f"!!!!! [NaN/Inf Check] Output pos_embed contains NaN/Inf. Stats: shape={pos_embed.shape}, mean={pos_embed.mean().item():.4f}, std={pos_embed.std().item():.4f}, min={pos_embed.min().item():.4f}, max={pos_embed.max().item():.4f} !!!!!"
#             if logger is not None:
#                 logger.error(msg)
#             else:
#                 print(msg)
#         if logger is not None:
#             logger.debug(
#                 f"  [DEBUG] pos_embed output stats: shape={pos_embed.shape}, mean={pos_embed.mean().item():.4f}, std={pos_embed.std().item():.4f}, min={pos_embed.min().item():.4f}, max={pos_embed.max().item():.4f}")
#         else:
#             print(
#                 f"  [DEBUG] pos_embed output stats: shape={pos_embed.shape}, mean={pos_embed.mean().item():.4f}, std={pos_embed.std().item():.4f}, min={pos_embed.min().item():.4f}, max={pos_embed.max().item():.4f}")
#         # ==========================
#
#         # 获取 boxes_per_cls
#         boxes_per_cls = None
#         if self.mode == 'sgdet' and not self.training:
#             boxes_per_cls = cat([proposal.get_field('boxes_per_cls') for proposal in proposals], dim=0)
#
#         # ---------------------------------------------------------------------
#         # 运行物体分类 LSTM (Blind to Global Position)
#         # ---------------------------------------------------------------------
#         obj_dists, obj_preds, obj_ctx, perm, inv_perm, ls_transposed = self.obj_ctx(
#             obj_pre_rep, proposals, obj_labels, boxes_per_cls, ctx_average=ctx_average, OBB=OBB
#         )
#
#
#         # ---------------------------------------------------------------------
#         # 构建关系预测特征 (Edge Pre Rep)
#         # ---------------------------------------------------------------------
#         obj_embed2 = self.obj_embed2(obj_preds.long())
#
#         if (all_average or ctx_average) and self.effect_analysis and (not self.training):
#             # 注意：因果分析推理阶段，这里需要拼接对应的 untreated_feat 和当前的 obj_ctx
#             edge_input_base = self.untreated_edg_feat.view(1, -1).expand(x.shape[0], -1)
#             obj_rel_rep = cat((edge_input_base, obj_ctx), dim=-1)
#         else:
#             # 【修正 2】将 global_pos_feat 替换为 global_pos_embed_processed
#             # 顺序需严格对应 LSTM 的 input_size 顺序：语义 + 视觉 + 上下文 + 全局位置 + 全局记忆
#             obj_rel_rep = cat((obj_embed2, x, obj_ctx, global_pos_embed_processed, global_mem_feat), -1)
#
#         # ---------------------------------------------------------------------
#         # 运行关系 LSTM (Sees Global Position)
#         # ---------------------------------------------------------------------
#         edge_ctx = self.edge_ctx(obj_rel_rep, perm=perm, inv_perm=inv_perm, ls_transposed=ls_transposed)
#
#         # memorize average feature
#         # 训练阶段更新因果分析的滑动平均特征
#         if self.training and self.effect_analysis:
#             self.untreated_obj_feat = self.moving_average(self.untreated_obj_feat, obj_pre_rep)
#             # 【修正 3】确保这里的拼接维度与 __init__ 中 untreated_edg_feat 的定义一致 (包含 memory)
#             current_edg_feat = cat((obj_embed2, x, global_pos_embed_processed, global_mem_feat), -1)
#             self.untreated_edg_feat = self.moving_average(self.untreated_edg_feat, current_edg_feat)
#
#
#         return obj_dists, obj_preds, edge_ctx, None

#
# class LSTMContext(nn.Module):
#     """
#     Modified from neural-motifs to encode contexts for each objects
#     """
#     def __init__(self, config, obj_classes, rel_classes, in_channels):
#         super(LSTMContext, self).__init__()
#         self.cfg = config
#         self.obj_classes = obj_classes
#         self.rel_classes = rel_classes
#         self.num_obj_classes = len(obj_classes)
#
#         # mode
#         if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX:
#             if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
#                 self.mode = 'predcls'
#             else:
#                 self.mode = 'sgcls'
#         else:
#             self.mode = 'sgdet'
#
#         # word embedding
#         self.embed_dim = self.cfg.MODEL.ROI_RELATION_HEAD.EMBED_DIM
#         obj_embed_vecs = obj_edge_vectors(self.obj_classes, wv_dir=self.cfg.GLOVE_DIR, wv_dim=self.embed_dim)
#         self.obj_embed1 = nn.Embedding(self.num_obj_classes, self.embed_dim)
#         self.obj_embed2 = nn.Embedding(self.num_obj_classes, self.embed_dim)
#         with torch.no_grad():
#             self.obj_embed1.weight.copy_(obj_embed_vecs, non_blocking=True)
#             self.obj_embed2.weight.copy_(obj_embed_vecs, non_blocking=True)
#
#         # position embedding
#         self.pos_embed = nn.Sequential(*[
#             nn.Linear(9, 32), nn.BatchNorm1d(32, momentum= 0.001),
#             nn.Linear(32, 128), nn.ReLU(inplace=True),
#         ])
#         # global position embedding (全局位置编码)
#         # 4 是 global_norm_bbox 的维度 (cx, cy, w, h)
#         self.global_pos_embed_dim = getattr(self.cfg.MODEL.ROI_RELATION_HEAD, 'GLOBAL_POS_EMBED_DIM', 64) # 可配置维度
#         self.global_pos_embed_layer = nn.Linear(4, self.global_pos_embed_dim)
#
#
#         # object & relation context
#         self.obj_dim = in_channels
#         self.dropout_rate = self.cfg.MODEL.ROI_RELATION_HEAD.CONTEXT_DROPOUT_RATE
#         self.hidden_dim = self.cfg.MODEL.ROI_RELATION_HEAD.CONTEXT_HIDDEN_DIM
#         self.nl_obj = self.cfg.MODEL.ROI_RELATION_HEAD.CONTEXT_OBJ_LAYER
#         self.nl_edge = self.cfg.MODEL.ROI_RELATION_HEAD.CONTEXT_REL_LAYER
#         assert self.nl_obj > 0 and self.nl_edge > 0
#
#         # TODO Kaihua Tang
#         # AlternatingHighwayLSTM is invalid for pytorch 1.0
#         self.obj_ctx_rnn = torch.nn.LSTM(
#                 input_size=self.obj_dim+self.embed_dim + 128,  # <--- 去掉 +4
#                 hidden_size=self.hidden_dim,
#                 num_layers=self.nl_obj,
#                 dropout=self.dropout_rate if self.nl_obj > 1 else 0,
#                 bidirectional=True)
#         self.decoder_rnn = DecoderRNN(self.cfg, self.obj_classes, embed_dim=self.embed_dim,
#                 inputs_dim=self.hidden_dim + self.obj_dim + self.embed_dim + 128 ,  # <--- 去掉 +4
#                 hidden_dim=self.hidden_dim,
#                 rnn_drop=self.dropout_rate)
#         self.edge_ctx_rnn = torch.nn.LSTM(
#                 input_size=self.embed_dim + self.hidden_dim + self.obj_dim+4,
#                 hidden_size=self.hidden_dim,
#                 num_layers=self.nl_edge,
#                 dropout=self.dropout_rate if self.nl_edge > 1 else 0,
#                 bidirectional=True)
#         # map bidirectional hidden states of dimension self.hidden_dim*2 to self.hidden_dim
#         self.lin_obj_h = nn.Linear(self.hidden_dim*2, self.hidden_dim)
#         self.lin_edge_h = nn.Linear(self.hidden_dim*2, self.hidden_dim)
#
#         # untreated average features
#         self.average_ratio = 0.0005
#         self.effect_analysis = config.MODEL.ROI_RELATION_HEAD.CAUSAL.EFFECT_ANALYSIS
#
#         if self.effect_analysis:
#             # untreated_dcd_feat 的维度会增加 4 (因为 decoder_inp 维度增加)
#             self.register_buffer("untreated_dcd_feat", torch.zeros(self.hidden_dim + self.obj_dim + self.embed_dim + 128)) # <--- 增加 +4
#             # untreated_obj_feat 的维度也会影响 obj_pre_rep，所以也需要 +4
#             self.register_buffer("untreated_obj_feat", torch.zeros(self.obj_dim + self.embed_dim + 128)) # <--- 增加 +4
#             # untreated_edg_feat 的形状不受影响，因为它不直接消费 pos_embed
#             self.register_buffer("untreated_edg_feat", torch.zeros(self.embed_dim + self.obj_dim + 4 ))
#
#
#     def sort_rois(self, proposals):
#         c_x = center_x(proposals)
#         # leftright order
#         scores = c_x / (c_x.max() + 1)
#         return sort_by_score(proposals, scores)
#
#     def obj_ctx(self, obj_feats, proposals, obj_labels=None, boxes_per_cls=None, ctx_average=False,OBB = None):
#         """
#         Object context and object classification.
#         :param obj_feats: [num_obj, img_dim + object embedding0 dim]
#         :param obj_labels: [num_obj] the GT labels of the image
#         :param box_priors: [num_obj, 4] boxes. We'll use this for NMS
#         :param boxes_per_cls
#         :return: obj_dists: [num_obj, #classes] new probability distribution.
#                  obj_preds: argmax of that distribution.
#                  obj_final_ctx: [num_obj, #feats] For later!
#         """
#         # Sort by the confidence of the maximum detection.
#         perm, inv_perm, ls_transposed = self.sort_rois(proposals)
#         # Pass object features, sorted by score, into the encoder LSTM
#         obj_inp_rep = obj_feats[perm].contiguous()
#         input_packed = PackedSequence(obj_inp_rep, ls_transposed)
#         encoder_rep = self.obj_ctx_rnn(input_packed)[0][0]
#         encoder_rep = self.lin_obj_h(encoder_rep) # map to hidden_dim
#
#         # untreated decoder input
#         batch_size = encoder_rep.shape[0]
#
#         if (not self.training) and self.effect_analysis and ctx_average:
#             decoder_inp = self.untreated_dcd_feat.view(1, -1).expand(batch_size, -1)
#         else:
#             decoder_inp = torch.cat((obj_inp_rep, encoder_rep), 1)
#
#         if self.training and self.effect_analysis:
#             self.untreated_dcd_feat = self.moving_average(self.untreated_dcd_feat, decoder_inp)
#
#         # Decode in order
#         if self.mode != 'predcls':
#             decoder_inp = PackedSequence(decoder_inp, ls_transposed)
#             obj_dists, obj_preds = self.decoder_rnn(
#                 decoder_inp, #obj_dists[perm],
#                 labels=obj_labels[perm] if obj_labels is not None else None,
#                 boxes_for_nms=boxes_per_cls[perm] if boxes_per_cls is not None else None,
#                 OBB = OBB
#                 )
#             obj_preds = obj_preds[inv_perm]
#             obj_dists = obj_dists[inv_perm]
#         else:
#             assert obj_labels is not None
#             obj_preds = obj_labels
#             obj_dists = to_onehot(obj_preds, self.num_obj_classes)
#         encoder_rep = encoder_rep[inv_perm]
#
#         return obj_dists, obj_preds, encoder_rep, perm, inv_perm, ls_transposed
#
#     def edge_ctx(self, inp_feats, perm, inv_perm, ls_transposed):
#         """
#         Object context and object classification.
#         :param obj_feats: [num_obj, img_dim + object embedding0 dim]
#         :return: edge_ctx: [num_obj, #feats] For later!
#         """
#         edge_input_packed = PackedSequence(inp_feats[perm], ls_transposed)
#         edge_reps = self.edge_ctx_rnn(edge_input_packed)[0][0]
#         edge_reps = self.lin_edge_h(edge_reps) # map to hidden_dim
#
#         edge_ctx = edge_reps[inv_perm]
#         return edge_ctx
#
#     def moving_average(self, holder, input):
#         assert len(input.shape) == 2
#         with torch.no_grad():
#             holder = holder * (1 - self.average_ratio) + self.average_ratio * input.mean(0).view(-1)
#         return holder
#
#     def forward(self, x, proposals, rel_pair_idxs, logger=None, all_average=False, ctx_average=False):
#         # labels will be used in DecoderRNN during training (for nms)
#         if self.training or self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX:
#             obj_labels = cat([proposal.get_field("labels") for proposal in proposals], dim=0)
#         else:
#             obj_labels = None
#
#         if self.cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
#             obj_embed = self.obj_embed1(obj_labels.long())
#         else:
#             obj_logits = cat([proposal.get_field("predict_logits") for proposal in proposals], dim=0).detach()
#             obj_embed = F.softmax(obj_logits, dim=1) @ self.obj_embed1.weight
#
#         if proposals[0].bbox.shape[-1] == 5:
#             assert proposals[0].mode == 'xywha'
#             TEMP = encode_orientedbox_info(proposals)
#             OBB = True
#             # box_info = encode_orientedbox_info(proposals)
#         else:
#             assert proposals[0].mode == 'xyxy'
#             TEMP = encode_box_info(proposals)
#             OBB = False
#
#         # ====== 新增排查代码 ======
#         if not torch.isfinite(TEMP).all():
#             msg = f"!!!!! [NaN/Inf Check] Input TEMP to pos_embed contains NaN/Inf. Stats: shape={TEMP.shape}, mean={TEMP.mean().item():.4f}, std={TEMP.std().item():.4f}, min={TEMP.min().item():.4f}, max={TEMP.max().item():.4f} !!!!!"
#             if logger is not None:
#                 logger.error(msg) # NaN/Inf是比较严重的问题，用error级别记录
#             else:
#                 print(msg)
#             # 可以考虑在这里保存 TEMP
#             # torch.save(TEMP, f"TEMP_nan_iter_UNKNOWN.pt") # 如果需要保存，迭代次数未知时可以这样命名
#         # 对于非关键的调试信息，如果不需要迭代次数，可以直接print或者使用logger.debug
#         # print(f"  [DEBUG] pos_embed input TEMP stats: shape={TEMP.shape}, mean={TEMP.mean().item():.4f}, std={TEMP.std().item():.4f}, min={TEMP.min().item():.4f}, max={TEMP.max().item():.4f}")
#         if logger is not None:
#             logger.debug(f"  [DEBUG] pos_embed input TEMP stats: shape={TEMP.shape}, mean={TEMP.mean().item():.4f}, std={TEMP.std().item():.4f}, min={TEMP.min().item():.4f}, max={TEMP.max().item():.4f}")
#         else:
#             print(f"  [DEBUG] pos_embed input TEMP stats: shape={TEMP.shape}, mean={TEMP.mean().item():.4f}, std={TEMP.std().item():.4f}, min={TEMP.min().item():.4f}, max={TEMP.max().item():.4f}")
#         # ==========================
#         # 1. 计算局部位置编码 (N, 128)
#         local_pos_embed = self.pos_embed(TEMP)
#
#         # 2. 获取并拼接全局位置编码 (N, 4) -> 最终 (N, 132)
#         #    注意：这里对应你在 __init__ 中增加的那 4 个维度
#         # 2. 全局位置编码 (N, 4) -> 用于关系预测
#         if proposals and proposals[0].has_field("global_norm_bbox"):
#             global_pos_embed = cat([p.get_field("global_norm_bbox") for p in proposals], dim=0)
#             global_pos_embed = global_pos_embed.to(local_pos_embed.device)
#             # --- 【重点修改】通过线性层嵌入全局位置编码 ---
#             global_pos_embed_processed = self.global_pos_embed_layer(global_raw_pos_embed)
#             # -----------------------------------------------
#         else:
#             # 兜底：如果缺失（如测试阶段或Patch代码bug），补0
#             # print("兜底补的0 (Global)")
#             global_pos_embed = torch.zeros((local_pos_embed.size(0), 4), device=local_pos_embed.device)
#
#         # 3. 构建 LSTM 输入特征
#         batch_size = x.shape[0]
#         # 这里的 obj_pre_rep 只包含: 视觉(x) + 语义(obj_embed) + 局部几何(local_pos_embed)
#         # 绝对不包含 global_pos_embed
#         if all_average and self.effect_analysis and (not self.training):
#             obj_pre_rep = self.untreated_obj_feat.view(1, -1).expand(batch_size, -1)
#         else:
#             # 对应 __init__ 里的: input_size=self.obj_dim + self.embed_dim + 128
#             obj_pre_rep = cat((x, obj_embed, local_pos_embed), -1)
#
#         # pos_embed = self.pos_embed(TEMP)
#         pos_embed =local_pos_embed
#         # ====== 新增排查代码 ======
#         if not torch.isfinite(pos_embed).all():
#             msg = f"!!!!! [NaN/Inf Check] Output pos_embed contains NaN/Inf. Stats: shape={pos_embed.shape}, mean={pos_embed.mean().item():.4f}, std={pos_embed.std().item():.4f}, min={pos_embed.min().item():.4f}, max={pos_embed.max().item():.4f} !!!!!"
#             if logger is not None:
#                 logger.error(msg)
#             else:
#                 print(msg)
#             # 可以考虑在这里保存 pos_embed
#             # torch.save(pos_embed, f"pos_embed_nan_iter_UNKNOWN.pt")
#         # print(f"  [DEBUG] pos_embed input TEMP stats: shape={TEMP.shape}, mean={TEMP.mean().item():.4f}, std={TEMP.std().item():.4f}, min={TEMP.min().item():.4f}, max={TEMP.max().item():.4f}")
#         # 注意：这里的DEBUG信息应该是关于pos_embed的输出，而不是再次打印TEMP的输入统计。
#         if logger is not None:
#             logger.debug(f"  [DEBUG] pos_embed output stats: shape={pos_embed.shape}, mean={pos_embed.mean().item():.4f}, std={pos_embed.std().item():.4f}, min={pos_embed.min().item():.4f}, max={pos_embed.max().item():.4f}")
#         else:
#             print(f"  [DEBUG] pos_embed output stats: shape={pos_embed.shape}, mean={pos_embed.mean().item():.4f}, std={pos_embed.std().item():.4f}, min={pos_embed.min().item():.4f}, max={pos_embed.max().item():.4f}")
#
#         # ==========================
#         #pos_embed = self.pos_embed(encode_box_info(proposals))
#
#
#         # batch_size = x.shape[0]
#         # if all_average and self.effect_analysis and (not self.training):
#         #     obj_pre_rep = self.untreated_obj_feat.view(1, -1).expand(batch_size, -1)
#         # else:
#         #     obj_pre_rep = cat((x, obj_embed, pos_embed), -1)
#
#         # 获取 boxes_per_cls
#         boxes_per_cls = None
#         if self.mode == 'sgdet' and not self.training:
#             boxes_per_cls = cat([proposal.get_field('boxes_per_cls') for proposal in proposals], dim=0)
#         # ---------------------------------------------------------------------
#         # 【修改 3】 运行物体分类 LSTM (Blind to Global Position)
#         # ---------------------------------------------------------------------
#         # obj_ctx 内部会排序(sort)，运行 LSTM，然后逆序还原(unsort)
#         # 所以出来的 obj_ctx 和 obj_preds 顺序与输入的 proposals 是一一对应的
#         obj_dists, obj_preds, obj_ctx, perm, inv_perm, ls_transposed = self.obj_ctx(
#             obj_pre_rep, proposals, obj_labels, boxes_per_cls, ctx_average=ctx_average, OBB=OBB
#         )
#
#         # ---------------------------------------------------------------------
#         # 【修改 4】 构建关系预测特征 (Edge Pre Rep) - 注入全局位置
#         # ---------------------------------------------------------------------
#         obj_embed2 = self.obj_embed2(obj_preds.long())
#
#         if (all_average or ctx_average) and self.effect_analysis and (not self.training):
#             # Causal Effect Analysis 模式 (通常推理用)
#             # 需要注意 untreated_edg_feat 的维度匹配
#             obj_rel_rep = cat((self.untreated_edg_feat.view(1, -1).expand(batch_size, -1), obj_ctx), dim=-1)
#         else:
#             # 正常模式：
#             # 拼接: 语义(obj_embed2) + 视觉(x) + 上下文(obj_ctx) + 全局位置(global_pos_embed)
#             # 对应 __init__ 里的: input_size=self.embed_dim + self.obj_dim + self.hidden_dim + 4
#
#             # 视觉 x 和 obj_ctx 已经是对齐原始 proposals 顺序的
#             # global_pos_embed 也是对齐原始 proposals 顺序的
#             # 直接拼接即可
#             obj_rel_rep = cat((obj_embed2, x, obj_ctx, global_pos_embed), -1)
#
#             # ---------------------------------------------------------------------
#         # 【修改 5】 运行关系 LSTM (Sees Global Position)
#         # ---------------------------------------------------------------------
#         # edge_ctx 内部会再次利用 perm 对 obj_rel_rep 进行排序，所以这里拼接是安全的
#         edge_ctx = self.edge_ctx(obj_rel_rep, perm=perm, inv_perm=inv_perm, ls_transposed=ls_transposed)
#
#         # memorize average feature
#         if self.training and self.effect_analysis:
#             self.untreated_obj_feat = self.moving_average(self.untreated_obj_feat, obj_pre_rep)
#             # 注意这里存 buffer 时也要加上 global_pos_embed
#             # 但 x 和 obj_embed2 不包含 global，所以 buffer 存这部分，forward 时再拼？
#             # 为了简单，untreated_edg_feat 存 (obj_embed2 + x + global) 比较合理
#             self.untreated_edg_feat = self.moving_average(
#                 self.untreated_edg_feat,
#                 cat((obj_embed2, x, global_pos_embed), -1)
#             )
#
#         return obj_dists, obj_preds, edge_ctx, None
