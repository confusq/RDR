# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
import torch
from torch.nn import functional as F
import numpy as np
import numpy.random as npr

from maskrcnn_benchmark.modeling.box_coder import BoxCoder
from maskrcnn_benchmark.structures.boxlist_ops import boxlist_iou
from maskrcnn_benchmark.modeling.utils import cat
from mmcv.ops import box_iou_rotated
from mmdet.core.bbox.iou_calculators import bbox_overlaps

class RelationSampling(object):
    def __init__(
        self,
        fg_thres,
        require_overlap,
        num_sample_per_gt_rel,
        batch_size_per_image,
        positive_fraction,
        use_gt_box,
        test_overlap,
        Type,
        mbs
    ):
        self.fg_thres = fg_thres
        self.require_overlap = require_overlap
        self.num_sample_per_gt_rel = num_sample_per_gt_rel
        self.batch_size_per_image = batch_size_per_image
        self.positive_fraction = positive_fraction
        self.use_gt_box = use_gt_box
        self.test_overlap = test_overlap
        self.type = Type
        self.mbs = mbs

    def prepare_test_pairs(self, device, proposals, return_scores=False, topk_per_node=-1):
        rel_pair_idxs = []
        rel_pair_scores = []  # 仅当 return_scores=True 填充
        for p in proposals:
            if len(p) == 0:
                rel_pair_idxs.append(torch.zeros((1, 2), dtype=torch.int64, device=device))
                if return_scores:
                    rel_pair_scores.append(torch.zeros((1,), dtype=torch.float32, device=device))
                continue
            n = len(p)
            # 候选矩阵
            cand_matrix = torch.ones((n, n), device=device) - torch.eye(n, device=device)
            if (not self.use_gt_box) and self.test_overlap:
                if p.mode == 'xywha':
                    iou_matrix = box_iou_rotated(p.bbox.float(), p.bbox.float())  # (n,n)
                else:
                    iou_matrix = boxlist_iou(p, p)  # (n,n)
                cand_matrix = cand_matrix.byte() & iou_matrix.gt(0).byte()

            idxs = torch.nonzero(cand_matrix, as_tuple=False).view(-1, 2)
            if len(idxs) == 0:
                rel_pair_idxs.append(torch.zeros((1, 2), dtype=torch.int64, device=device))
                if return_scores:
                    rel_pair_scores.append(torch.zeros((1,), dtype=torch.float32, device=device))
                continue

            rel_pair_idxs.append(idxs)

            if return_scores:
                # IoU 先验
                if (not self.use_gt_box) and self.test_overlap:
                    iou_ij = iou_matrix[idxs[:, 0], idxs[:, 1]].clamp(min=0).to(torch.float32)
                else:
                    if p.mode == 'xywha':
                        iou_full = box_iou_rotated(p.bbox.float(), p.bbox.float())
                    else:
                        iou_full = boxlist_iou(p, p)
                    iou_ij = iou_full[idxs[:, 0], idxs[:, 1]].clamp(min=0).to(torch.float32)

                # 距离核（中心距离越近越高）
                b = p.bbox.float()
                if p.mode == 'xywha':
                    cx, cy = b[:, 0], b[:, 1]
                    diag = torch.sqrt((b[:, 2].clamp(min=1e-3)) ** 2 + (b[:, 3].clamp(min=1e-3)) ** 2)
                else:
                    cx = (b[:, 0] + b[:, 2]) * 0.5
                    cy = (b[:, 1] + b[:, 3]) * 0.5
                    diag = torch.sqrt((b[:, 2] - b[:, 0]).clamp(min=1e-3) ** 2 +
                                      (b[:, 3] - b[:, 1]).clamp(min=1e-3) ** 2)
                tau = diag.median().clamp(min=1.0)
                dx = (cx[idxs[:, 0]] - cx[idxs[:, 1]]).abs()
                dy = (cy[idxs[:, 0]] - cy[idxs[:, 1]]).abs()
                dist = torch.sqrt(dx * dx + dy * dy)
                dist_score = torch.exp(-dist / (0.75 * tau))  # 经验系数

                # 目标置信（来自 predict_logits）：非背景概率
                if p.has_field('pred_scores'):
                    obj = p.get_field('pred_scores').float()
                    obj_pair = torch.minimum(obj[idxs[:, 0]], obj[idxs[:, 1]])
                elif p.has_field('predict_logits'):
                    logits = p.get_field('predict_logits').float()  # (n,C+1)
                    prob = torch.softmax(logits, dim=1)
                    obj = 1.0 - prob[:, 0]  # 非背景概率
                    obj_pair = torch.minimum(obj[idxs[:, 0]], obj[idxs[:, 1]])
                else:
                    obj_pair = torch.ones((idxs.size(0),), device=device)

                # 组合分数（可调权重）
                s = 0.5 * iou_ij + 0.5 * dist_score
                s = (s * obj_pair.sqrt()).clamp(0, 1)

                # 可选：按每个节点仅保留 topk_per_node 个高分邻接，控规模
                if topk_per_node is not None and topk_per_node > 0:
                    # scatter topk per row node
                    keep_mask = torch.zeros_like(s, dtype=torch.bool)
                    for u in torch.unique(idxs[:, 0]):
                        row = (idxs[:, 0] == u)
                        if row.any():
                            k = min(topk_per_node, int(row.sum().item()))
                            topk = torch.topk(s[row], k=k, largest=True).indices
                            ind_row = torch.nonzero(row, as_tuple=False).view(-1)
                            keep_mask[ind_row[topk]] = True
                    idxs = idxs[keep_mask]
                    s = s[keep_mask]

                    # 更新返回的 pair
                    rel_pair_idxs[-1] = idxs

                rel_pair_scores.append(s)

        if return_scores:
            return rel_pair_idxs, rel_pair_scores
        return rel_pair_idxs

    def gtbox_relsample(self, proposals, targets):
        """
        GTBOX 模式：
          - proposals 与 targets 一一对应
          - FG: tgt_rel_matrix > 0 的 (h,t)
          - BG: 其余 off-diagonal pairs（可选排除反向）
        目标：
          - 保证每张图最终关系对数 K <= batch_size_per_image，避免 UnionFE OOM
        """
        assert self.use_gt_box

        rel_idx_pairs = []
        rel_labels = []
        rel_sym_binarys = []

        B = int(self.batch_size_per_image)

        # True: 有向（只去掉 (h,t)）
        # False: 无向（去掉 (h,t) 和 (t,h)）
        rel_is_directed = getattr(self, "rel_is_directed", True)

        # 正样本上限：必须 <= B
        pos_cap = min(int(getattr(self, "mbs", B)), B)

        for img_id, (proposal, target) in enumerate(zip(proposals, targets)):
            device = proposal.bbox.device
            num_prp = proposal.bbox.shape[0]
            assert num_prp == target.bbox.shape[0]

            tgt_rel_matrix = target.get_field("relation")  # 不强制搬到 GPU

            # ===== FG =====
            tgt_pair_idxs = torch.nonzero(tgt_rel_matrix > 0, as_tuple=False)  # (Fg,2) 可能在 CPU
            fg_raw = int(tgt_pair_idxs.shape[0])

            if tgt_pair_idxs.numel() > 0:
                tgt_head_idxs = tgt_pair_idxs[:, 0]
                tgt_tail_idxs = tgt_pair_idxs[:, 1]
                tgt_rel_labs = tgt_rel_matrix[tgt_head_idxs, tgt_tail_idxs].to(torch.long)
            else:
                tgt_rel_labs = torch.zeros((0,), dtype=torch.long)

            # 把 FG 的 idx/labs 搬到 device（后续会喂给 GPU 模型）
            tgt_pair_idxs = tgt_pair_idxs.to(device=device, dtype=torch.long)
            tgt_rel_labs = tgt_rel_labs.to(device=device, dtype=torch.long)

            # ===== sym binary mask（建议 bool，更稳）=====
            binary_rel = torch.zeros((num_prp, num_prp), dtype=torch.bool, device=device)
            if tgt_pair_idxs.numel() > 0:
                binary_rel[tgt_pair_idxs[:, 0], tgt_pair_idxs[:, 1]] = True
                binary_rel[tgt_pair_idxs[:, 1], tgt_pair_idxs[:, 0]] = True
            rel_sym_binarys.append(binary_rel)

            # ===== BG candidates =====
            rel_poss = torch.ones((num_prp, num_prp), dtype=torch.bool, device=device)
            rel_poss.fill_diagonal_(False)

            if tgt_pair_idxs.numel() > 0:
                h = tgt_pair_idxs[:, 0]
                t = tgt_pair_idxs[:, 1]
                rel_poss[h, t] = False
                if not rel_is_directed:
                    rel_poss[t, h] = False

            bg_candidates = torch.nonzero(rel_poss, as_tuple=False)  # on GPU

            # ===== 1) 下采样 FG 到 pos_cap =====
            if tgt_pair_idxs.shape[0] > pos_cap:
                perm = torch.randperm(tgt_pair_idxs.shape[0], device=device)[:pos_cap]
                tgt_pair_idxs = tgt_pair_idxs[perm]
                tgt_rel_labs = tgt_rel_labs[perm]

            num_fg = int(tgt_pair_idxs.shape[0])

            # ===== 2) BG 补齐到 B =====
            num_bg = max(0, B - num_fg)

            if num_bg > 0 and bg_candidates.numel() > 0:
                if bg_candidates.shape[0] > num_bg:
                    perm = torch.randperm(bg_candidates.shape[0], device=device)[:num_bg]
                    bg_samples = bg_candidates[perm]
                else:
                    bg_samples = bg_candidates
            else:
                bg_samples = tgt_pair_idxs.new_empty((0, 2))

            # ===== 3) 拼接 =====
            img_rel_idxs = torch.cat([tgt_pair_idxs, bg_samples], dim=0)
            img_rel_labels = torch.cat(
                [tgt_rel_labs, torch.zeros((bg_samples.shape[0],), dtype=torch.long, device=device)],
                dim=0
            )

            # ===== 4) K==0 兜底 =====
            if img_rel_idxs.shape[0] == 0 and num_prp >= 2:
                img_rel_idxs = torch.tensor([[0, 1]], dtype=torch.long, device=device)
                img_rel_labels = torch.zeros((1,), dtype=torch.long, device=device)

            # ===== 5) 再保险：绝不超过 B =====
            if img_rel_idxs.shape[0] > B:
                perm = torch.randperm(img_rel_idxs.shape[0], device=device)[:B]
                img_rel_idxs = img_rel_idxs[perm]
                img_rel_labels = img_rel_labels[perm]

            rel_idx_pairs.append(img_rel_idxs)
            rel_labels.append(img_rel_labels)

            # 建议你先打开一次这个打印确认 K 已经被压到 <=B
            # print(f"[gtbox_relsample][img{img_id}] N={num_prp} FG_raw={fg_raw} "
            #       f"FG_used={num_fg} BG_used={bg_samples.shape[0]} K={img_rel_idxs.shape[0]} "
            #       f"B={B} pos_cap={pos_cap} directed={rel_is_directed}")

        return proposals, rel_labels, rel_idx_pairs, rel_sym_binarys

    def _modify_relation_matrix(self, tgt_rel_matrix, tgt_labels, result):
        tgt_pair_idxs = torch.nonzero(tgt_rel_matrix > 0)
        tgt_head_idxs = tgt_pair_idxs[:, 0]
        tgt_tail_idxs = tgt_pair_idxs[:, 1]
        tgt_rel_labs = tgt_rel_matrix[tgt_head_idxs, tgt_tail_idxs]

        for idx in range(tgt_pair_idxs.shape[0]):
            head_idx = tgt_head_idxs[idx]
            tail_idx = tgt_tail_idxs[idx]
            rel_label = tgt_rel_labs[idx]
            head_label = tgt_labels[head_idx].item()
            tail_label = tgt_labels[tail_idx].item()
            if (head_label, tail_label, rel_label.item()) in result:
                tgt_rel_matrix[head_idx, tail_idx] = 0
        return tgt_rel_matrix

    def detect_relsample(self, proposals, targets, return_scores=False):
        self.num_pos_per_img = self.mbs
        rel_idx_pairs, rel_labels, rel_sym_binarys, rel_scores = [], [], [], []

        for proposal, target in zip(proposals, targets):
            device = proposal.bbox.device
            prp_box = proposal.bbox.float()
            prp_lab = proposal.get_field("labels").long().to(device)
            tgt_box = target.bbox.float().to(device)
            tgt_lab = target.get_field("labels").long().to(device)
            tgt_rel_matrix = target.get_field("relation").to(device)

            # IoU(target, proposal)
            if "OBB" in self.type:
                ious_tp = box_iou_rotated(tgt_box, prp_box)  # [T,P]
            elif "HBB" in self.type:
                ious_tp = bbox_overlaps(tgt_box, prp_box)
                if not torch.is_tensor(ious_tp):
                    ious_tp = torch.as_tensor(ious_tp, dtype=torch.float32, device=device)
                else:
                    ious_tp = ious_tp.to(device)
            else:
                ious_tp = boxlist_iou(target, proposal).to(device)

            is_match = (tgt_lab[:, None] == prp_lab[None]) & (ious_tp > self.fg_thres)

            # Proposal 自 IoU（控制是否需重叠）
            if "OBB" in self.type:
                prp_self_iou = box_iou_rotated(prp_box, prp_box)  # [P,P]
            elif "HBB" in self.type:
                prp_self_iou = bbox_overlaps(prp_box, prp_box)
                if not torch.is_tensor(prp_self_iou):
                    prp_self_iou = torch.as_tensor(prp_self_iou, dtype=torch.float32, device=device)
                else:
                    prp_self_iou = prp_self_iou.to(device)
            else:
                prp_self_iou = boxlist_iou(proposal, proposal).to(device)

            P = prp_box.size(0)
            if self.require_overlap and (not self.use_gt_box):
                rel_possibility = (prp_self_iou > 0) & (prp_self_iou < 1)
            else:
                rel_possibility = torch.ones((P, P), dtype=torch.bool, device=device)
                rel_possibility.fill_diagonal_(False)

            # 背景：去掉背景类
            bg_mask = (prp_lab == 0)
            rel_possibility[bg_mask] = False
            rel_possibility[:, bg_mask] = False

            # 采样
            img_rel_triplets, fg_scores, binary_rel = self.motif_rel_fg_bg_sampling(
                device, tgt_rel_matrix, ious_tp, is_match, rel_possibility
            )

            # 距离核（BG 分数）
            if "OBB" in self.type and prp_box.size(1) == 5:
                cx, cy = prp_box[:, 0], prp_box[:, 1]
                diag = torch.sqrt(prp_box[:, 2].clamp(min=1e-3) ** 2 + prp_box[:, 3].clamp(min=1e-3) ** 2)
            else:
                cx = (prp_box[:, 0] + prp_box[:, 2]) * 0.5
                cy = (prp_box[:, 1] + prp_box[:, 3]) * 0.5
                diag = torch.sqrt((prp_box[:, 2] - prp_box[:, 0]).clamp(min=1e-3) ** 2 +
                                  (prp_box[:, 3] - prp_box[:, 1]).clamp(min=1e-3) ** 2)
            tau = diag.median().clamp(min=1.0)

            img_scores = torch.zeros((img_rel_triplets.size(0),), dtype=torch.float32, device=device)
            fg_mask = (img_rel_triplets[:, 2] > 0)
            if fg_mask.any():
                assert fg_scores.numel() == int(fg_mask.sum()), "fg_scores size mismatch"
                img_scores[fg_mask] = fg_scores.clamp(0, 1)
            bg_inds = torch.nonzero(~fg_mask, as_tuple=False).view(-1)
            if bg_inds.numel() > 0:
                h = img_rel_triplets[bg_inds, 0];
                t = img_rel_triplets[bg_inds, 1]
                dist = torch.sqrt((cx[h] - cx[t]).abs() ** 2 + (cy[h] - cy[t]).abs() ** 2)
                img_scores[bg_inds] = torch.exp(-dist / (0.75 * tau))

            rel_idx_pairs.append(img_rel_triplets[:, :2].to(torch.long))
            rel_labels.append(img_rel_triplets[:, 2].to(torch.long))
            rel_sym_binarys.append(binary_rel.to(torch.long))
            rel_scores.append(img_scores)

        return (proposals, rel_labels, rel_idx_pairs, rel_sym_binarys, rel_scores) if return_scores \
            else (proposals, rel_labels, rel_idx_pairs, rel_sym_binarys)

    def motif_rel_fg_bg_sampling(self, device, tgt_rel_matrix, ious_tp, is_match, rel_possibility):
        tgt_pair_idxs = torch.nonzero(tgt_rel_matrix > 0, as_tuple=False)
        tgt_head_idxs = tgt_pair_idxs[:, 0]
        tgt_tail_idxs = tgt_pair_idxs[:, 1]
        tgt_rel_labs = tgt_rel_matrix[tgt_head_idxs, tgt_tail_idxs]

        P = is_match.shape[-1]
        rel_poss = rel_possibility.clone()  # 避免外部被意外修改
        binary_rel = torch.zeros((P, P), dtype=torch.long, device=device)

        fg_triplets, fg_scores_list = [], []

        for gh, gt, lab in zip(tgt_head_idxs.tolist(), tgt_tail_idxs.tolist(), tgt_rel_labs.tolist()):
            Hc = torch.nonzero(is_match[gh], as_tuple=False).squeeze(1)
            Tc = torch.nonzero(is_match[gt], as_tuple=False).squeeze(1)
            if Hc.numel() == 0 or Tc.numel() == 0:
                continue

            H = Hc.view(-1, 1).expand(-1, Tc.numel()).reshape(-1)
            T = Tc.view(1, -1).expand(Hc.numel(), -1).reshape(-1)
            valid = (H != T)
            H, T = H[valid], T[valid]
            if H.numel() == 0:
                continue

            binary_rel[H, T] = 1
            binary_rel[T, H] = 1
            rel_poss[H, T] = False
            rel_poss[T, H] = False

            scores = (ious_tp[gh, H] * ious_tp[gt, T]).clamp(min=0).float()
            if H.numel() > self.num_sample_per_gt_rel:
                probs = scores.clone()
                probs = probs + (probs <= 0).to(probs.dtype) * 1e-8
                probs = probs / probs.sum()
                sel = torch.multinomial(probs, num_samples=self.num_sample_per_gt_rel, replacement=False)
                H, T, scores = H[sel], T[sel], scores[sel]

            fg_triplets.append(torch.stack([H, T, torch.full_like(H, lab)], dim=1))
            fg_scores_list.append(scores)

        if len(fg_triplets) == 0:
            fg_triplets_all = torch.zeros((0, 3), dtype=torch.long, device=device)
            fg_scores_all = torch.zeros((0,), dtype=torch.float32, device=device)
        else:
            fg_triplets_all = torch.cat(fg_triplets, dim=0).to(torch.long)
            fg_scores_all = torch.cat(fg_scores_list, dim=0).to(torch.float32)
            if fg_triplets_all.size(0) > self.num_pos_per_img:
                perm = torch.randperm(fg_triplets_all.size(0), device=device)[:self.num_pos_per_img]
                fg_triplets_all = fg_triplets_all[perm]
                fg_scores_all = fg_scores_all[perm]

        bg_inds = torch.nonzero(rel_poss, as_tuple=False).view(-1, 2).to(torch.long)
        bg_triplets = torch.cat([bg_inds, torch.zeros((bg_inds.size(0), 1), dtype=torch.long, device=device)], dim=1)

        num_bg_need = max(0, int(self.batch_size_per_image) - int(fg_triplets_all.size(0)))
        if bg_triplets.size(0) > num_bg_need > 0:
            perm = torch.randperm(bg_triplets.size(0), device=device)[:num_bg_need]
            bg_triplets = bg_triplets[perm]
        elif num_bg_need == 0:
            bg_triplets = torch.zeros((0, 3), dtype=torch.long, device=device)
        #
        # if fg_triplets_all.size(0) == 0 and bg_triplets.size(0) == 0:
        #     bg_triplets = torch.zeros((1, 3), dtype=torch.long, device=device)
        # motif_rel_fg_bg_sampling() 中
        if fg_triplets_all.size(0) == 0 and bg_triplets.size(0) == 0:
            if P >= 2:
                bg_triplets = torch.tensor([[0, 1, 0]], dtype=torch.long, device=device)  # 任意合法 BG pair
            else:
                bg_triplets = torch.zeros((0, 3), dtype=torch.long, device=device)  # 没法构造就返回空

        img_rel_triplets = torch.cat([fg_triplets_all, bg_triplets], dim=0)
        return img_rel_triplets, fg_scores_all, binary_rel

    #
    # def detect_relsample(self, proposals, targets):
    #     # corresponding to rel_assignments function in neural-motifs
    #     """
    #     The input proposals are already processed by subsample function of box_head,
    #     in this function, we should only care about fg box, and sample corresponding fg/bg relations
    #     Note: this function keeps a state.
    #
    #     Arguments:
    #         proposals (list[BoxList])  contain fields: labels, predict_logits
    #         targets (list[BoxList]) contain fields: labels
    #     """
    #     self.num_pos_per_img = self.mbs # int(self.batch_size_per_image * self.positive_fraction)  256 HBB
    #     rel_idx_pairs = []
    #     rel_labels = []
    #     rel_sym_binarys = []
    #     for img_id, (proposal, target) in enumerate(zip(proposals, targets)):
    #         device = proposal.bbox.device
    #         prp_box = proposal.bbox
    #         prp_lab = proposal.get_field("labels").long()
    #         tgt_box = target.bbox
    #         tgt_lab = target.get_field("labels").long().cuda()
    #         tgt_rel_matrix = target.get_field("relation") # [tgt, tgt]
    #         # IoU matching
    #
    #
    #         ### RS
    #         if "OBB" in self.type:
    #             ious = torch.tensor(box_iou_rotated(  # 533,1003
    #                 target.bbox.float().cuda(),
    #                 prp_box.float()).cpu().numpy()).cuda()
    #         elif "HBB" in self.type:
    #             ious = torch.tensor(bbox_overlaps(  # 533,1003
    #                 target.bbox.float().cuda(),
    #                 prp_box.float()).cpu().numpy()).cuda()
    #         else:
    #             ious = boxlist_iou(target, proposal)  # [tgt, prp]
    #
    #         is_match = (tgt_lab[:,None] == prp_lab[None]) & (ious > self.fg_thres) # [tgt, prp] need to be done
    #         # Proposal self IoU to filter non-overlap
    #         ## RS
    #         if "OBB" in self.type:
    #             prp_self_iou = torch.tensor(box_iou_rotated(  # 533,1003
    #                 prp_box.float(),
    #                 prp_box.float()).cpu().numpy()).cuda()
    #         elif "HBB" in self.type:
    #             prp_self_iou = torch.tensor(bbox_overlaps(  # 533,1003
    #                 prp_box.float(),
    #                 prp_box.float()).cpu().numpy()).cuda()
    #         else:
    #             prp_self_iou = boxlist_iou(proposal, proposal)  # [prp, prp]
    #
    #
    #        # prp_self_iou = boxlist_iou(proposal, proposal)  # [prp, prp]
    #         if self.require_overlap and (not self.use_gt_box):
    #             rel_possibility = (prp_self_iou > 0) & (prp_self_iou < 1)  # not self & intersect
    #         else:
    #             num_prp = prp_box.shape[0]
    #             rel_possibility = torch.ones((num_prp, num_prp), device=device).long() - torch.eye(num_prp, device=device).long()
    #         # only select relations between fg proposals
    #         rel_possibility[prp_lab == 0] = 0
    #         rel_possibility[:, prp_lab == 0] = 0
    #
    #         img_rel_triplets, binary_rel = self.motif_rel_fg_bg_sampling(device, tgt_rel_matrix, ious, is_match, rel_possibility)
    #         rel_idx_pairs.append(img_rel_triplets[:, :2]) # (num_rel, 2),  (sub_idx, obj_idx)
    #         rel_labels.append(img_rel_triplets[:, 2]) # (num_rel, )
    #         rel_sym_binarys.append(binary_rel)
    #
    #     return proposals, rel_labels, rel_idx_pairs, rel_sym_binarys
    #
    #
    #
    #
    # def motif_rel_fg_bg_sampling(self, device, tgt_rel_matrix, ious, is_match, rel_possibility):
    #     """
    #     prepare to sample fg relation triplet and bg relation triplet
    #     tgt_rel_matrix: # [number_target, number_target]
    #     ious:           # [number_target, num_proposal]
    #     is_match:       # [number_target, num_proposal]
    #     rel_possibility:# [num_proposal, num_proposal]
    #     """
    #     tgt_pair_idxs = torch.nonzero(tgt_rel_matrix > 0)
    #     assert tgt_pair_idxs.shape[1] == 2
    #     tgt_head_idxs = tgt_pair_idxs[:, 0].contiguous().view(-1)
    #     tgt_tail_idxs = tgt_pair_idxs[:, 1].contiguous().view(-1)
    #     tgt_rel_labs = tgt_rel_matrix[tgt_head_idxs, tgt_tail_idxs].contiguous().view(-1)
    #
    #     num_tgt_rels = tgt_rel_labs.shape[0]
    #     # generate binary prp mask
    #     num_prp = is_match.shape[-1]
    #     binary_prp_head = is_match[tgt_head_idxs] # num_tgt_rel, num_prp (matched prp head)
    #     binary_prp_tail = is_match[tgt_tail_idxs] # num_tgt_rel, num_prp (matched prp head)
    #     binary_rel = torch.zeros((num_prp, num_prp), device=device).long()
    #
    #     fg_rel_triplets = []
    #     fg_scores_list = []  # 新增
    #     for i in range(num_tgt_rels):
    #         # generate binary prp mask
    #         bi_match_head = torch.nonzero(binary_prp_head[i] > 0)
    #         bi_match_tail = torch.nonzero(binary_prp_tail[i] > 0)
    #
    #         num_bi_head = bi_match_head.shape[0]
    #         num_bi_tail = bi_match_tail.shape[0]
    #         if num_bi_head > 0 and num_bi_tail > 0:
    #             bi_match_head = bi_match_head.view(1, num_bi_head).expand(num_bi_tail, num_bi_head).contiguous()
    #             bi_match_tail = bi_match_tail.view(num_bi_tail, 1).expand(num_bi_tail, num_bi_head).contiguous()
    #             # binary rel only consider related or not, so its symmetric
    #             binary_rel[bi_match_head.view(-1), bi_match_tail.view(-1)] = 1
    #             binary_rel[bi_match_tail.view(-1), bi_match_head.view(-1)] = 1
    #
    #         tgt_head_idx = int(tgt_head_idxs[i])
    #         tgt_tail_idx = int(tgt_tail_idxs[i])
    #         tgt_rel_lab = int(tgt_rel_labs[i])
    #         # find matching pair in proposals (might be more than one)
    #         prp_head_idxs = torch.nonzero(is_match[tgt_head_idx]).squeeze(1)
    #         prp_tail_idxs = torch.nonzero(is_match[tgt_tail_idx]).squeeze(1)
    #         num_match_head = prp_head_idxs.shape[0]
    #         num_match_tail = prp_tail_idxs.shape[0]
    #         if num_match_head <= 0 or num_match_tail <= 0:
    #             continue
    #         # all combination pairs
    #         prp_head_idxs = prp_head_idxs.view(-1,1).expand(num_match_head,num_match_tail).contiguous().view(-1)
    #         prp_tail_idxs = prp_tail_idxs.view(1,-1).expand(num_match_head,num_match_tail).contiguous().view(-1)
    #         valid_pair = prp_head_idxs != prp_tail_idxs
    #         if valid_pair.sum().item() <= 0:
    #             continue
    #         # remove self-pair
    #         # remove selected pair from rel_possibility
    #         prp_head_idxs = prp_head_idxs[valid_pair]
    #         prp_tail_idxs = prp_tail_idxs[valid_pair]
    #         rel_possibility[prp_head_idxs, prp_tail_idxs] = 0
    #         # construct corresponding proposal triplets corresponding to i_th gt relation
    #         fg_labels = torch.tensor([tgt_rel_lab]*prp_tail_idxs.shape[0], dtype=torch.int64, device=device).view(-1,1)
    #         fg_rel_i = cat((prp_head_idxs.view(-1,1), prp_tail_idxs.view(-1,1), fg_labels), dim=-1).to(torch.int64)
    #         # select if too many corresponding proposal pairs to one pair of gt relationship triplet
    #         # NOTE that in original motif, the selection is based on a ious_score score
    #         if fg_rel_i.shape[0] > self.num_sample_per_gt_rel:
    #             ious_score = (ious[tgt_head_idx, prp_head_idxs] * ious[tgt_tail_idx, prp_tail_idxs]).view(-1).detach().cpu().numpy()
    #             ious_score = ious_score / ious_score.sum()
    #             perm = npr.choice(ious_score.shape[0], p=ious_score, size=self.num_sample_per_gt_rel, replace=False)
    #             fg_rel_i = fg_rel_i[perm]
    #         if fg_rel_i.shape[0] > 0:
    #             fg_rel_triplets.append(fg_rel_i)
    #
    #     # select fg relations
    #     if len(fg_rel_triplets) == 0:
    #         fg_rel_triplets = torch.zeros((0, 3), dtype=torch.int64, device=device)
    #     else:
    #         fg_rel_triplets = cat(fg_rel_triplets, dim=0).to(torch.int64)
    #         if fg_rel_triplets.shape[0] > self.num_pos_per_img:
    #             perm = torch.randperm(fg_rel_triplets.shape[0], device=device)[:self.num_pos_per_img]
    #             fg_rel_triplets = fg_rel_triplets[perm]
    #
    #     # select bg relations
    #     bg_rel_inds = torch.nonzero(rel_possibility>0).view(-1,2)
    #     bg_rel_labs = torch.zeros(bg_rel_inds.shape[0], dtype=torch.int64, device=device)
    #     bg_rel_triplets = cat((bg_rel_inds, bg_rel_labs.view(-1,1)), dim=-1).to(torch.int64)
    #
    #     num_neg_per_img = min(self.batch_size_per_image - fg_rel_triplets.shape[0], bg_rel_triplets.shape[0])
    #     if bg_rel_triplets.shape[0] > 0:
    #         perm = torch.randperm(bg_rel_triplets.shape[0], device=device)[:num_neg_per_img]
    #         bg_rel_triplets = bg_rel_triplets[perm]
    #     else:
    #         bg_rel_triplets = torch.zeros((0, 3), dtype=torch.int64, device=device)
    #
    #     # if both fg and bg is none
    #     if fg_rel_triplets.shape[0] == 0 and bg_rel_triplets.shape[0] == 0:
    #         bg_rel_triplets = torch.zeros((1, 3), dtype=torch.int64, device=device)
    #
    #     return cat((fg_rel_triplets, bg_rel_triplets), dim=0), binary_rel


def make_roi_relation_samp_processor(cfg):
    samp_processor = RelationSampling(
        cfg.MODEL.ROI_HEADS.FG_IOU_THRESHOLD,
        cfg.MODEL.ROI_RELATION_HEAD.REQUIRE_BOX_OVERLAP,
        cfg.MODEL.ROI_RELATION_HEAD.NUM_SAMPLE_PER_GT_REL,
        cfg.MODEL.ROI_RELATION_HEAD.BATCH_SIZE_PER_IMAGE, 
        cfg.MODEL.ROI_RELATION_HEAD.POSITIVE_FRACTION,
        cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX,
        cfg.TEST.RELATION.REQUIRE_OVERLAP,
        cfg.Type,
        cfg.mbs   
    )

    return samp_processor
