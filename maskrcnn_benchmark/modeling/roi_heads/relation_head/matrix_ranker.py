# relation/matrix_ranker.py
import torch
import torch.nn as nn
import torch.nn.functional as F

def _build_subgraph(pairs: torch.Tensor, device: torch.device):
    # pairs:[P,2](long) → 子图节点 U:[M], 子图内 pairs_sub:[P,2], 候选掩码 cand_mask:[M,M](bool)
    flat = pairs.reshape(-1)
    U, inv = torch.unique(flat, return_inverse=True)
    pairs_sub = inv.view(-1, 2)
    M = int(U.numel())
    cand_mask = torch.zeros((M, M), dtype=torch.bool, device=device)
    cand_mask[pairs_sub[:, 0], pairs_sub[:, 1]] = True
    return U, pairs_sub, cand_mask

def _cosine_matrix(sub_emb: torch.Tensor, obj_emb: torch.Tensor):
    # sub,obj:[M,D] → [M,M] 余弦相似度
    sub = F.normalize(sub_emb, dim=-1)
    obj = F.normalize(obj_emb, dim=-1)
    return sub @ obj.t()

def _build_geo_mask(centers_xy: torch.Tensor, knn_k: int):
    # centers_xy:[M,2](float) → [M,M] bool，每行仅保留 K 个最近邻（排除自身）
    device = centers_xy.device
    M = int(centers_xy.size(0))
    if M == 0:
        return torch.zeros((0, 0), dtype=torch.bool, device=device)
    # 距离矩阵
    diff = centers_xy[:, None, :] - centers_xy[None, :, :]
    dist2 = (diff * diff).sum(-1)  # [M,M]
    # 自身置大，避免选中
    dist2 = dist2 + torch.eye(M, device=device) * 1e12
    k = min(knn_k, M - 1) if M > 1 else 0
    if k <= 0:
        # 只允许非对角（除自身外全允许）
        mask = ~torch.eye(M, dtype=torch.bool, device=device)
        return mask
    idx = torch.topk(dist2, k=k, largest=False, dim=-1).indices  # [M,k]
    mask = torch.zeros((M, M), dtype=torch.bool, device=device)
    row = torch.arange(M, device=device)[:, None].expand_as(idx)
    mask[row, idx] = True
    return mask  # [M,M] bool

class MatrixLearner(nn.Module):
    # 轻量 2D CNN：多通道输入 + 门控 + 残差
    def __init__(self, in_ch=2, mid=64, alpha=0.2):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Conv2d(in_ch, mid, 7, padding=3), nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, 7, padding=3), nn.ReLU(inplace=True),
            nn.Conv2d(mid, 1, 7, padding=3)
        )
        self.gate = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, 1, 3, padding=1), nn.Sigmoid()
        )
        self.alpha = alpha

    def forward(self, base_imp, cand_mask, geo_mask=None, ppg_mat=None, sema_mask=None):
        # base_imp:[M,M]；其余 [M,M]；返回 score_mat:[M,M]
        M = base_imp.size(0)
        feats = [base_imp.unsqueeze(0).unsqueeze(0), cand_mask.unsqueeze(0).unsqueeze(0).float()]
        if geo_mask is not None:
            feats.append(geo_mask.unsqueeze(0).unsqueeze(0).float())
        if ppg_mat is not None:
            z = (ppg_mat - ppg_mat.mean()) / (ppg_mat.std() + 1e-6)
            feats.append((-z).unsqueeze(0).unsqueeze(0))
        if sema_mask is not None:
            feats.append(sema_mask.unsqueeze(0).unsqueeze(0).float())
        x = torch.cat(feats, dim=1)  # [1,C,M,M]

        gate  = self.gate(x)                             # [1,1,M,M]
        delta = self.scorer(x)                           # [1,1,M,M]
        score = gate * (base_imp.unsqueeze(0).unsqueeze(0) + self.alpha * delta)

        # 强约束遮蔽
        eye = torch.eye(M, device=score.device, dtype=torch.bool).view(1,1,M,M)
        score = score.masked_fill(eye, float('-inf'))  # 禁止自连接
        score = score.masked_fill(~cand_mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        if geo_mask is not None:
            score = score.masked_fill(~geo_mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        if sema_mask is not None:
            score = score.masked_fill(~sema_mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        return score.squeeze(0).squeeze(0)

class MatrixPairRanker(nn.Module):
    """
    负责：全图候选对排序 + 截断；内部用 MatrixLearner；复用 roi_head 提 ROI 特征。
    """
    def __init__(self, cfg, num_obj_feat_dim=1024):
        super().__init__()
        ml_cfg = cfg.MODEL.RELATION_ML
        proj = int(ml_cfg.get("PROJ_DIM", 256))
        mid  = int(ml_cfg.get("MID", 64))
        alpha = float(ml_cfg.get("ALPHA", 0.2))
        in_ch = 2  # base_imp + cand_mask 起步
        if bool(ml_cfg.get("ADD_GEO_MASK", False)): in_ch += 1
        if bool(ml_cfg.get("ADD_PPG", False)):      in_ch += 1
        if bool(ml_cfg.get("ADD_SEMA", False)):     in_ch += 1

        self.sub_fc = nn.Linear(num_obj_feat_dim, proj)
        self.obj_fc = nn.Linear(num_obj_feat_dim, proj)
        self.mxl = MatrixLearner(in_ch=in_ch, mid=mid, alpha=alpha)

        # 保存 cfg
        self.cfg = cfg

    @torch.no_grad()
    def _extract_roi_feats_global(self, unpadded_ori_img, roi_head, boxlist, S=1024):
        """
        缩放原图 → 提 backbone 特征 → ROI 提特征 → bbox_head(flag=True) 得到 [N, C] 特征
        兼容 OBB/HBB：根据 bbox shape 分支 rbbox2roi 或 bbox2roi
        """
        device = unpadded_ori_img.device
        # 1) 缩放原图到 S×S 提特征
        g_img = F.interpolate(unpadded_ori_img.unsqueeze(0), size=(S, S), mode='bilinear', align_corners=False)
        features_global = roi_head.backbone(g_img) if hasattr(roi_head, "backbone") else roi_head.extract_feat(g_img)

        # 2) 生成 rois（list[tensor]）
        if boxlist.bbox.size(1) == 5 and hasattr(roi_head, "rbbox2roi"):
            rois = roi_head.rbbox2roi([boxlist.bbox])
        else:
            # 若无 OBB 则走 HBB；需 roi_head.bbox2roi 存在
            rois = roi_head.bbox2roi([boxlist.bbox]) if hasattr(roi_head, "bbox2roi") else roi_head.rbbox2roi([boxlist.bbox])

        # 3) ROI 特征提取
        n_in = roi_head.bbox_roi_extractor.num_inputs
        roi_fea = roi_head.bbox_roi_extractor(features_global[:n_in], rois)
        roi_feats = roi_head.bbox_head(roi_fea, flag=True)  # [N, C]
        return roi_feats  # [N,1024]

    @torch.no_grad()
    def rank_pairs(self, unpadded_ori_img, img_info, boxlist, rel_pairs, rel_labels, roi_head, use_geo=False, ppg_vec=None):
        """
        返回：trimmed_pairs, trimmed_labels(可为 None), pair_scores（排序后）
        - unpadded_ori_img: [3,H,W] 原图
        - boxlist: proposals（BoxList），xywha 或 xyxy
        - rel_pairs: [P,2] long
        - rel_labels: [P] long or None
        - roi_head: 你的 roi_head（含 rbbox2roi/bbox_roi_extractor/bbox_head(flag=True)）
        """
        device = unpadded_ori_img.device
        if rel_pairs is None or rel_pairs.numel() == 0:
            return rel_pairs, rel_labels, None

        S = int(getattr(self.cfg.PATCHING, "MODEL_INPUT_SIZE", 1024))
        # 1) 全图 ROI 特征
        roi_feats = self._extract_roi_feats_global(unpadded_ori_img, roi_head, boxlist, S=S)  # [N,1024]

        # 2) 子图
        U, pairs_sub, cand_mask = _build_subgraph(rel_pairs, device=device)
        roi_U = roi_feats[U]  # [M,1024]
        # 3) 基础重要度矩阵
        base_imp = _cosine_matrix(self.sub_fc(roi_U), self.obj_fc(roi_U))  # [M,M]

        # 4) geo_mask（可选）
        geo_mask = None
        if use_geo and int(self.cfg.MODEL.RELATION_ML.get("GEO_KNN_K", 64)) > 0:
            # 提取中心点：OBB xywha 前两列即中心；HBB 用 (x1+x2)/2,(y1+y2)/2
            if boxlist.bbox.size(1) == 5:
                centers = boxlist.bbox[:, :2]  # [N,2]
            else:
                b = boxlist.bbox
                centers = torch.stack([(b[:, 0] + b[:, 2]) * 0.5, (b[:, 1] + b[:, 3]) * 0.5], dim=-1)
            centers_U = centers[U].float()  # [M,2]
            geo_mask = _build_geo_mask(centers_U, int(self.cfg.MODEL.RELATION_ML["GEO_KNN_K"]))  # [M,M] bool

        # 5) ppg_mat（可选通道，位置值）
        ppg_mat = None
        if (ppg_vec is not None) and bool(self.cfg.MODEL.RELATION_ML.get("ADD_PPG", False)):
            M = int(U.numel())
            ppg_mat = torch.zeros((M, M), device=device, dtype=ppg_vec.dtype)
            ppg_mat[pairs_sub[:, 0], pairs_sub[:, 1]] = ppg_vec  # 仅候选位置有值

        # 6) 语义先验（可选，示例占位：全 True）
        sema_mask = None
        if bool(self.cfg.MODEL.RELATION_ML.get("ADD_SEMA", False)):
            sema_mask = torch.ones_like(cand_mask)

        # 7) 矩阵学习器打分
        score_mat = self.mxl(base_imp, cand_mask, geo_mask=geo_mask, ppg_mat=ppg_mat, sema_mask=sema_mask)
        pair_scores = score_mat[pairs_sub[:, 0], pairs_sub[:, 1]]  # [P]

        # 8) 截断与保留策略
        K_win = int(self.cfg.MODEL.RELATION_ML.get("TOPK", 10000))
        K_win = min(K_win, pair_scores.numel())
        if self.training and (rel_labels is not None):
            pos_idx = (rel_labels > 0).nonzero(as_tuple=False).squeeze(1)
            neg_idx = (rel_labels <= 0).nonzero(as_tuple=False).squeeze(1)
            neg_k = max(0, min(K_win - int(pos_idx.numel()), int(neg_idx.numel())))
            keep = pos_idx
            if neg_k > 0:
                keep_neg = torch.topk(pair_scores[neg_idx], k=neg_k, largest=True).indices
                keep = torch.cat([keep, neg_idx[keep_neg]], dim=0)
        else:
            keep = torch.topk(pair_scores, k=K_win, largest=True).indices

        trimmed_pairs  = rel_pairs[keep]
        trimmed_labels = rel_labels[keep] if rel_labels is not None else None
        trimmed_scores = pair_scores[keep]
        return trimmed_pairs, trimmed_labels, trimmed_scores
