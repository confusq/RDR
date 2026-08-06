# maskrcnn_benchmark/modeling/roi_heads/relation_head/ppn.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class PairProposalNetwork(nn.Module):
    def __init__(self, in_dim, proj_dim=256, mid=64, alpha=0.2):
        super().__init__()
        self.sub_proj = nn.Linear(in_dim, proj_dim)
        self.obj_proj = nn.Linear(in_dim, proj_dim)
        # 小 CNN 细化矩阵
        self.ml = nn.Sequential(
            nn.Conv2d(1, mid, 7, padding=3), nn.ReLU(True),
            nn.Conv2d(mid, mid, 7, padding=3), nn.ReLU(True),
            nn.Conv2d(mid, 1, 7, padding=3)
        )
        self.alpha = alpha

    @staticmethod
    def build_cand_mask(props):
        n = len(props)
        dev = props.bbox.device
        if n == 0:
            return torch.zeros((0, 0), dtype=torch.bool, device=dev)
        M = torch.ones((n, n), dtype=torch.bool, device=dev)
        idx = torch.arange(n, device=dev)
        M[idx, idx] = False
        if props.has_field("labels"):
            lab = props.get_field("labels").to(dev).long()
            M[lab == 0, :] = False
            M[:, lab == 0] = False
        return M

    def forward(self, feats_NC, props, topk, cand_mask=None):
        """
        feats_NC: [N,C]（如 predict_logits 或 ROI 特征）
        props: BoxList
        topk: int（每图/每补丁取前 K 对）
        cand_mask: [N,N] bool（可选，限制候选域）
        returns:
          pairs: [K,2] long（选中的对，索引指向 props）
          Mfiltered: [N,N] logits（细化后的矩阵）
        """
        dev = feats_NC.device
        N = feats_NC.size(0)
        if N == 0 or (topk is not None and topk <= 0):
            return torch.empty((0, 2), dtype=torch.long, device=dev), torch.zeros((N, N), device=dev)

        # 余弦相似度草图
        s = F.normalize(self.sub_proj(feats_NC), dim=-1, eps=1e-6)
        o = F.normalize(self.obj_proj(feats_NC), dim=-1, eps=1e-6)

        Mrough = torch.matmul(s, o.t())                   # [N,N]
        Mrough.fill_diagonal_(-1e9)

        cand = self.build_cand_mask(props) if cand_mask is None else (cand_mask.to(dev) & self.build_cand_mask(props))
        Min = Mrough.clone()
        Min[~cand] = -20.0  # 屏蔽候选域外

        delta = self.ml(Min[None, None]).squeeze(0).squeeze(0)  # [N,N]
        Mfiltered = Mrough + float(self.alpha) * delta
        # 保证候选域一致性
        # 保证候选域与对角线一致性（外部任何使用都安全）
        eye = torch.eye(N, dtype=torch.bool, device=dev)
        Mfiltered = Mfiltered.masked_fill(~cand, float('-1e9')).masked_fill(eye, float('-1e9'))


        flat = Mfiltered[cand]
        if flat.numel() == 0:
            return torch.empty((0, 2), dtype=torch.long, device=dev), Mfiltered

        k = flat.numel() if (topk is None or topk <= 0) else min(int(topk), flat.numel())
        vals, idx = torch.topk(flat, k=k, largest=True)
        ii, jj = torch.nonzero(cand, as_tuple=True)
        pairs = torch.stack([ii[idx], jj[idx]], dim=1)
        return pairs, Mfiltered
