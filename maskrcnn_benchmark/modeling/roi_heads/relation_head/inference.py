# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
import torch
import torch.nn.functional as F
from torch import nn

from maskrcnn_benchmark.structures.bounding_box import BoxList
from maskrcnn_benchmark.structures.boxlist_ops import boxlist_nms
from maskrcnn_benchmark.structures.boxlist_ops import cat_boxlist
from maskrcnn_benchmark.modeling.box_coder import BoxCoder
from .utils_relation import obj_prediction_nms

class PostProcessor(nn.Module):
    """
    From a set of classification scores, box regression and proposals,
    computes the post-processed boxes, and applies NMS to obtain the
    final results
    """

    def __init__(
        self,
        attribute_on,
        use_gt_box=False,
        later_nms_pred_thres=0.3,
        type = None,
    ):
        """
        Arguments:

        """
        super(PostProcessor, self).__init__()
        self.attribute_on = attribute_on
        self.use_gt_box = use_gt_box
        self.later_nms_pred_thres = later_nms_pred_thres
        self.type = type
    
    
    def forward(self, x, rel_pair_idxs, boxes):
        """
        Arguments:
            x (tuple[tensor, tensor]): x contains the relation logits
                and finetuned object logits from the relation model.
            rel_pair_idxs （list[tensor]): subject and object indice of each relation,
                the size of tensor is (num_rel, 2)
            boxes (list[BoxList]): bounding boxes that are used as
                reference, one for ech image

        Returns:
            results (list[BoxList]): one BoxList for each image, containing
                the extra fields labels and scores
        """
        relation_logits, refine_logits = x
        
        if self.attribute_on:
            if isinstance(refine_logits[0], (list, tuple)):
                finetune_obj_logits, finetune_att_logits = refine_logits
            else:
                # just use attribute feature, do not actually predict attribute
                self.attribute_on = False
                finetune_obj_logits = refine_logits
        else:
            finetune_obj_logits = refine_logits

        results = []
        for i, (rel_logit, obj_logit, rel_pair_idx, box) in enumerate(zip(
            relation_logits, finetune_obj_logits, rel_pair_idxs, boxes
        )):
            if self.attribute_on:
                att_logit = finetune_att_logits[i]
                att_prob = torch.sigmoid(att_logit)
            obj_class_prob = F.softmax(obj_logit, -1)
            obj_class_prob[:, 0] = 0  # set background score to 0
            num_obj_bbox = obj_class_prob.shape[0]
            num_obj_class = obj_class_prob.shape[1]

            # obj_scores, obj_pred = obj_class_prob[:, 1:].max(dim=1)
            # obj_pred = obj_pred + 1

            if self.use_gt_box: #  change
                obj_scores, obj_pred = obj_class_prob[:, 1:].max(dim=1)
                obj_pred = obj_pred + 1
            else:
                # NOTE: by kaihua, apply late nms for object prediction
                if box.bbox.shape[-1] == 5:
                    obj_pred = obj_prediction_nms(box.get_field('boxes_per_cls'), obj_logit, self.later_nms_pred_thres,flag = True)
                else:
                    obj_pred = obj_prediction_nms(box.get_field('boxes_per_cls'), obj_logit, self.later_nms_pred_thres)
                obj_score_ind = torch.arange(num_obj_bbox, device=obj_logit.device) * num_obj_class + obj_pred
                obj_scores = obj_class_prob.view(-1)[obj_score_ind]
            
            assert obj_scores.shape[0] == num_obj_bbox
            obj_class = obj_pred

            # 仅展示 use_gt_box=False 分支里构造 boxlist 的部分替换
            if self.use_gt_box:
                boxlist = box
            else:
                device = obj_class.device
                batch_size = obj_class.shape[0]
                regressed_box_idxs = obj_class
                # 从 boxes_per_cls 里按类别挑几何
                selected = box.get_field('boxes_per_cls')[torch.arange(batch_size, device=device), regressed_box_idxs]
                if selected.shape[-1] == 5:
                    boxlist = BoxList(selected, box.size, 'xywha')
                else:
                    boxlist = BoxList(selected, box.size, 'xyxy')
                ## 
                # s_f 仅当存在时再缩放；兜底里传 [[1,1,1]]，这里不会生效
                # if "HBB" in self.type and box.extra_fields.get("s_f", [None])[0] is not None and selected.shape[
                #     -1] == 4:
                #     w_f, h_f = box.extra_fields["s_f"][0][0], box.extra_fields["s_f"][0][1]
                #     boxlist.bbox[:, 0] *= w_f;
                #     boxlist.bbox[:, 1] *= h_f
                #     boxlist.bbox[:, 2] *= w_f;
                #     boxlist.bbox[:, 3] *= h_f
                # elif "OBB" in self.type and box.extra_fields.get("s_f", [None])[0] is not None and selected.shape[
                #     -1] == 5:
                #     w_f, h_f, hw = box.extra_fields["s_f"][0][0], box.extra_fields["s_f"][0][1], \
                #     box.extra_fields["s_f"][0][2]
                #     # OBB: cx,cy 分别乘 w_f/h_f；w,h 乘 hw（若你的 s_f 定义如此）
                #     boxlist.bbox[:, 0] *= w_f;
                #     boxlist.bbox[:, 1] *= h_f
                #     boxlist.bbox[:, 2:4] *= hw

            # boxlist.add_field('pred_labels', obj_class) # (#obj, )
            # keep bookkeeping fields for patch merge/dedup
            if box.has_field("original_indices") and not boxlist.has_field("original_indices"):
                boxlist.add_field("original_indices", box.get_field("original_indices"))
            # legacy / GT-box mapping: allow using original_gt_indices as a fallback mapping
            if (not boxlist.has_field("original_indices")) and box.has_field("original_gt_indices"):
                boxlist.add_field("original_indices", box.get_field("original_gt_indices"))
            if box.has_field("original_gt_indices") and (not boxlist.has_field("original_gt_indices")):
                boxlist.add_field("original_gt_indices", box.get_field("original_gt_indices"))
            if box.has_field("global_norm_bbox") and not boxlist.has_field("global_norm_bbox"):
                boxlist.add_field("global_norm_bbox", box.get_field("global_norm_bbox"))

            boxlist.add_field('pred_labels', obj_class) # (#obj, )
            boxlist.add_field('pred_scores', obj_scores) # (#obj, )

            if self.attribute_on:
                boxlist.add_field('pred_attributes', att_prob)

            # sorting triples according to score production
            obj_scores0 = obj_scores[rel_pair_idx[:, 0]]
            obj_scores1 = obj_scores[rel_pair_idx[:, 1]]
            rel_class_prob = F.softmax(rel_logit, -1)

            # 在 rel_class_prob = F.softmax(rel_logit, -1) 之后添加
            rel_class_prob = F.softmax(rel_logit, -1)

            # 添加空张量检查 /
            if rel_logit.shape[0] == 0:  # 没有关系对
                # 创建空的默认张量，保持正确的shape和device
                device = rel_logit.device
                rel_scores = torch.empty(0, device=device)
                rel_class = torch.empty(0, dtype=torch.long, device=device)
                triple_scores = torch.empty(0, device=device)
                sorting_idx = torch.empty(0, dtype=torch.long, device=device)
                rel_labels = torch.empty(0, dtype=torch.long, device=device)
            else:
                # 正常处理

                rel_scores, rel_class = rel_class_prob[:, 1:].max(dim=1)
                rel_class = rel_class + 1
                obj_scores0 = obj_scores[rel_pair_idx[:, 0]]
                obj_scores1 = obj_scores[rel_pair_idx[:, 1]]
                triple_scores = rel_scores * obj_scores0 * obj_scores1
                _, sorting_idx = torch.sort(triple_scores.view(-1), dim=0, descending=True)
                rel_labels = rel_class[sorting_idx]


            # 处理排序后的结果
            if rel_logit.shape[0] > 0:
                rel_pair_idx = rel_pair_idx[sorting_idx]
                rel_class_prob = rel_class_prob[sorting_idx]

            boxlist.add_field('rel_pair_idxs', rel_pair_idx) # (#rel, 2)
            boxlist.add_field('pred_rel_scores', rel_class_prob) # (#rel, #rel_class)
            boxlist.add_field('pred_rel_labels', rel_labels) # (#rel, )
            # should have fields : rel_pair_idxs, pred_rel_class_prob, pred_rel_labels, pred_labels, pred_scores
            # Note
            # TODO Kaihua: add a new type of element, which can have different length with boxlist (similar to field, except that once 
            # the boxlist has such an element, the slicing operation should be forbidden.)
            # it is not safe to add fields about relation into boxlist!
            results.append(boxlist)
        return results


def make_roi_relation_post_processor(cfg):
    attribute_on = cfg.MODEL.ATTRIBUTE_ON
    use_gt_box = cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX
    later_nms_pred_thres = cfg.TEST.RELATION.LATER_NMS_PREDICTION_THRES
    type = cfg.Type
    postprocessor = PostProcessor(
        attribute_on,
        use_gt_box,
        later_nms_pred_thres,
        type,
    )
    return postprocessor
