import logging
import os
import torch
import numpy as np
import json
from tqdm import tqdm
from functools import reduce
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from maskrcnn_benchmark.data import get_dataset_statistics
from maskrcnn_benchmark.structures.bounding_box import BoxList
from maskrcnn_benchmark.structures.boxlist_ops import boxlist_iou
from maskrcnn_benchmark.utils.miscellaneous import intersect_2d, argsort_desc
from maskrcnn_benchmark.data.datasets.evaluation.vg.sgg_eval import SGRecall, SGNoGraphConstraintRecall, SGZeroShotRecall, SGNGZeroShotRecall, SGPairAccuracy, SGMeanRecall, SGNGMeanRecall, SGAccumulateRecall
from mmdet.core.bbox.iou_calculators import bbox_overlaps


# 辅助函数：将 BoxList 缩放到目标图像尺寸
def resize_boxlist_to_target_image_size(boxlist, target_size_wh, RS_mode=False):
    """
    将 BoxList 缩放到目标图像尺寸。
    Args:
        boxlist (BoxList): 需要缩放的 BoxList 对象。
        target_size_wh (tuple): 目标图像的 (width, height)。
        RS_mode (bool): 是否使用 RS 模式缩放 (OBB)。
    Returns:
        BoxList: 缩放后的 BoxList 对象。
    """
    if boxlist.size == target_size_wh:  # 如果已经是目标尺寸，则无需缩放
        return boxlist

    # 否则进行缩放，确保 val=False 以实际执行缩放
    return boxlist.resize(target_size_wh, RS=RS_mode, val=False)
def _normalize_pred_to_original(pred_boxlist, orig_wh, is_obb):
    """
    目标：将 pred 统一到原图 (W,H) 尺度。
    - 若 pred.size 正好是 (W,H): 不动
    - 若 pred.size 正好是 (H,W): 仅修正 size 元组，不缩放坐标
    - 其他情形（确实在 pad 尺度）: 执行真实缩放 resize(RS=...)
    """
    W, H = orig_wh
    cur = pred_boxlist.size  # (w,h)
    if cur == (W, H):
        return pred_boxlist
    if cur == (H, W):
        pred_boxlist.size = (W, H)
        return pred_boxlist
    # 其余情况，执行真实缩放
    return pred_boxlist.resize((W, H), RS=is_obb, val=False)

def do_vg_evaluation(
    cfg,
    dataset,
    predictions,
    output_folder,
    logger,
    iou_types,
):
    # get zeroshot triplet
    # zeroshot_triplet = torch.load("evaluation/vg/zeroshot_triplet.pytorch", map_location=torch.device("cpu")).long().numpy()

    attribute_on = cfg.MODEL.ATTRIBUTE_ON
    num_attributes = cfg.MODEL.ROI_ATTRIBUTE_HEAD.NUM_ATTRIBUTES
    # extract evaluation settings from cfg
    # mode = cfg.TEST.RELATION.EVAL_MODE
    if cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX:
        if cfg.MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL:
            mode = 'predcls'
        else:
            mode = 'sgcls'
    else:
        mode = 'sgdet'

    num_rel_category = cfg.MODEL.ROI_RELATION_HEAD.NUM_CLASSES
    multiple_preds = cfg.TEST.RELATION.MULTIPLE_PREDS
    iou_thres = cfg.TEST.RELATION.IOU_THRESHOLD
    assert mode in {'predcls', 'sgdet', 'sgcls', 'phrdet', 'preddet'}

    # 统一把 predictions 从 pad 尺度缩放到原图尺寸
    groundtruths = []
    if cfg.Type != "CV":
        is_obb = ("OBB" in cfg.Type)
        for image_id, pred in enumerate(predictions):
            img_info = dataset.get_img_info(image_id)
            W, H = img_info["width"], img_info["height"]
            # 在 do_vg_evaluation 里缩放前后各打一行（临时）：
            # print("[DEBUG] before-resize pred.size =", pred.size, " target size ->", (W, H))
            # 安全归一化到原图
            predictions[image_id] = _normalize_pred_to_original(pred, (W, H), is_obb)
            # print("[DEBUG] after-resize pred.size  =", predictions[image_id].size)

            if mode != 'sgdet':
                gt = dataset.get_groundtruth(image_id, evaluation=True)
            else:
                # 优先从 prediction 的 target 拿 GT（通常已是原图尺寸）
                if "target" in pred.extra_fields:
                    gt = pred.get_field("target")
                else:
                    logger.warning(f"prediction[{image_id}] 无 'target'，改从 dataset 加载 GT")
                    gt = dataset.get_GLOBAL_groundtruth(image_id, evaluation=True)

            groundtruths.append(gt)
    else:
        # AABB 分支（CV）
        for image_id, pred in enumerate(predictions):
            img_info = dataset.get_img_info(image_id)
            W, H = img_info["width"], img_info["height"]
            predictions[image_id] = pred.resize((W, H), RS=False, val=False)
            gt = dataset.get_groundtruth(image_id, evaluation=True)
            groundtruths.append(gt)

    if not groundtruths:
        logger.error("错误：在遍历所有预测后，未能收集到任何有效的真值数据。")
        return {}
    # 在这里把 predictions 写成 {mode}_{i}.txt https://www.codabench.org/competitions/3913/
    # 使用与评估一致的 mode 字符串：'predcls' / 'sgcls' / 'sgdet'
    # dump_dir = output_folder if output_folder else "."
    # dump_predictions_txt(predictions, dump_dir, mode)

    save_output(output_folder, groundtruths, predictions, dataset)

    
    result_str = '\n' + '=' * 100 + '\n'


    if "relations" in iou_types:
        result_dict = {}
        evaluator = {}
        # tradictional Recall@K
        eval_recall = SGRecall(result_dict)
        eval_recall.register_container(mode)
        evaluator['eval_recall'] = eval_recall

        # no graphical constraint
        eval_nog_recall = SGNoGraphConstraintRecall(result_dict)
        eval_nog_recall.register_container(mode)
        evaluator['eval_nog_recall'] = eval_nog_recall

        # test on different distribution
        # eval_zeroshot_recall = SGZeroShotRecall(result_dict)
        # eval_zeroshot_recall.register_container(mode)
        # evaluator['eval_zeroshot_recall'] = eval_zeroshot_recall

        # # test on no graph constraint zero-shot recall
        # eval_ng_zeroshot_recall = SGNGZeroShotRecall(result_dict)
        # eval_ng_zeroshot_recall.register_container(mode)
        # evaluator['eval_ng_zeroshot_recall'] = eval_ng_zeroshot_recall
        
        # used by https://github.com/NVIDIA/ContrastiveLosses4VRD for sgcls and predcls
        eval_pair_accuracy = SGPairAccuracy(result_dict)
        eval_pair_accuracy.register_container(mode)
        evaluator['eval_pair_accuracy'] = eval_pair_accuracy

        # used for meanRecall@K
        eval_mean_recall = SGMeanRecall(result_dict, num_rel_category, dataset.ind_to_predicates, print_detail=True)
        eval_mean_recall.register_container(mode)
        evaluator['eval_mean_recall'] = eval_mean_recall

        # used for no graph constraint mean Recall@K
        eval_ng_mean_recall = SGNGMeanRecall(result_dict, num_rel_category, dataset.ind_to_predicates, print_detail=True)
        eval_ng_mean_recall.register_container(mode)
        evaluator['eval_ng_mean_recall'] = eval_ng_mean_recall

        # prepare all inputs
        global_container = {}
        # global_container['zeroshot_triplet'] = zeroshot_triplet
        global_container['result_dict'] = result_dict
        global_container['mode'] = mode
        global_container['multiple_preds'] = multiple_preds
        global_container['num_rel_category'] = num_rel_category
        global_container['iou_thres'] = iou_thres
        global_container['attribute_on'] = attribute_on
        global_container['num_attributes'] = num_attributes
        
        for groundtruth, prediction in zip(groundtruths, predictions):
            evaluate_relation_of_one_image(groundtruth, prediction, global_container, evaluator)
        
        # calculate mean recall
        eval_mean_recall.calculate_mean_recall(mode)
        eval_ng_mean_recall.calculate_mean_recall(mode)
        
        # print result
        result_str += eval_recall.generate_print_string(mode)
        result_str += eval_mean_recall.generate_print_string(mode)

        if cfg.MODEL.ROI_RELATION_HEAD.USE_GT_BOX:
            result_str += eval_pair_accuracy.generate_print_string(mode)
        result_str += '=' * 100 + '\n'


    logger.info(result_str)
    
    if "relations" in iou_types:

        if output_folder:
            torch.save(result_dict, os.path.join(output_folder, 'result_dict.pytorch'))

        # ========== 新增: 从 result_dict 抽取你关心的指标 ==========
        metrics = {}
        for k in [1000, 1500, 2000]:
            metrics[f"R@{k}"] = float(np.mean(result_dict[mode + '_recall'][k]))
            metrics[f"mR@{k}"] = float(np.mean(result_dict[mode + '_mean_recall'][k]))

        # 原本的主返回值（float）
        main_metric = metrics["mR@1500"]  # 这里也可以选 mR@1000 或者某个特定指标

        # 返回一个完整 dict，这样 inference 可以识别
        return {
            "main_metric": main_metric,
            **metrics
        }

    else:
        return -1

def dump_predictions_txt(predictions, out_dir, mode):
    """
    将每张图的预测保存为 JSON（.txt），命名: {mode}_{i}.txt，i 为 predictions 的顺序索引（0..263）
    注意：这里的 predictions 必须与测试集顺序一一对应。
    """
    import os, json
    os.makedirs(out_dir, exist_ok=True)

    for i, prediction in enumerate(predictions):  # total 264
        local_container = {}
        local_container['pred_rel_inds'] = prediction.get_field('rel_pair_idxs').long().detach().cpu().numpy().tolist()
        local_container['rel_scores'] = prediction.get_field('pred_rel_scores').detach().cpu().numpy().tolist()
        local_container['pred_boxes'] = prediction.bbox.detach().cpu().numpy().tolist()
        local_container['pred_classes'] = prediction.get_field('pred_labels').long().detach().cpu().numpy().tolist()
        local_container['obj_scores'] = prediction.get_field('pred_scores').detach().cpu().numpy().tolist()

        pred_file_path = os.path.join(out_dir, f"{mode}_{i}.txt")
        with open(pred_file_path, 'w') as f:
            json.dump(local_container, f, indent=4)

def save_output(output_folder, groundtruths, predictions, dataset):
    if not output_folder:
        return
    os.makedirs(output_folder, exist_ok=True)
    if output_folder:
        torch.save({'groundtruths':groundtruths, 'predictions':predictions}, os.path.join(output_folder, "eval_results.pytorch"))

        #with open(os.path.join(output_folder, "result.txt"), "w") as f:
        #    f.write(result_str)
        # visualization information
        visual_info = []
        for image_id, (groundtruth, prediction) in enumerate(zip(groundtruths, predictions)):
            img_file = os.path.abspath(dataset.filenames[image_id])
            groundtruth = [
                [b[0], b[1], b[2], b[3], dataset.categories[l]] # xyxy, str
                for b, l in zip(groundtruth.bbox.tolist(), groundtruth.get_field('labels').tolist())
                ]
            prediction = [
                [b[0], b[1], b[2], b[3], dataset.categories[l]] # xyxy, str
                for b, l in zip(prediction.bbox.tolist(), prediction.get_field('pred_labels').tolist())
                ]
            visual_info.append({
                'img_file': img_file,
                'groundtruth': groundtruth,
                'prediction': prediction
                })
        with open(os.path.join(output_folder, "visual_info.json"), "w") as f:
            json.dump(visual_info, f)



def evaluate_relation_of_one_image(groundtruth, prediction, global_container, evaluator):
    """
    Returns:
        pred_to_gt: Matching from predicate to GT
        pred_5ples: the predicted (id0, id1, cls0, cls1, rel)
        pred_triplet_scores: [cls_0score, relscore, cls1_score]
    """
    #unpack all inputs
    mode = global_container['mode']

    local_container = {}
    local_container['gt_rels'] = groundtruth.get_field('relation_tuple').long().detach().cpu().numpy()

    # if there is no gt relations for current image, then skip it
    if len(local_container['gt_rels']) == 0:
        return

    local_container['gt_boxes'] = groundtruth.bbox.detach().cpu().numpy()  #convert('xyxy').bbox.detach().cpu().numpy()                   # (#gt_objs, 4)
    local_container['gt_classes'] = groundtruth.get_field('labels').long().detach().cpu().numpy()           # (#gt_objs, )

    # about relations
    local_container['pred_rel_inds'] = prediction.get_field('rel_pair_idxs').long().detach().cpu().numpy()  # (#pred_rels, 2)
    local_container['rel_scores'] = prediction.get_field('pred_rel_scores').detach().cpu().numpy()          # (#pred_rels, num_pred_class)

    # about objects change
    local_container['pred_boxes'] =  prediction.bbox.detach().cpu().numpy() # prediction.convert('xyxy').bbox.detach().cpu().numpy()  # RS               # (#pred_objs, 4)
    local_container['pred_classes'] = prediction.get_field('pred_labels').long().detach().cpu().numpy()     # (#pred_objs, )
    local_container['obj_scores'] = prediction.get_field('pred_scores').detach().cpu().numpy()              # (#pred_objs, )
    

    # to calculate accuracy, only consider those gt pairs
    # This metric is used by "Graphical Contrastive Losses for Scene Graph Parsing" 
    # for sgcls and predcls
    if mode != 'sgdet':
        evaluator['eval_pair_accuracy'].prepare_gtpair(local_container)

    # to calculate the prior label based on statistics
    # evaluator['eval_zeroshot_recall'].prepare_zeroshot(global_container, local_container)
    # evaluator['eval_ng_zeroshot_recall'].prepare_zeroshot(global_container, local_container)

    if mode == 'predcls':
        local_container['pred_boxes'] = local_container['gt_boxes']
        local_container['pred_classes'] = local_container['gt_classes']
        local_container['obj_scores'] = np.ones(local_container['gt_classes'].shape[0])
    # change for RS
    elif mode == 'sgcls':
        # if local_container['gt_boxes'].shape[0] != local_container['pred_boxes'].shape[0]:
        #     print('Num of GT boxes is not matching with num of pred boxes in SGCLS')
        local_container['pred_boxes'] = local_container['gt_boxes']
        # local_container['pred_classes'] = local_container['gt_classes']
        # local_container['obj_scores'] = np.ones(local_container['gt_classes'].shape[0])

    # elif mode == 'sgdet' or mode == 'phrdet':
    #     pass
    # else:
    #     raise ValueError('invalid mode')
    """
    elif mode == 'preddet':
        # Only extract the indices that appear in GT
        prc = intersect_2d(pred_rel_inds, gt_rels[:, :2])
        if prc.size == 0:
            for k in result_dict[mode + '_recall']:
                result_dict[mode + '_recall'][k].append(0.0)
            return None, None, None
        pred_inds_per_gt = prc.argmax(0)
        pred_rel_inds = pred_rel_inds[pred_inds_per_gt]
        rel_scores = rel_scores[pred_inds_per_gt]

        # Now sort the matching ones
        rel_scores_sorted = argsort_desc(rel_scores[:,1:])
        rel_scores_sorted[:,1] += 1
        rel_scores_sorted = np.column_stack((pred_rel_inds[rel_scores_sorted[:,0]], rel_scores_sorted[:,1]))

        matches = intersect_2d(rel_scores_sorted, gt_rels)
        for k in result_dict[mode + '_recall']:
            rec_i = float(matches[:k].any(0).sum()) / float(gt_rels.shape[0])
            result_dict[mode + '_recall'][k].append(rec_i)
        return None, None, None
    """

    if local_container['pred_rel_inds'].shape[0] == 0:
        return

    # Traditional Metric with Graph Constraint
    # NOTE: this is the MAIN evaluation function, it must be run first (several important variables need to be update)
    local_container = evaluator['eval_recall'].calculate_recall(global_container, local_container, mode)


    evaluator['eval_mean_recall'].collect_mean_recall_items(global_container, local_container, mode)


    return 



def convert_relation_matrix_to_triplets(relation):
    triplets = []
    for i in range(len(relation)):
        for j in range(len(relation)):
            if relation[i, j] > 0:
                triplets.append((i, j, relation[i, j]))
    return torch.LongTensor(triplets) # (num_rel, 3)


def generate_attributes_target(attributes, num_attributes):
        """
        from list of attribute indexs to [1,0,1,0,...,0,1] form
        """
        max_att = attributes.shape[1]
        num_obj = attributes.shape[0]

        with_attri_idx = (attributes.sum(-1) > 0).long()
        without_attri_idx = 1 - with_attri_idx
        num_pos = int(with_attri_idx.sum())
        num_neg = int(without_attri_idx.sum())
        assert num_pos + num_neg == num_obj

        attribute_targets = torch.zeros((num_obj, num_attributes), device=attributes.device).float()

        for idx in torch.nonzero(with_attri_idx).squeeze(1).tolist():
            for k in range(max_att):
                att_id = int(attributes[idx, k])
                if att_id == 0:
                    break
                else:
                    attribute_targets[idx, att_id] = 1

        return attribute_targets