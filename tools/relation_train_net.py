# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
"""
Basic training script for PyTorch
"""
import copy
import argparse
import datetime
import os
import re
import time
import os.path as osp
import torch
from mmcv.runner.checkpoint import save_checkpoint
import warnings
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from maskrcnn_benchmark.config import cfg
from maskrcnn_benchmark.data import make_data_loader
from maskrcnn_benchmark.engine.inference import inference
from maskrcnn_benchmark.engine.trainer import reduce_loss_dict
from maskrcnn_benchmark.modeling.detector import build_detection_model
from maskrcnn_benchmark.solver import make_lr_scheduler
from maskrcnn_benchmark.solver import make_optimizer
from maskrcnn_benchmark.utils.checkpoint import DetectronCheckpointer
from maskrcnn_benchmark.utils.checkpoint import clip_grad_norm
from maskrcnn_benchmark.utils.collect_env import collect_env_info
from maskrcnn_benchmark.utils.comm import synchronize, get_rank, all_gather
# Set up custom environment before nearly anything else is imported
# NOTE: this should be the first import (no not reorder)
from maskrcnn_benchmark.utils.env import setup_environment  # noqa F401 isort:skip
from maskrcnn_benchmark.utils.logger import setup_logger, debug_print
from maskrcnn_benchmark.utils.metric_logger import MetricLogger
from maskrcnn_benchmark.utils.miscellaneous import mkdir, save_config
from utils import show_params_status
from tqdm import tqdm

from mmrotate.models import build_detector

from mmdet.datasets import build_dataset as b_data
from mmdet.models import build_detector as b_det
from mmdet.datasets import build_dataloader as b_loader


from mmcv import Config, DictAction
# from mmdet.datasets import (build_dataloader, build_dataset,
#                             replace_ImageToTensor)

from mmdet.datasets import (build_dataset,
                            replace_ImageToTensor)
from maskrcnn_benchmark.modeling.detector.b_test import build_dataloader


from mmdet.apis import init_random_seed, set_random_seed
from mmcv.runner import (DistSamplerSeedHook, EpochBasedRunner,
                         Fp16OptimizerHook, OptimizerHook, build_optimizer,
                         build_runner)
from collections import OrderedDict
from mmrotate.core.evaluation.eval_map import eval_rbbox_map
import mmcv
from mmcv.image import tensor2imgs
import matplotlib.pyplot as plt

from mmdet.core import encode_mask_results
from mmcv.cnn import fuse_conv_bn


from torch.cuda.amp import autocast, GradScaler

from torch.optim import  lr_scheduler
# try:
#     from apex import amp
# except ImportError:
#     raise ImportError('Use APEX for multi-precision via apex.amp')
from numpy import random
import math
import contextlib


def make_cuda_autocast(amp_dtype, enabled=True):
    # 关闭混精或纯 fp32
    if (not enabled) or (amp_dtype is None):
        return contextlib.nullcontext()
    # 新版本优先：支持 dtype 的通用接口
    if hasattr(torch, "autocast"):
        return torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=True)
    # 老版本只支持 fp16 的 cuda.amp.autocast
    if amp_dtype is torch.float16 and hasattr(torch.cuda.amp, "autocast"):
        return torch.cuda.amp.autocast(enabled=True)
    # 请求 bf16 但环境不支持 → 回退到 fp32
    print("[AMP] bf16 autocast not supported by current torch; falling back to fp32.")
    return contextlib.nullcontext()

def to_float_safe(x):
    if x is None:
        return None
    if torch.is_tensor(x):
        x = x.detach()
        if x.numel() == 1:
            x = x.item()
        else:
            x = float(x.mean().cpu().item())
    try:
        xf = float(x)
    except Exception:
        return None
    return xf if math.isfinite(xf) else None

def sl_log(run, data: dict, step: int = None):
    # 只在 rank 0 且 run 有效时记录；自动忽略非数值项
    if run is None or (callable(globals().get('get_rank')) and get_rank() != 0):
        return
    safe = {}
    for k, v in data.items():
        fv = to_float_safe(v)
        if fv is not None:
            safe[k] = fv
    if not safe:
        return
    try:
        run.log(safe, step=step)
    except Exception:
        pass

# 放在 import 之后的工具函数区域
def to_float(x):
    try:
        return float(x.item()) if hasattr(x, "item") else float(x)
    except Exception:
        try:
            return float(x)
        except Exception:
            return 0.0

def swanlab_log(run, data: dict, step: int):
    if run is None:
        return
    try:
        if hasattr(run, "log"):
            run.log(data, step=step)
        else:
            import swanlab as _swanlab
            _swanlab.log(data, step=step)
    except Exception:
        # 日志失败不影响训练
        pass

def swanlab_log_image(run, key: str, img_np, step: int):
    if run is None:
        return
    try:
        if hasattr(run, "log_image"):
            run.log_image(key, img_np, step=step)
    except Exception:
        pass


def _sanitize_swanlab_name_part(value):
    if value is None:
        return ""
    value = str(value).strip()
    if not value:
        return ""
    value = value.replace("\\", "/")
    value = re.sub(r"[^0-9A-Za-z._/-]+", "_", value)
    value = value.strip("._/-")
    return value


def _get_swanlab_output_dir_name(output_dir):
    if not output_dir:
        return ""
    norm_dir = osp.normpath(str(output_dir))
    leaf = osp.basename(norm_dir)
    if leaf.lower() == "runs":
        run_id = osp.basename(osp.dirname(norm_dir))
        exp_name = osp.basename(osp.dirname(osp.dirname(norm_dir)))
        parts = [
            _sanitize_swanlab_name_part(exp_name),
            _sanitize_swanlab_name_part(run_id),
        ]
        parts = [part for part in parts if part]
        if parts:
            return "__".join(parts)
    return _sanitize_swanlab_name_part(leaf)


def resolve_swanlab_experiment_name(cfg, args):
    env_name = _sanitize_swanlab_name_part(os.environ.get("GLNET_SWANLAB_NAME", ""))
    if env_name:
        return env_name, "env:GLNET_SWANLAB_NAME"

    env_name = _sanitize_swanlab_name_part(os.environ.get("SWANLAB_EXPERIMENT_NAME", ""))
    if env_name:
        return env_name, "env:SWANLAB_EXPERIMENT_NAME"

    configured_name = _sanitize_swanlab_name_part(getattr(cfg.SWANLAB, "EXPERIMENT_NAME", ""))
    if configured_name:
        return configured_name, "cfg.SWANLAB.EXPERIMENT_NAME"

    launch_script = os.environ.get("GLNET_LAUNCH_SCRIPT", "")
    launch_mode = os.environ.get("GLNET_LAUNCH_MODE", "")
    run_id = os.environ.get("GLNET_RUN_ID", "")
    script_stem = ""
    if launch_script:
        script_stem = osp.splitext(osp.basename(str(launch_script)))[0]
        script_stem = _sanitize_swanlab_name_part(script_stem)
    if script_stem:
        parts = [
            script_stem,
            _sanitize_swanlab_name_part(launch_mode),
            _sanitize_swanlab_name_part(run_id),
        ]
        parts = [part for part in parts if part]
        if parts:
            return "__".join(parts), "env:GLNET_LAUNCH_SCRIPT"

    output_dir_name = _get_swanlab_output_dir_name(getattr(cfg, "OUTPUT_DIR", ""))
    if output_dir_name:
        return output_dir_name, "cfg.OUTPUT_DIR"

    config_stem = osp.splitext(osp.basename(args.config_file))[0]
    config_stem = _sanitize_swanlab_name_part(config_stem) or "run"
    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{config_stem}-{timestamp}", "config_file+timestamp"


def seed_torch(seed=1029):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed) # 为了禁止hash随机化，使得实验可复现
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
import sys
seed_torch()
import torch.distributed as dist
import swanlab
import os
import datetime  # 导入整个模块
from maskrcnn_benchmark.utils.comm import get_rank, synchronize

from mmcv.runner import (get_dist_info, init_dist, load_checkpoint,
                         wrap_fp16_model)


def parse_args_OBB(mmcf = None,mmwei = None):

    parser = argparse.ArgumentParser(description='Train a detector')
    parser.add_argument('--work-dir', default='outputs/mmrotate', help='the dir to save logs and models')

    parser.add_argument('--config', default=mmcf, help='train config file path')
    parser.add_argument('--checkpoint',default= mmwei, help='checkpoint file')

    parser.add_argument(
        '--resume-from', help='the checkpoint file to resume from')
    parser.add_argument(
        '--auto-resume',
        action='store_true',
        help='resume from the latest checkpoint automatically')
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='whether not to evaluate the checkpoint during training')
    group_gpus = parser.add_mutually_exclusive_group()
    group_gpus.add_argument(
        '--gpus',
        type=int,
        help='number of gpus to use '
        '(only applicable to non-distributed training)')
    group_gpus.add_argument(
        '--gpu-ids',
        type=int,
        nargs='+',
        help='ids of gpus to use '
        '(only applicable to non-distributed training)')
    parser.add_argument('--seed', type=int, default=None, help='random seed')
    parser.add_argument(
        '--diff-seed',
        action='store_true',
        help='Whether or not set different seeds for different ranks')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)

    parser.add_argument('--out',default='outputs/mmrotate/results.pkl', help='output result file in pickle format')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Whether to fuse conv and bn, this will slightly increase'
        'the inference speed')

    parser.add_argument(
        '--format-only',
        action='store_true',
        help='Format the output results without perform evaluation. It is'
        'useful when you want to format the result to a specific format and '
        'submit it to the test server')
    parser.add_argument(
        '--eval',
        type=str,
                default='mAP',
        nargs='+',
        help='evaluation metrics, which depends on the dataset, e.g., "bbox",'
        ' "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC')
    parser.add_argument('--show', action='store_true', help='show results')
    parser.add_argument(
        '--show-dir', default='outputs/mmrotate/visualizations', help='directory where painted images will be saved')
    parser.add_argument(
        '--show-score-thr',
        type=float,
        default=0.3,
        help='score threshold (default: 0.3)')
    parser.add_argument(
        '--gpu-collect',
        action='store_true',
        help='whether to use gpu to collect results.')
    parser.add_argument(
        '--tmpdir',
        help='tmp directory used for collecting results from multiple '
        'workers, available when gpu-collect is not specified')

    parser.add_argument(
        '--eval-options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function')
    #####

    args = parser.parse_args(args=[])
    # 保底设置 LOCAL_RANK，兼容 torchrun
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(getattr(args, "local_rank", 0))

    return args

def parse_args_HBB(mmcf = None,mmwei = None):
    parser = argparse.ArgumentParser(description='Train a detector')

    parser.add_argument('--config',default = mmcf, help='train config file path')

    parser.add_argument('--checkpoint',default= mmwei , help='')

    parser.add_argument('--work-dir', default='work-dir-RSLEAP',help='the dir to save logs and models')
    parser.add_argument(
        '--resume-from', help='the checkpoint file to resume from')
    parser.add_argument(
        '--auto-resume',
        action='store_true',
        help='resume from the latest checkpoint automatically')
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='whether not to evaluate the checkpoint during training')
    group_gpus = parser.add_mutually_exclusive_group()

    parser.add_argument('--out',default="outputs/mmdetection/results.pkl", help='output result file in pickle format')
    parser.add_argument(
        '--fuse-conv-bn',
        action='store_true',
        help='Whether to fuse conv and bn, this will slightly increase'
        'the inference speed')
    
    group_gpus.add_argument(
        '--gpu-id',
        type=int,
        default=0,
        help='id of gpu to use '
        '(only applicable to non-distributed training)')

    parser.add_argument(
        '--eval',
        type=str,
        default="bbox",
        nargs='+',
        help='evaluation metrics, which depends on the dataset, e.g., "bbox",'
        ' "segm", "proposal" for COCO, and "mAP", "recall" for PASCAL VOC')
    
    parser.add_argument(
        '--format-only',
        action='store_true',
        help='Format the output results without perform evaluation. It is'
        'useful when you want to format the result to a specific format and '
        'submit it to the test server')

    parser.add_argument('--show', action='store_true', help='show results')
    parser.add_argument(
        '--show-dir', help='directory where painted images will be saved')
    parser.add_argument(
        '--show-score-thr',
        type=float,
        default=0.3,
        help='score threshold (default: 0.3)')
    parser.add_argument(
        '--gpu-collect',
        action='store_true',
        help='whether to use gpu to collect results.')
    parser.add_argument(
        '--tmpdir',
        help='tmp directory used for collecting results from multiple '
        'workers, available when gpu-collect is not specified')
    
    parser.add_argument('--seed', type=int, default=None, help='random seed')
    parser.add_argument(
        '--diff-seed',
        action='store_true',
        help='Whether or not set different seeds for different ranks')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file (deprecate), '
        'change to --cfg-options instead.')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument(
        '--auto-scale-lr',
        action='store_true',
        help='enable automatically scaling LR.')
    
    parser.add_argument(
        '--eval-options',
        nargs='+',
        action=DictAction,
        help='custom options for evaluation, the key-value pair in xxx=yyy '
        'format will be kwargs for dataset.evaluate() function')
    args = parser.parse_args(args=[])
    
    # args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    if args.options and args.cfg_options:
        raise ValueError(
            '--options and --cfg-options cannot be both '
            'specified, --options is deprecated in favor of --cfg-options')
    if args.options:
        warnings.warn('--options is deprecated in favor of --cfg-options')
        args.cfg_options = args.options

    return args

def train(cfg, local_rank, distributed, logger, debug=False,use_GAN = False,mmcf = None,mmwei = None,swanlab_run= None):
    detect_anomaly = bool(getattr(getattr(cfg, "SOLVER", object()), "DETECT_ANOMALY", False))
    torch.autograd.set_detect_anomaly(detect_anomaly)
    if detect_anomaly:
        logger.warning("[SOLVER.DETECT_ANOMALY=True] Autograd anomaly detection enabled (very slow).")

    logger.info("***********************TYPE***********************")
    logger.info("do  " + cfg.Type)

    if cfg.Type != "CV": 
        logger.info("config: " + mmcf)
        logger.info("prewei: " + mmwei)
    # 训练设备，保证循环可用
    device = cfg.MODEL.DEVICE

    # 追踪最佳指标与最近一次验证结果（用于调度器）
    best_val_result = float("-inf")
    last_val_result = None

    # 公共变量占位
    eval_modules = tuple()
    checkpointer = None  # 仅 CV 分支使用
    arguments = {"iteration": 0}

    if cfg.Type == "CV":  # ori SGG

        logger.info("***********************Step 1: model  construction***********************")
        print('\n')

        debug_print(logger, 'CV construction for faster rcnn -- bbox')
        model = build_detection_model(cfg)
        debug_print(logger, 'end model construction --- CV construction for faster rcnn -- bbox')

        logger.info('modules that should be always set in eval mode, their eval() method should be called after model.train() is called')
        eval_modules = (model.rpn, model.backbone, model.roi_heads.box,)
        fix_eval_modules(eval_modules)
        logger.info(" done ! param.requires_grad = False for model.rpn, model.backbone, model.roi_heads.box")

        # NOTE, we slow down the LR of the layers start with the names in slow_heads
        if cfg.MODEL.ROI_RELATION_HEAD.PREDICTOR == "IMPPredictor":
            slow_heads = ["roi_heads.relation.box_feature_extractor",
                        "roi_heads.relation.union_feature_extractor.feature_extractor", ]
        else:
            slow_heads = []

        # load pretrain layers to new layers
        load_mapping = {"roi_heads.relation.box_feature_extractor": "roi_heads.box.feature_extractor",
                        "roi_heads.relation.union_feature_extractor.feature_extractor": "roi_heads.box.feature_extractor"}

        if cfg.MODEL.ATTRIBUTE_ON:
            load_mapping["roi_heads.relation.att_feature_extractor"] = "roi_heads.attribute.feature_extractor"
            load_mapping[
                "roi_heads.relation.union_feature_extractor.att_feature_extractor"] = "roi_heads.attribute.feature_extractor"
        
        logger.info("print model parameters")
        logger.info(show_params_status(model))
        logger.info("done !!! print model parameters")

        device = cfg.MODEL.DEVICE # Btorch.device("cuda:0") #
        model.to(device)

        num_gpus = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
        num_batch = cfg.SOLVER.IMS_PER_BATCH
        optimizer = make_optimizer(cfg, model, logger, slow_heads=slow_heads, slow_ratio=10.0, rl_factor=float(num_batch))
        scheduler = make_lr_scheduler(cfg, optimizer, logger)

        debug_print(logger, 'end optimizer and shcedule')
        # Initialize mixed-precision training
        # AMP
        use_mixed_precision = cfg.DTYPE == "float16"
        amp_opt_level = 'O1' if use_mixed_precision else 'O0'
        # model, optimizer = amp.initialize(model, optimizer, opt_level=amp_opt_level)
        if distributed:
            model = torch.nn.parallel.DistributedDataParallel(
                model, device_ids=[local_rank], output_device=local_rank,
                # this should be removed if we update BatchNorm stats
                broadcast_buffers=False,
                find_unused_parameters=True,
            )
            logger.info('end distributed')
        else:
            logger.info('not distributed, singe GPU')

        arguments = {}
        arguments["iteration"] = 0

        logger.info("***********************Step 1: over***********************")
        print('\n')


        logger.info("***********************Step 1: model  construction over***********************")
        output_dir = cfg.OUTPUT_DIR


        logger.info("***********************Step 2: load pre_train_weights***********************")
        save_to_disk = get_rank() == 0
        checkpointer = DetectronCheckpointer(
            cfg, model, optimizer, scheduler, output_dir, save_to_disk, custom_scheduler=True
        )
        # if there is certain checkpoint in output_dir, load it, else load pretrained detector
        # if checkpointer.has_checkpoint():
        #     extra_checkpoint_data = checkpointer.load(cfg.MODEL.PRETRAINED_DETECTOR_CKPT,
        #                                             update_schedule=cfg.SOLVER.UPDATE_SCHEDULE_DURING_LOAD)
        #     arguments.update(extra_checkpoint_data)
        # else:
        #     # load_mapping is only used when we init current model from detection model.
        #     checkpointer.load(cfg.MODEL.PRETRAINED_DETECTOR_CKPT, with_optim=False, load_mapping=load_mapping)
        if checkpointer.has_checkpoint():
            extra_checkpoint_data = checkpointer.load(
                cfg.MODEL.PRETRAINED_DETECTOR_CKPT,
                update_schedule=cfg.SOLVER.UPDATE_SCHEDULE_DURING_LOAD
            )
            arguments.update(extra_checkpoint_data)
        else:
            load_mapping = {
                "roi_heads.relation.box_feature_extractor": "roi_heads.box.feature_extractor",
                "roi_heads.relation.union_feature_extractor.feature_extractor": "roi_heads.box.feature_extractor"
            }
            if cfg.MODEL.ATTRIBUTE_ON:
                load_mapping["roi_heads.relation.att_feature_extractor"] = "roi_heads.attribute.feature_extractor"
                load_mapping["roi_heads.relation.union_feature_extractor.att_feature_extractor"] = "roi_heads.attribute.feature_extractor"
            checkpointer.load(cfg.MODEL.PRETRAINED_DETECTOR_CKPT, with_optim=False, load_mapping=load_mapping)
        debug_print(logger, 'end load checkpointer')

        logger.info("***********************Step 2: load pre_train_weights over***********************")
        
        logger.info("***********************Step 3: load datasets ***********************")

        cfg.SOLVER.START_ITER = arguments["iteration"]
        train_data_loader = make_data_loader(
            cfg,
            mode='train',
            is_distributed=distributed,
            start_iter=arguments["iteration"],
        )
        val_data_loaders = make_data_loader(
            cfg,
            mode='test',
            is_distributed=distributed,
        )

        
        
        debug_print(logger, 'end dataloader')
        checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
        logger.info("***********************Step 3: load datasets over***********************")
        
        logger.info("Start training")
        meters = MetricLogger(delimiter="  ")
        max_iter = len(train_data_loader)
        start_iter = arguments["iteration"]
        start_training_time = time.time()
        end = time.time()

    elif "OBB" in cfg.Type:

        ##### mmcv
        args_mmcv = parse_args_OBB(mmcf,mmwei)
        cfg_mmcv = Config.fromfile(args_mmcv.config)
        if args_mmcv.cfg_options is not None:
            cfg_mmcv.merge_from_dict(args_mmcv.cfg_options)

        print('\n')
        logger.info("***********************Step 1: model  construction***********************")
        logger.info('RS construction for faster rcnn -- rbox')

        #### 加入原始cfg
        cfg_mmcv.model["ori_cfg"] = cfg
        model_mmcv = build_detector(
            cfg_mmcv.model,
            train_cfg=cfg_mmcv.get('train_cfg'),
            test_cfg=cfg_mmcv.get('test_cfg'))
        # model_mmcv.init_weights()

        logger.info('end model construction --- RS construction for faster rcnn -- rbox')

        # device = cfg.MODEL.DEVICE # to  GPU
        model_mmcv.to(device)
        # 加这一行，避免 UnboundLocalError
        model = model_mmcv
 
        arguments = {}
        arguments["iteration"] = 0
        cfg["mmcv"] = cfg_mmcv.data.test


        ###
        if cfg.MODEL.ROI_RELATION_HEAD.PREDICTOR == "IMPPredictor":
            slow_heads = ["roi_heads.relation.box_feature_extractor",
                        "roi_heads.relation.union_feature_extractor.feature_extractor",]
        else:
            slow_heads = []

        num_batch = cfg.SOLVER.IMS_PER_BATCH
        optimizer = make_optimizer(cfg, model_mmcv, logger, slow_heads=slow_heads, slow_ratio=10.0, rl_factor=float(num_batch)) 
        ####
        # optimizer = build_optimizer(model_mmcv, cfg_mmcv.optimizer)
        scheduler = make_lr_scheduler(cfg, optimizer, logger)

        logger.info("***********************Step 1: model  construction over and load pretrained weights ***********************")
        print('\n')
        logger.info("***********************Step 2: load datasets ***********************")
        arguments = {}
        arguments["iteration"] = 0

        cfg_trian = copy.deepcopy(cfg)
        cfg_val = copy.deepcopy(cfg)
        
        cfg_trian ["mmcv"] = cfg_mmcv.data.train
        cfg_val ["mmcv"] = cfg_mmcv.data.test
        train_data_loader = make_data_loader(
             cfg_trian,
            mode='train',
            is_distributed=distributed,
            start_iter=arguments["iteration"],
        )

        test_data_loaders = make_data_loader(
            cfg_val,
            mode='test',
            is_distributed=distributed,
        )

        val_data_loaders = make_data_loader(
            cfg_val,
            mode='val',
            is_distributed=distributed,
        )

        logger.info("***********************Step 2: load datasets over ***********************")
        print('\n')
        logger.info("***********************Step 3: Start training ***********************")
     
        meters = MetricLogger(delimiter="  ")
        max_iter = len(train_data_loader)

        start_iter = arguments["iteration"]
        cfg.defrost()
        cfg.SOLVER.START_ITER = arguments["iteration"]
        cfg.freeze()

        start_training_time = time.time()
        end = time.time()

        ###### 读取预训练权重
        # checkpoint = load_checkpoint(model_mmcv, args_mmcv.checkpoint, map_location='cpu')
        # if 'CLASSES' in checkpoint.get('meta', {}):
        #     model_mmcv.CLASSES = checkpoint['meta']['CLASSES']
        # else:
        #     model_mmcv.CLASSES = dataset.CLASSES
        # logger.info(args_mmcv.checkpoint)
        # ####
        # model = model_mmcv
        # use_mixed_precision = cfg.DTYPE == "float16"
        # amp_opt_level = 'O1' if use_mixed_precision else 'O0'
        # model, optRimizer = amp.initialize(model, optimizer, opt_level=amp_opt_level)
        #
        # eval_modules = (model.neck, model.backbone, model.rpn_head, model.roi_head )
        # 载入预训练权重 + CLASSES 回退
        checkpoint = load_checkpoint(model_mmcv, args_mmcv.checkpoint, map_location="cpu")
        meta = checkpoint.get("meta", {})
        classes = meta.get("CLASSES", None)
        if classes is None:
            try:
                classes = getattr(train_data_loader, "dataset", None).CLASSES
            except Exception:
                classes = None
        if classes is not None:
            model_mmcv.CLASSES = classes
        logger.info(f"Loaded checkpoint: {args_mmcv.checkpoint}")

        # AMP
        # use_mixed_precision = cfg.DTYPE == "float16"
        # amp_opt_level = "O1" if use_mixed_precision else "O0"
        # # model, optimizer = amp.initialize(model_mmcv, optimizer, opt_level=amp_opt_level)
        # # resume from mm_weight if it looks like a training ckpt in OUTPUT_DIR
        try:
            resume_path = args_mmcv.checkpoint
            if os.path.isfile(resume_path):
                ckpt = torch.load(resume_path, map_location='cpu')
                # 恢复优化器（save_checkpoint 已保存了 optimizer）
                if 'optimizer' in ckpt:
                    optimizer.load_state_dict(ckpt['optimizer'])
                # 从文件名推断迭代号，如 2500.pth
                try:
                    resume_iter = int(os.path.splitext(os.path.basename(resume_path))[0])
                except Exception:
                    resume_iter = getattr(cfg, 'ite_resume', 0)
                # 统一设置日志与调度器 epoch
                cfg.defrost();
                cfg.ite_resume = resume_iter;
                cfg.freeze()
                # 调度器 last_epoch 设置为已完成的迭代
                if hasattr(scheduler, 'last_epoch'):
                    scheduler.last_epoch = resume_iter
        except Exception as e:
            logger.warning(f"[resume] failed to load optimizer/scheduler from {resume_path}: {e}")

        # 分布式 DDP
        if distributed:
            model = MMDistributedDataParallel(
                model, device_ids=[local_rank],
                broadcast_buffers=False, find_unused_parameters=True
            )

        # eval_modules 兼容构造
        eval_modules = tuple(m for m in [
            getattr(model, "neck", None),
            getattr(model, "backbone", None),
            getattr(model, "rpn_head", None),
            getattr(model, "roi_head", None),
        ] if m is not None)
        fix_eval_modules(eval_modules)  # 冻结一次
    
    elif "HBB" in cfg.Type:

        args_mmcv = parse_args_HBB(mmcf,mmwei)
        cfg_mmcv = Config.fromfile(args_mmcv.config)
        if args_mmcv.cfg_options is not None:
            cfg_mmcv.merge_from_dict(args_mmcv.cfg_options)

        print('\n')
        logger.info("***********************Step 1: model  construction***********************")
        logger.info('RS construction for faster rcnn -- rbox')

        #### 加入原始cfg
        cfg_mmcv.model["ori_cfg"] = cfg
        model_mmcv = b_det(
            cfg_mmcv.model,
            train_cfg=cfg_mmcv.get('train_cfg'),
            test_cfg=cfg_mmcv.get('test_cfg'))
        logger.info('end model construction --- RS construction for faster rcnn -- rbox')

        device = cfg.MODEL.DEVICE # to  GPU 
        model_mmcv.to(device)
        model = model_mmcv
 
        arguments = {}
        arguments["iteration"] = 0
        cfg["mmcv"] = cfg_mmcv.data.test


        ###
        num_batch = cfg.SOLVER.IMS_PER_BATCH
        optimizer = make_optimizer(cfg, model_mmcv, logger, slow_heads=[], slow_ratio=10.0, rl_factor=float(num_batch)) 
        ####
        # optimizer = build_optimizer(model_mmcv, cfg_mmcv.optimizer)
        scheduler = make_lr_scheduler(cfg, optimizer, logger)
        if distributed:
            model = MMDistributedDataParallel(
                model, device_ids=[local_rank],
                broadcast_buffers=False, find_unused_parameters=True
            )

        logger.info("***********************Step 1: model  construction over and load pretrained weights ***********************")
        print('\n')
        logger.info("***********************Step 2: load datasets ***********************")
        arguments = {}
        arguments["iteration"] = 0

        cfg_trian = copy.deepcopy(cfg)
        cfg_val = copy.deepcopy(cfg)
        
        cfg_trian ["mmcv"] = cfg_mmcv.data.train
        cfg_val ["mmcv"] = cfg_mmcv.data.test
        train_data_loader = make_data_loader(
             cfg_trian,
            mode='train',
            is_distributed=distributed,
            start_iter=arguments["iteration"],
        )

        test_data_loaders = make_data_loader(
            cfg_val,
            mode='test',
            is_distributed=distributed,
        )

        val_data_loaders = make_data_loader(
            cfg_val,
            mode='val',
            is_distributed=distributed,
        )

        logger.info("***********************Step 2: load datasets over ***********************")
        print('\n')
        logger.info("***********************Step 3: Start training ***********************")
     
        meters = MetricLogger(delimiter="  ")
        max_iter = len(train_data_loader)

        start_iter = arguments["iteration"]
        cfg.SOLVER.START_ITER = arguments["iteration"]
        start_training_time = time.time()
        end = time.time()
      
        ###### 读取预训练权重
        checkpoint = load_checkpoint(model_mmcv, args_mmcv.checkpoint, map_location='cpu')
        if 'CLASSES' in checkpoint.get('meta', {}):
            model_mmcv.CLASSES = checkpoint['meta']['CLASSES']
        else:
            model_mmcv.CLASSES = dataset.CLASSES
        logger.info(args_mmcv.checkpoint)
        #### 
        model = model_mmcv
        use_mixed_precision = cfg.DTYPE == "float16"
        amp_opt_level = 'O1' if use_mixed_precision else 'O0'
        # model, optimizer = amp.initialize(model, optimizer, opt_level=amp_opt_level)

        eval_modules = (model.neck, model.backbone, model.rpn_head, model.roi_head)

      
    print_first_grad = True

    if cfg.Only_val:
        step_for_log = 0  # ⚠ 新增：避免变量未定义
        val_result = run_val(cfg, model, val_data_loaders, distributed, logger, output_folder = cfg.val_outpath,swanlab_run=swanlab_run,ite=int(step_for_log))
        if get_rank() == 0:
            logger.info(f"Only_val done. result={val_result}")
        sys.exit(0)

    if cfg.Only_test:
        step_for_log = 0  # ⚠ 新增：避免变量未定义
        val_result = run_val(cfg, model, test_data_loaders, distributed, logger, output_folder = cfg.test_outpath,swanlab_run=swanlab_run,ite=int(step_for_log))
        if get_rank() == 0:
            logger.info(f"Only_test done. result={val_result}")
        sys.exit(0)


    # 训练主循环
    # 原生 AMP：当 cfg.DTYPE == "float16" 且有 CUDA 时启用
    # from torch.cuda.amp import autocast, GradScaler

    # 读取 dtype 配置：支持 "float32" / "float16" / "bf16" | "bfloat16"
    dtype_cfg = str(cfg.DTYPE).lower()

    if dtype_cfg in ("float16", "fp16"):
        amp_dtype = torch.float16
    elif dtype_cfg in ("bfloat16", "bf16"):
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = None  # 纯 fp32

    use_autocast = (amp_dtype is not None) and torch.cuda.is_available()

    # 只有 fp16 需要 GradScaler；bf16 不需要（更稳）
    scaler = GradScaler(enabled=(amp_dtype is torch.float16 and torch.cuda.is_available()))

    # 可选：启用 TF32（对 matmul/cudnn 加速；与 bf16 可共存）
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass

    # 训练主循环
    meters = MetricLogger(delimiter="  ")
    max_iter = len(train_data_loader)
    start_iter = arguments["iteration"]
    start_training_time = time.time()
    end = time.time()

    for iteration, (images, targets, _, imgs, tar1) in enumerate(train_data_loader, start_iter):

        if any(len(target) < 1 for target in targets):
            logger.error(
                f"Iteration={iteration + 1} || Image Ids used for training {_} || targets Length={[len(t) for t in targets]}")
        data_time = time.time() - end
        iteration = iteration + 1 + cfg.ite_resume
        arguments["iteration"] = iteration

        # 训练态 + 冻结 eval_modules
        model.train()
        if 'eval_modules' in locals() and eval_modules:
            for m in eval_modules:
                m.eval()

        patching_cfg = getattr(cfg, "PATCHING", object())
        keep_images_on_cpu = bool(getattr(patching_cfg, "KEEP_IMAGES_ON_CPU", False))
        use_gt_box = bool(getattr(getattr(getattr(cfg, "MODEL", object()), "ROI_RELATION_HEAD", object()),
                                  "USE_GT_BOX", False))
        if (not keep_images_on_cpu) or (not use_gt_box):
            images = images.to(device)
        targets = [target.to(device) for target in targets]

        # 清梯度
        optimizer.zero_grad(set_to_none=True)

        # 前向（原生 AMP，支持 fp32/fp16/bf16）
        # CHANGED: 用 use_autocast + amp_dtype，而不是 scaler.is_enabled()
        with make_cuda_autocast(amp_dtype, enabled=use_autocast):
            loss_dict = model(
                images, targets, ite=iteration, logger=logger,
                sgd_data=[imgs, tar1] if imgs is not None else None,
                amp_scaler=(scaler if scaler.is_enabled() else None)  # 仅 fp16 传 scaler；bf16/fp32 传 None
            )

        # 是否已在模型内 backward（严格平均方案）
        internal_backward = bool(loss_dict.get("gradient_accumulated", False))

        if isinstance(loss_dict, dict) and internal_backward:
            ld_for_log = {
                k: v for k, v in loss_dict.items()
                if k not in ("gradient_accumulated", "patches_iter_total")
                   and ("loss" in k or k.endswith("_fallback"))
            }
            loss_dict_reduced = reduce_loss_dict(ld_for_log)
            losses_reduced = sum((v for v in loss_dict_reduced.values()
                                  if hasattr(v, "item")),
                                 start=torch.tensor(0.0, device=device))

        else:
            if loss_dict:
                losses = sum(loss for loss in loss_dict.values())
            else:
                losses = torch.tensor(0.0, device=device, requires_grad=True)
            loss_dict_reduced = reduce_loss_dict(loss_dict)
            losses_reduced = sum((v for v in loss_dict_reduced.values() if hasattr(v, "item")),
                                 start=torch.tensor(0.0, device=device))
            # CHANGED: 仅 fp16 用 GradScaler 缩放；bf16/fp32 直接 backward
            if scaler.is_enabled():  # fp16
                scaler.scale(losses).backward()
            else:  # bf16 / fp32
                losses.backward()

        # 统计（先更新 meters 再做 step）
        meters.update(loss=losses_reduced, **loss_dict_reduced)

        # 反缩放→预范数→裁剪→step→update
        # CHANGED: 仅 fp16 需要 unscale_
        if scaler.is_enabled():  # fp16
            scaler.unscale_(optimizer)
        # 检测非有限梯度
        grads_finite = True
        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                if not torch.isfinite(p.grad).all():
                    grads_finite = False
                    break
        if not grads_finite:
            logger.warning(f"[iter {iteration}] Non-finite grads, skip step.")
            optimizer.zero_grad(set_to_none=True)
            if scaler.is_enabled():
                scaler.update()  # 让 scaler 自行衰减
            continue


        # 预裁剪梯度范数（可选）
        grad_preclip = None
        try:
            gn = torch.nn.utils.clip_grad_norm_(
                (p for _, p in model.named_parameters() if p.requires_grad),
                float('inf')
            )
            grad_preclip = gn.item() if torch.is_tensor(gn) else float(gn)
        except Exception:
            grad_preclip = None

        clip_grad_norm([(n, p) for n, p in model.named_parameters() if p.requires_grad],
                       max_norm=cfg.SOLVER.GRAD_NORM_CLIP, logger=logger,
                       verbose=(iteration % cfg.SOLVER.PRINT_GRAD_FREQ == 0), clip=True)

        # CHANGED: fp16 用 scaler.step/update；bf16/fp32 直接 optimizer.step()
        if scaler.is_enabled():  # fp16
            scaler.step(optimizer)
            scaler.update()
        else:  # bf16 / fp32
            optimizer.step()

        # 计时
        batch_time = time.time() - end
        end = time.time()
        meters.update(time=batch_time, data=data_time)



        # SwanLab 标量日志（全）
        step_for_log = int(iteration - cfg.ite_resume)
        gpu_mem_mb = torch.cuda.max_memory_allocated() / 1024.0 / 1024.0
        amp_scale = None
        try:
            amp_scale = scaler.get_scale()
        except Exception:
            pass

        # 损失项
        log_losses = {f"train_loss/{k}": to_float_safe(v) for k, v in loss_dict_reduced.items()}
        # 其它指标
        log_common = {
            "train_loss/total": to_float_safe(losses_reduced),
            "lr": to_float_safe(optimizer.param_groups[-1]["lr"]),
            "time/iter": to_float_safe(batch_time),
            "time/data": to_float_safe(data_time),
            "gpu/mem_mb": to_float_safe(gpu_mem_mb),
            "grad/norm_preclip": to_float_safe(grad_preclip),
            "grad/clip_max": to_float_safe(cfg.SOLVER.GRAD_NORM_CLIP),
            "grad/was_clipped": to_float_safe(
                1.0 if (grad_preclip is not None and grad_preclip > float(cfg.SOLVER.GRAD_NORM_CLIP)) else 0.0),
        }
        if amp_scale is not None:
            log_common["amp/loss_scale"] = to_float_safe(amp_scale)

        # 如果模型内返回了每迭代补丁数，一并记录
        if isinstance(loss_dict, dict):
            pit = loss_dict.get("patches_iter_total", None)
            pit = to_float_safe(pit)
            if pit is not None:
                log_common["patches/iter_total"] = pit

        sl_log(swanlab_run, {**log_losses, **log_common}, step_for_log)

        # 训练日志（控制台）
        if iteration % cfg.Print_iter == 0 or iteration == max_iter:
            eta_seconds = meters.time.global_avg * (max_iter - iteration)
            eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))
            logger.info(
                meters.delimiter.join(
                    ["eta: {eta}", "iter: {iter}", "{meters}", "lr: {lr:.6f}", "max mem: {memory:.0f}"]
                ).format(
                    eta=eta_string, iter=iteration, meters=str(meters),
                    lr=optimizer.param_groups[-1]["lr"],
                    memory=torch.cuda.max_memory_allocated() / 1024.0 / 1024.0
                )
            )
            # 可选图像日志（保留你原逻辑）
            if swanlab_run is not None and get_rank() == 0 and hasattr(cfg.SWANLAB, "LOG_IMG_ITER") \
                    and cfg.SWANLAB.LOG_IMG_ITER > 0 and iteration % cfg.SWANLAB.LOG_IMG_ITER == 0:
                img_to_log = None
                if isinstance(imgs, list) and len(imgs) > 0:
                    img_to_log = imgs[0]
                elif isinstance(imgs, torch.Tensor) and imgs.numel() > 0:
                    img_to_log = imgs[0]
                if img_to_log is not None:
                    try:
                        img_np = img_to_log.detach().cpu().numpy()
                        if img_np.ndim == 3 and img_np.shape[0] in [1, 3]:
                            img_np = img_np.transpose(1, 2, 0)
                            if img_np.shape[2] == 1:
                                img_np = img_np.squeeze(2)
                        img_np = (img_np * 255.0).astype("uint8") if img_np.max() <= 1.0 else img_np.astype("uint8")
                        swanlab_log_image(swanlab_run, "train/sample_image", img_np, step_for_log)
                    except Exception:
                        pass

        # 保存
        # 保存（仅 rank0）
        if (iteration % cfg.SOLVER.CHECKPOINT_PERIOD == 0) or (iteration == max_iter):
            if get_rank() == 0:
                if cfg.Type != "CV":
                    filename = cfg.OUTPUT_DIR + "/" + str(iteration) + ".pth"
                    meta = {"CLASSES": ('ship', 'boat', 'crane', 'goods_yard', 'tank', 'storehouse', 'breakwater', 'dock',
                                    'airplane', 'boarding_bridge', 'runway', 'taxiway', 'terminal', 'apron',
                                    'gas_station', 'truck', 'car', 'truck_parking', 'car_parking', 'bridge',
                                    'cooling_tower', 'chimney', 'vapor', 'smoke', 'genset', 'coal_yard',
                                    'lattice_tower', 'substation', 'wind_mill', 'cement_concrete_pavement', 'toll_gate',
                                    'flood_dam', 'gravity_dam', 'ship_lock', 'ground_track_field', 'basketball_court',
                                    'engineering_vehicle', 'foundation_pit', 'intersection', 'soccer_ball_field',
                                    'tennis_court', 'tower_crane', 'unfinished_building', 'arch_dam', 'roundabout',
                                    'baseball_diamond', 'stadium', 'containment_vessel')}
                    save_checkpoint(model, filename, optimizer=optimizer, meta=meta)
                else:
                    checkpointer.save("model_{:07d}".format(iteration), **arguments)
                    if iteration == max_iter:
                        checkpointer.save("model_final", **arguments)

        # 验证
        val_result = None
        if iteration % cfg.SOLVER.VAL_PERIOD == 0:
            torch.cuda.empty_cache()
            val_result = run_val(cfg, model, val_data_loaders, distributed, logger,
                                 output_folder=cfg.outpath, swanlab_run=swanlab_run,
                                 ite=int(iteration - cfg.ite_resume))
            last_val_result = float(val_result) if val_result is not None else None
            torch.cuda.empty_cache()
            if last_val_result is not None and last_val_result > best_val_result and get_rank() == 0:
                best_val_result = last_val_result
            if get_rank() == 0:
                # best
                if cfg.Type == "CV" and checkpointer is not None:
                    checkpointer.save(f"model_best_{best_val_result:.6f}",
                                  **{**arguments, "best_val_result": best_val_result})
                else:
                    best_path = os.path.join(cfg.OUTPUT_DIR, f"model_best_{best_val_result:.6f}.pth")
                    meta = {
                        "CLASSES": ('ship', 'boat', 'crane', 'goods_yard', 'tank', 'storehouse', 'breakwater', 'dock',
                                    'airplane', 'boarding_bridge', 'runway', 'taxiway', 'terminal', 'apron',
                                    'gas_station', 'truck', 'car', 'truck_parking', 'car_parking', 'bridge',
                                    'cooling_tower', 'chimney', 'vapor', 'smoke', 'genset', 'coal_yard',
                                    'lattice_tower', 'substation', 'wind_mill', 'cement_concrete_pavement', 'toll_gate',
                                    'flood_dam', 'gravity_dam', 'ship_lock', 'ground_track_field', 'basketball_court',
                                    'engineering_vehicle', 'foundation_pit', 'intersection', 'soccer_ball_field',
                                    'tennis_court', 'tower_crane', 'unfinished_building', 'arch_dam', 'roundabout',
                                    'baseball_diamond', 'stadium', 'containment_vessel'),
                        "best_val_result": best_val_result,
                        "iteration": iteration,
                        }
                    save_checkpoint(model if not distributed else model.module, best_path, optimizer=optimizer, meta=meta)
                sl_log(swanlab_run, {"val/best_val_result": best_val_result}, int(iteration - cfg.ite_resume))

            if cfg.SOLVER.SCHEDULE.TYPE == "WarmupReduceLROnPlateau":
                if last_val_result is not None:
                    scheduler.step(last_val_result, epoch=iteration)
            if hasattr(scheduler, "stage_count") and scheduler.stage_count >= cfg.SOLVER.SCHEDULE.MAX_DECAY_STEP:
                logger.info("Trigger MAX_DECAY_STEP at iteration {}.".format(iteration))
            if cfg.Type == "CV" and checkpointer is not None:
                checkpointer.save("model_final", **arguments)
            else:
                final_path = os.path.join(cfg.OUTPUT_DIR, "model_final.pth")
                save_checkpoint(model if not distributed else model.module, final_path, optimizer=optimizer, meta={})
        else:
            scheduler.step()

    total_training_time = time.time() - start_training_time
    total_time_str = str(datetime.timedelta(seconds=int(total_training_time)))
    logger.info("Total training time: {} ({:.4f} s / it)".format(total_time_str, total_training_time / max_iter))
    return model


def fix_eval_modules(eval_modules):
    for module in eval_modules:
        for _, param in module.named_parameters():
            param.requires_grad = False
        # DO NOT use module.eval(),
        # otherwise the module will be in the test mode,
        # i.e., all self.training condition is set to False


def run_val(cfg, model, val_data_loaders, distributed, logger,m = None,ite = None,CCM = None,output_folder = None,vae = None,swanlab_run=None):
    val = 1
    if distributed:
        model = model.module
    torch.cuda.empty_cache()
    iou_types = ("bbox",)
    if cfg.MODEL.MASK_ON:
        iou_types = iou_types + ("segm",)
    if cfg.MODEL.KEYPOINT_ON:
        iou_types = iou_types + ("keypoints",)
    if cfg.MODEL.RELATION_ON:
        iou_types = iou_types + ("relations",)
    if cfg.MODEL.ATTRIBUTE_ON:
        iou_types = iou_types + ("attributes",)

    dataset_names = cfg.DATASETS.VAL
    val_result = []
    main_metric_val = 0.0
    for dataset_name, val_data_loader in zip(dataset_names, val_data_loaders):
        dataset_result = inference(
            cfg,
            model,
            val_data_loader,
            dataset_name=dataset_name,
            iou_types=iou_types,
            box_only=False if cfg.MODEL.RETINANET_ON else cfg.MODEL.RPN_ONLY,
            device=cfg.MODEL.DEVICE,
            expected_results=cfg.TEST.EXPECTED_RESULTS,
            expected_results_sigma_tol=cfg.TEST.EXPECTED_RESULTS_SIGMA_TOL,
            output_folder=output_folder,
            logger=logger,
            m=m,
            val=val,
            ite=ite,
            CCM = CCM,
            vae = vae
        )
        synchronize()
        val_result.append(dataset_result)
        # 先打印结构
        logger.info(f"[VAL] Dataset: {dataset_name} | Raw result type: {type(dataset_result)}")
        logger.info(f"[VAL] Dataset: {dataset_name} | Raw result content: {dataset_result}")
        # 如果是字典类型，拿 main_metric 或 mAP 作为主指标
        # 解析主指标
        if isinstance(dataset_result, dict):
            main_metric_val = dataset_result.get("main_metric") or dataset_result.get("mAP") or 0.0
            # SwanLab: 记录明细
            if get_rank() == 0 and swanlab_run is not None and ite is not None:
                log_data = {f"val/{k}": to_float(v) for k, v in dataset_result.items()}
                swanlab_log(swanlab_run, log_data, int(ite))
        else:
            main_metric_val = float(dataset_result)
            if get_rank() == 0 and swanlab_run is not None and ite is not None:
                swanlab_log(swanlab_run, {"val/main_metric": to_float(dataset_result)}, int(ite))


        # ===== SwanLab 日志记录 =====
        if swanlab_run is not None and ite is not None and get_rank() == 0:
            try:
                log_data = {}
                if isinstance(dataset_result, dict):
                    for k, v in dataset_result.items():
                        log_data[f"val/{k}"] = float(v)
                else:
                    log_data["val/main_metric"] = float(dataset_result)
                swanlab_run.log(log_data, step=ite)
                logger.info(f"[SwanLab] 已记录验证集指标: {log_data}")
            except Exception as e:
                logger.warning(f"[SwanLab] 记录验证集指标失败: {e}")
        # ==============================

    # support for multi gpu distributed testing
    gathered_result = all_gather(torch.tensor(main_metric_val).cpu())
    gathered_result = [t.view(-1) for t in gathered_result]
    gathered_result = torch.cat(gathered_result, dim=-1).view(-1)
    valid_result = gathered_result[gathered_result >= 0]
    val_result_avg = float(valid_result.mean()) if valid_result.numel() > 0 else 0.0

    del gathered_result, valid_result
    torch.cuda.empty_cache()

    logger.info(f"[VAL] Aggregated main metric over GPUs: {val_result_avg}")

    return val_result_avg


def run_test(cfg, model, distributed, logger, m = None,CCM = None,swanlab_run=None):
    val = 2
    if distributed:
        model = model.module
    torch.cuda.empty_cache()
    iou_types = ("bbox",)
    if cfg.MODEL.MASK_ON:
        iou_types = iou_types + ("segm",)
    if cfg.MODEL.KEYPOINT_ON:
        iou_types = iou_types + ("keypoints",)
    if cfg.MODEL.RELATION_ON:
        iou_types = iou_types + ("relations",)
    if cfg.MODEL.ATTRIBUTE_ON:
        iou_types = iou_types + ("attributes",)
    output_folders = [None] * len(cfg.DATASETS.TEST)
    dataset_names = cfg.DATASETS.TEST
    if cfg.OUTPUT_DIR:
        for idx, dataset_name in enumerate(dataset_names):
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference", dataset_name)
            mkdir(output_folder)
            output_folders[idx] = output_folder
    data_loaders_val = make_data_loader(cfg, mode='test', is_distributed=distributed)
    for output_folder, dataset_name, data_loader_val in zip(output_folders, dataset_names, data_loaders_val):
        dataset_result = inference(
            cfg,
            model,
            data_loader_val,
            dataset_name=dataset_name,
            iou_types=iou_types,
            box_only=False if cfg.MODEL.RETINANET_ON else cfg.MODEL.RPN_ONLY,
            device=cfg.MODEL.DEVICE,
            expected_results=cfg.TEST.EXPECTED_RESULTS,
            expected_results_sigma_tol=cfg.TEST.EXPECTED_RESULTS_SIGMA_TOL,
            output_folder=output_folder,
            logger=logger,
            val=val,
        )
        synchronize()
        # 打印结构
        if dataset_result is None:
            logger.warning(f"[TEST] Dataset: {dataset_name} returned None result.")
        else:
            logger.info(f"[TEST] Dataset: {dataset_name} | Raw result type: {type(dataset_result)}")
            logger.info(f"[TEST] Dataset: {dataset_name} | Raw result content: {dataset_result}")

            # ===== SwanLab 日志记录 =====
            if swanlab_run is not None and get_rank() == 0:
                try:
                    log_data = {}
                    if isinstance(dataset_result, dict):
                        for k, v in dataset_result.items():
                            log_data[f"test/{k}"] = float(v)
                    else:
                        log_data["test/main_metric"] = float(dataset_result)

                    if False:
                        step_to_log = cfg.SOLVER.MAX_ITER  # 与训练曲线对齐
                        logger.info(f"[SwanLab] Final test at step {step_to_log}")
                    else:
                        step_to_log = 0  # 单独测试从 0 开始
                        logger.info(f"[SwanLab] Standalone test at step {step_to_log}")

                    swanlab_run.log(log_data, step=step_to_log)
                    logger.info(f"[SwanLab] 已记录测试集指标: {log_data}")
                except Exception as e:
                    logger.warning(f"[SwanLab] 记录测试集指标失败: {e}")
            # ============================


def main(debug=False):
    import os, linecache

    _orig_updatecache = linecache.updatecache

    def updatecache_debug(filename, module_globals=None):
        try:
            return _orig_updatecache(filename, module_globals)
        except UnicodeDecodeError as e:
            print("\n[LINECACHE][UnicodeDecodeError]")
            print("  filename =", repr(filename))
            print("  exists   =", os.path.exists(filename))
            try:
                if os.path.exists(filename):
                    with open(filename, "rb") as f:
                        head = f.read(64)
                    print("  head(64) =", head)
            except Exception as ee:
                print("  head read failed:", ee)
            raise

    linecache.updatecache = updatecache_debug

    parser = argparse.ArgumentParser(description="PyTorch Relation Detection Training")
    parser.add_argument(
        "--config-file",
        default='configs/e2e_relation_X_101_32_8_FPN_1x_trans_base.yaml',
        metavar="FILE",
        help="path to config file",
        type=str,
    )

    parser.add_argument("--local_rank", default=0)
    parser.add_argument(
        "--dist-backend",
        default=None,
        choices=["nccl", "gloo", "mpi"],
        help="torch.distributed backend; default auto: nccl on Linux, gloo on Windows",
    )

    parser.add_argument(
        "--skip-test",
        dest="skip_test",
        help="Do not test the final model",
        action="store_true",
    )

    parser.add_argument(
        "--log_name",
        default="log.txt",
        help="Do not test the final model",
        type=str,
    )

    parser.add_argument(
        "--mm_config",
        default='configs/RSOBB/STAR_obb_predcls_sgcls.py',
        help="Modify config options using the command-line",
        type=str,
    )

    parser.add_argument(
        "--mm_weight",
        default='PRE_WEI/OBB_Swin.pth',
        help="Modify config options using the command-line",
        type=str,

    )

    parser.add_argument(
        "opts",
        help="Modify config options using the command-line",
        default=None,
        nargs=argparse.REMAINDER,
    )





    args = parser.parse_args()
    num_gpus = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
    args.distributed = num_gpus > 1

    # LOCAL_RANK 优先取环境变量，否则回退到 args.local_rank
    try:
        local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    except Exception:
        local_rank = int(args.local_rank)
    # local_rank = int(os.environ['LOCAL_RANK']) if "WORLD_SIZE" in os.environ else 0

    if args.distributed:
        # 选择后端：优先命令行；否则按平台自适应
        import sys as _sys
        backend = args.dist_backend
        if backend is None:
            backend = "gloo" if _sys.platform.startswith("win") else "nccl"

        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)

        torch.distributed.init_process_group(
            backend=backend, init_method="env://"
        )
        synchronize()

    # 合并配置
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)

    # outpath 默认值与回填
    cfg.defrost()
    if hasattr(cfg, "set_new_allowed"):
        cfg.set_new_allowed(True)

    run_dir = cfg.OUTPUT_DIR
    val_dir = getattr(cfg, "val_outpath", None) or os.path.join(run_dir, "val")
    test_dir = getattr(cfg, "test_outpath", None) or os.path.join(run_dir, "test")
    out_dir = getattr(cfg, "outpath", None) or run_dir

    cfg.val_outpath = val_dir
    cfg.test_outpath = test_dir
    cfg.outpath = out_dir

    if hasattr(cfg, "set_new_allowed"):
        cfg.set_new_allowed(False)
    cfg.freeze()

    # 仅 rank0 创建目录
    if get_rank() == 0:
        if run_dir: mkdir(run_dir)
        if val_dir: os.makedirs(val_dir, exist_ok=True)
        if test_dir: os.makedirs(test_dir, exist_ok=True)

    # 日志文件名兜底
    log_name = getattr(args, "log_name", f"log_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.txt")


    logger = setup_logger("maskrcnn_benchmark", run_dir, get_rank(),filename=args.log_name)
    logger.info("Using {} GPUs".format(num_gpus))
    logger.info(args)

    logger.info("Collecting env info (might take some time)")
    logger.info("\n" + collect_env_info())

    logger.info("Loaded configuration file {}".format(args.config_file))
    with open(args.config_file, "r") as cf:
        config_str = "\n" + cf.read()
        logger.info(config_str)

    logger.info("Running with config:\n{}".format(cfg))
    output_config_path = os.path.join(cfg.OUTPUT_DIR, 'config.yml')
    logger.info("Saving config into: {}".format(output_config_path))
    # save overloaded model config in the output directory
    save_config(cfg, output_config_path)
    # ============================ SwanLab 初始化 ============================
    swanlab_run = None
    # 只有主进程才初始化 SwanLab
    if get_rank() == 0:
        if cfg.SWANLAB.ENABLE:
            try:
                # 获取实验名称，如果为空则生成
                experiment_name, experiment_name_source = resolve_swanlab_experiment_name(cfg, args)

                # An environment override keeps server storage policy out of experiment configs.
                configured_log_dir = (
                    str(cfg.SWANLAB.LOGDIR).strip()
                    if hasattr(cfg.SWANLAB, "LOGDIR") and cfg.SWANLAB.LOGDIR
                    else ""
                )
                env_log_dir = os.environ.get("GLNET_SWANLAB_LOGDIR", "").strip()
                log_dir = env_log_dir or configured_log_dir or "swanlog"
                log_dir = os.path.abspath(os.path.expanduser(log_dir))
                log_dir_source = (
                    "env:GLNET_SWANLAB_LOGDIR"
                    if env_log_dir
                    else ("cfg.SWANLAB.LOGDIR" if configured_log_dir else "default:swanlog")
                )
                # SwanLab does not require the log directory to exist beforehand.
                os.makedirs(log_dir, exist_ok=True)

                logger.info(
                    f"Initializing SwanLab with Project: {cfg.SWANLAB.PROJECT}, Experiment: {experiment_name}, "
                    f"Source: {experiment_name_source}, LogDir: {log_dir}, "
                    f"LogDirSource: {log_dir_source}")

                swanlab_run = swanlab.init(
                    project=cfg.SWANLAB.PROJECT,
                    workspace=cfg.SWANLAB.WORKSPACE if hasattr(cfg.SWANLAB, "WORKSPACE") else None,
                    name=experiment_name,
                    description=cfg.SWANLAB.DESCRIPTION if hasattr(cfg.SWANLAB, "DESCRIPTION") else "",
                    tags=cfg.SWANLAB.TAGS if hasattr(cfg.SWANLAB, "TAGS") else [],
                    log_level=cfg.SWANLAB.LOG_LEVEL if hasattr(cfg.SWANLAB, "LOG_LEVEL") else "info",
                    logdir=log_dir  # 使用 logdir
                )

                if swanlab_run:
                    # 将 cfg 对象转换为字典再传递给 config
                    # YACS cfg.dump() 返回 YAML 字符串，需要解析成字典
                    # 或者只记录 SwanLab 相关的部分，更安全
                    # 记录完整的配置，但需要确保它是可序列化的字典
                    # 最简单安全的方法是记录 SwanLab 相关的配置
                    swanlab_run.config.update(dict(cfg.SWANLAB))
                    # 如果需要记录完整的 cfg，可以考虑以下方式
                    # from yaml import safe_load
                    # swanlab_run.config.update({"full_config": safe_load(cfg.dump())})

                    logger.info("SwanLab 初始化成功！")
            except Exception as e:
                logger.error(f"SwanLab 初始化失败: {e}", exc_info=True)
                # 如果初始化失败，则禁用 SwanLab
                cfg.defrost()
                cfg.SWANLAB.ENABLE = False
                cfg.freeze()
        else:
            logger.info("SwanLab is disabled in config (SWANLAB.ENABLE is False).")
    else:
        logger.info(f"Process {get_rank()} is not the main process, skipping SwanLab initialization.")

    # 训练开始前重新冻结 cfg (如果之前解冻过)
    # if not cfg.is_frozen():
    #     cfg.freeze()

    # ======================= SwanLab 初始化结束 =======================

    
    model = train(cfg, local_rank, args.distributed, logger, debug=debug, mmcf =  args.mm_config ,mmwei =  args.mm_weight,swanlab_run=swanlab_run)
    if not args.skip_test:
        run_test(cfg, model, args.distributed, logger,swanlab_run=swanlab_run,)



if __name__ == "__main__":
    # import maskrcnn_benchmark;
    #
    # print(maskrcnn_benchmark.__file__)
    import sys

    print('running with system paths :', sys.path)
    main()

    


    
