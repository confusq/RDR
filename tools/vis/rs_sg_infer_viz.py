# tools/vis/rs_sg_infer_viz.py
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np
import cv2

# 使用非交互后端，避免服务器无GUI报错
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import colorsys

try:
    import torch
except Exception:
    torch = None

# graphviz 可选导入
try:
    import graphviz  # type: ignore
except Exception:
    graphviz = None
    print("Warning: Graphviz Python package not found. Graphviz scene graph export will be skipped.")

# 仅供类型检查引用，运行期不访问 graphviz
if TYPE_CHECKING:
    from graphviz import Digraph as GraphvizDigraph
else:
    GraphvizDigraph = object


# ========== 基础绘图容器（替代 detectron2.VisImage） ==========
class SimplifiedVisImage:
    def __init__(self, image_rgb: np.ndarray):
        h, w = image_rgb.shape[:2]
        self.fig, self.ax = plt.subplots(1, 1, figsize=(w / 100.0, h / 100.0), dpi=100)
        self.ax.imshow(image_rgb)
        self.ax.set_axis_off()
        self.fig.set_tight_layout(True)
        self.fig.canvas.draw()  # 初始化渲染

    def get_image(self) -> np.ndarray:
        self.fig.canvas.draw()
        w, h = self.fig.canvas.get_width_height()
        buf = np.frombuffer(self.fig.canvas.tostring_rgb(), dtype=np.uint8)
        buf = buf.reshape(h, w, 3)
        plt.close(self.fig)
        return buf


# ========== 配色 ==========
def _gen_colors(num_colors: int) -> List[Tuple[int, int, int]]:
    colors = []
    for i in range(max(num_colors, 1)):
        h = i / max(num_colors, 1)
        s, v = 0.9, 0.9
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        colors.append((int(r * 255), int(g * 255), int(b * 255)))
    return colors

def get_colormap(num_colors: int) -> List[Tuple[int, int, int]]:
    return _gen_colors(num_colors)

def adjust_text_color(color01: Tuple[float, float, float]) -> Tuple[float, float, float]:
    c = np.array(color01) * 0.7
    c = np.maximum(c, 0.2)
    c[np.argmax(c)] = max(0.8, np.max(c))
    return tuple(c.tolist())


# ========== 文本 ==========
def draw_text(
    viz_img: SimplifiedVisImage,
    text: str,
    x: float,
    y: float,
    color: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    size: float = 10,
    padding: float = 5,
    box_color: str = "black",
) -> float:
    t = viz_img.ax.text(
        x, y, text, size=size,
        bbox={"facecolor": box_color, "alpha": 0.8, "pad": padding, "edgecolor": "none"},
        va="top", ha="left", color=color, zorder=10, rotation=0,
    )
    viz_img.fig.canvas.draw()
    ex = t.get_bbox_patch().get_extents()
    return ex.width


# ========== OBB (le90) ==========
def obb_le90_to_poly(obb: np.ndarray) -> np.ndarray:
    # obb: [xc, yc, w, h, theta_rad] with theta in [-pi/2, 0)
    xc, yc, w, h, th = obb.astype(np.float32)
    pts = np.array([[-w/2, -h/2],
                    [ w/2, -h/2],
                    [ w/2,  h/2],
                    [-w/2,  h/2]], dtype=np.float32)
    cos_t, sin_t = np.cos(th), np.sin(th)
    R = np.array([[cos_t, -sin_t],
                  [sin_t,  cos_t]], dtype=np.float32)
    rot = (pts @ R.T) + np.array([xc, yc], dtype=np.float32)
    return rot

def draw_obb_on_ax(
    ax,
    obb: np.ndarray,
    color01: Tuple[float, float, float],
    label: Optional[str] = None,
    score: Optional[float] = None,
    scale_xy: Tuple[float, float] = (1.0, 1.0),
    lw: float = 2.0,
):
    poly = obb_le90_to_poly(np.asarray(obb))
    poly[:, 0] *= scale_xy[0]
    poly[:, 1] *= scale_xy[1]
    patch = plt.Polygon(poly, fill=False, edgecolor=color01, linewidth=lw, alpha=0.9)
    ax.add_patch(patch)
    if label is not None:
        text = f"{label}" if score is None else f"{label} {score:.2f}"
        idx = np.argmin(poly[:, 1])
        x0, y0 = poly[idx, 0], poly[idx, 1]
        ax.text(
            x0, y0 - 3, text, fontsize=8, color="white",
            bbox=dict(facecolor=color01, alpha=0.7, edgecolor="none", pad=1),
            va="bottom", ha="left"
        )


# ========== 结果统一 ==========
class UnifiedResult:
    def __init__(self, bbox, pred_labels, pred_scores, rel_pair_idxs=None, pred_rel_labels=None, pred_rel_scores=None):
        self.bbox = bbox
        self.extra_fields = {
            "pred_labels": pred_labels,
            "pred_scores": pred_scores,
            "rel_pair_idxs": rel_pair_idxs if rel_pair_idxs is not None else np.zeros((0, 2), dtype=int),
            "pred_rel_labels": pred_rel_labels if pred_rel_labels is not None else np.zeros((0,), dtype=int),
            "pred_rel_scores": pred_rel_scores if pred_rel_scores is not None else None,
        }

def to_numpy(x):
    if torch is not None and hasattr(torch, "Tensor") and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def unify_result(result: Any) -> UnifiedResult:
    # 自定义 BoxList 风格：.bbox + .extra_fields
    if hasattr(result, "bbox") and hasattr(result, "extra_fields"):
        bbox = to_numpy(result.bbox)
        ef = result.extra_fields
        return UnifiedResult(
            bbox=bbox,
            pred_labels=to_numpy(ef.get("pred_labels")),
            pred_scores=to_numpy(ef.get("pred_scores")),
            rel_pair_idxs=to_numpy(ef.get("rel_pair_idxs")) if ef.get("rel_pair_idxs") is not None else None,
            pred_rel_labels=to_numpy(ef.get("pred_rel_labels")) if ef.get("pred_rel_labels") is not None else None,
            pred_rel_scores=to_numpy(ef.get("pred_rel_scores")) if ef.get("pred_rel_scores") is not None else None,
        )
    # DetDataSample 风格
    if hasattr(result, "pred_instances"):
        inst = result.pred_instances
        return UnifiedResult(
            bbox=to_numpy(getattr(inst, "bboxes")),
            pred_labels=to_numpy(getattr(inst, "labels")),
            pred_scores=to_numpy(getattr(inst, "scores")),
            rel_pair_idxs=to_numpy(getattr(result, "pred_rel_pair_idxs", None)),
            pred_rel_labels=to_numpy(getattr(result, "pred_rel_labels", None)),
            pred_rel_scores=to_numpy(getattr(result, "pred_rel_scores", None)),
        )
    # dict 风格
    if isinstance(result, dict):
        return UnifiedResult(
            bbox=to_numpy(result.get("bboxes")),
            pred_labels=to_numpy(result.get("labels")),
            pred_scores=to_numpy(result.get("scores")),
            rel_pair_idxs=to_numpy(result.get("rel_pair_idxs")) if result.get("rel_pair_idxs") is not None else None,
            pred_rel_labels=to_numpy(result.get("pred_rel_labels")) if result.get("pred_rel_labels") is not None else None,
            pred_rel_scores=to_numpy(result.get("pred_rel_scores")) if result.get("pred_rel_scores") is not None else None,
        )
    # list/tuple -> 取第一项
    if isinstance(result, (list, tuple)) and len(result) > 0:
        return unify_result(result[0])
    raise ValueError("Unsupported result type; cannot unify.")


# ========== 构建数据字典 ==========
def build_data_from_unified(uni: UnifiedResult, file_name: str, H: int, W: int) -> Dict[str, Any]:
    bboxes = to_numpy(uni.bbox)  # (N,5) [xc,yc,w,h,theta]
    labels = to_numpy(uni.extra_fields["pred_labels"])
    scores = to_numpy(uni.extra_fields["pred_scores"])
    annos = [{"rbbox": b.tolist(), "category_id": int(l), "score": float(s)} for b, l, s in zip(bboxes, labels, scores)]
    relations = []
    pair_idxs = to_numpy(uni.extra_fields["rel_pair_idxs"])
    rel_labels = to_numpy(uni.extra_fields["pred_rel_labels"])
    if pair_idxs is not None and rel_labels is not None and len(pair_idxs) == len(rel_labels):
        for (s, o), r in zip(pair_idxs, rel_labels):
            relations.append([int(s), int(o), int(r)])
    return {"file_name": file_name, "height": H, "width": W, "annotations": annos, "relations": relations}


# ========== 可视化（主图 + 文本；可选Graphviz） ==========
def viz_rs_scene_graph(
    uni: UnifiedResult,
    image_rgb: np.ndarray,
    file_name: str,
    obj_cats: List[str],
    rel_cats: List[str],
    resize: Optional[Tuple[int, int]] = None,
    n_rels: Optional[int] = None,
    draw_edges_on_image: bool = False,
    return_graph: bool = True,
) -> Tuple[np.ndarray, Optional[GraphvizDigraph], Optional[str]]:
    H0, W0 = image_rgb.shape[:2]
    data = build_data_from_unified(uni, file_name, H0, W0)

    img = image_rgb.copy()
    scale_x = scale_y = 1.0
    if resize:
        tgtW, tgtH = resize
        img = cv2.resize(img, (tgtW, tgtH))
        scale_x, scale_y = tgtW / W0, tgtH / H0

    vis_img = SimplifiedVisImage(img.copy())
    annos = data["annotations"]
    N = len(annos)
    obj_colors_raw = get_colormap(max(N, 1))
    obj_colors01 = (np.array(obj_colors_raw) / 255.0).tolist()

    for i, a in enumerate(annos):
        cid = int(a["category_id"])
        name = obj_cats[cid] if cid < len(obj_cats) else f"Cat_{cid}"
        score = a.get("score", None)
        color = tuple(obj_colors01[i % len(obj_colors01)])
        draw_obb_on_ax(
            vis_img.ax, np.array(a["rbbox"], dtype=np.float32),
            color01=color, label=name, score=score,
            scale_xy=(scale_x, scale_y), lw=2.0
        )

    if draw_edges_on_image and data["relations"]:
        for (s_idx, o_idx, rel_id) in data["relations"]:
            if s_idx >= N or o_idx >= N:
                continue
            sx, sy, _, _, _ = annos[s_idx]["rbbox"]
            ox, oy, _, _, _ = annos[o_idx]["rbbox"]
            sx *= scale_x; sy *= scale_y; ox *= scale_x; oy *= scale_y
            rel = rel_cats[rel_id] if rel_id < len(rel_cats) else f"Rel_{rel_id}"
            vis_img.ax.plot([sx, ox], [sy, oy], color="yellow", linewidth=1.0, alpha=0.7)
            mx, my = (sx + ox) / 2.0, (sy + oy) / 2.0
            vis_img.ax.text(mx, my, rel, fontsize=8, color="black",
                            bbox=dict(facecolor="yellow", alpha=0.7, edgecolor="none", pad=1),
                            va="center", ha="center")

    img_with_obb = vis_img.get_image()

    # 文本区
    rels = list(data["relations"])
    if n_rels is not None:
        rels = rels[:n_rels]
    obj_labels = [obj_cats[int(a["category_id"])] if int(a["category_id"]) < len(obj_cats) else f"Cat_{int(a['category_id'])}" for a in annos]

    top_pad, bottom_pad, left_pad = 20, 20, 20
    text_size, text_pad, row_pad = 10, 5, 10
    text_h = text_size + 2 * text_pad
    rel_count = len(rels)
    graph_h = max(top_pad + bottom_pad + rel_count * (text_h + row_pad) - (row_pad if rel_count > 0 else 0), 60)
    graph_w = img_with_obb.shape[1]

    viz_graph = SimplifiedVisImage(np.full((graph_h, graph_w, 3), 255, dtype=np.uint8))
    obj_text_colors = [adjust_text_color(tuple(c)) for c in obj_colors01]
    cur_x, cur_y = left_pad, top_pad
    for i, (s_idx, o_idx, rel_id) in enumerate(rels):
        if s_idx >= len(obj_labels) or o_idx >= len(obj_labels):
            continue
        s_label = obj_labels[s_idx]; o_label = obj_labels[o_idx]
        rel_label = rel_cats[rel_id] if rel_id < len(rel_cats) else f"Rel_{rel_id}"
        w = draw_text(viz_graph, f"{i+1}.", cur_x, cur_y, size=text_size, padding=text_pad, box_color="white"); cur_x += w
        w = draw_text(viz_graph, s_label, cur_x, cur_y, color=obj_text_colors[s_idx], size=text_size, padding=text_pad); cur_x += w
        w = draw_text(viz_graph, rel_label, cur_x, cur_y, size=text_size, padding=text_pad, box_color="gainsboro"); cur_x += w
        w = draw_text(viz_graph, o_label, cur_x, cur_y, color=obj_text_colors[o_idx], size=text_size, padding=text_pad); cur_x += w
        cur_x, cur_y = left_pad, cur_y + text_h + row_pad

    rel_text_img = viz_graph.get_image()
    stacked = np.vstack([img_with_obb, rel_text_img])

    # Graphviz（可选）
    g, g_text = None, None
    if return_graph and (graphviz is not None):
        g = graphviz.Digraph()
        g.attr("node", style="filled", shape="record")
        g.attr(size="10,10")
        for idx, a in enumerate(annos):
            c = int(a["category_id"])
            g.node(f"obj_{idx}", obj_cats[c] if c < len(obj_cats) else f"Cat_{c}", color="orange")
        g_text = ""
        for idx, (s_idx, o_idx, rel_id) in enumerate(rels):
            if s_idx >= len(annos) or o_idx >= len(annos):
                continue
            s_name, o_name = obj_labels[s_idx], obj_labels[o_idx]
            rel_name = rel_cats[rel_id] if rel_id < len(rel_cats) else f"Rel_{rel_id}"
            g_text += f"({s_name} -> {rel_name} -> {o_name})\n"
            g.node(f"rel_{idx}", rel_name, color="lightblue2")
            g.edge(f"obj_{s_idx}", f"rel_{idx}")
            g.edge(f"rel_{idx}", f"obj_{o_idx}")

    return stacked, g, g_text


# ========== 辅助：取图路径 / 从tensor还原 ==========
def _try_get_img_path_from_target(target) -> Optional[str]:
    candidates = ["path", "file_name", "image_path", "img_path", "ori_file_name"]
    if isinstance(target, dict):
        for k in candidates:
            if k in target:
                return target[k]
    for k in candidates + ["image_id", "img_id"]:
        try:
            if hasattr(target, "get_field"):
                v = target.get_field(k)
                if isinstance(v, str):
                    return v
        except Exception:
            pass
        if hasattr(target, k):
            v = getattr(target, k)
            if isinstance(v, str):
                return v
    return None

def _try_get_img_path_from_dataset(dataset, img_idx_or_id) -> Optional[str]:
    try:
        if hasattr(dataset, "data_infos") and isinstance(img_idx_or_id, int):
            info = dataset.data_infos[img_idx_or_id]
            if isinstance(info, dict):
                if "img_path" in info: return info["img_path"]
                if "filename" in info:
                    prefix = getattr(dataset, "img_prefix", None)
                    return os.path.join(prefix, info["filename"]) if prefix else info["filename"]
    except Exception:
        pass
    try:
        if hasattr(dataset, "get_img_info") and hasattr(dataset, "id_to_img_map"):
            idx = dataset.id_to_img_map[img_idx_or_id]
            info = dataset.get_img_info(idx)
            if "file_name" in info: return info["file_name"]
    except Exception:
        pass
    return None

def _to_rgb_image_from_tensor(t):
    if t is None: return None
    if torch is None: return None
    x = t.detach().cpu().float()
    if x.dim() == 3 and x.shape[0] in (1, 3):
        if x.shape[0] == 1:
            x = x.repeat(3, 1, 1)
        x = x.clamp(0, 1)
        x = (x * 255.0).byte().permute(1, 2, 0).numpy()
        return x
    return None


# ========== 出口：在 run_val/Only_test 中调用 ==========
class VizSgConfig:
    def __init__(self,
                 out_dir: str,
                 obj_cats: Optional[List[str]] = None,
                 rel_cats: Optional[List[str]] = None,
                 theta_in_deg: bool = False,
                 draw_edges_on_image: bool = False,
                 n_rels: Optional[int] = None,
                 det_score_thr: float = 0.0,
                 rel_score_thr: Optional[float] = None,
                 save_graphviz: bool = False,
                 resize: Optional[Tuple[int, int]] = None,
                 max_images: Optional[int] = None):
        self.out_dir = out_dir
        self.obj_cats = obj_cats
        self.rel_cats = rel_cats
        self.theta_in_deg = theta_in_deg
        self.draw_edges_on_image = draw_edges_on_image
        self.n_rels = n_rels
        self.det_score_thr = det_score_thr
        self.rel_score_thr = rel_score_thr
        self.save_graphviz = save_graphviz
        self.resize = resize
        self.max_images = max_images

def get_viz_cfg_from_yacs(cfg) -> VizSgConfig:
    V = getattr(cfg, "VIZ_SG", None)
    def _get(name, default=None):
        return getattr(V, name) if V and hasattr(V, name) else default
    resize = _get("RESIZE", None)
    if isinstance(resize, str) and "x" in resize:
        try:
            w, h = resize.lower().split("x")
            resize = (int(w), int(h))
        except Exception:
            resize = None
    return VizSgConfig(
        out_dir=_get("OUT_DIR", "out_viz"),
        obj_cats=_get("OBJ_CATS", None),
        rel_cats=_get("REL_CATS", None),
        theta_in_deg=_get("THETA_IN_DEG", False),
        draw_edges_on_image=_get("DRAW_EDGES_ON_IMAGE", False),
        n_rels=_get("N_RELS", None),
        det_score_thr=float(_get("DET_SCORE_THR", 0.0)),
        rel_score_thr=_get("REL_SCORE_THR", None),
        save_graphviz=_get("SAVE_GRAPHVIZ", False),
        resize=resize,
        max_images=_get("MAX_IMAGES", None),
    )

def _filter_scores_inplace(uni: UnifiedResult, det_thr: float, rel_thr: Optional[float]):
    scores = to_numpy(uni.extra_fields["pred_scores"])
    keep = scores >= det_thr
    if keep.sum() != len(scores):
        uni.bbox = to_numpy(uni.bbox)[keep]
        uni.extra_fields["pred_labels"] = to_numpy(uni.extra_fields["pred_labels"])[keep]
        uni.extra_fields["pred_scores"] = scores[keep]
        pair = uni.extra_fields["rel_pair_idxs"]
        rel_lab = uni.extra_fields["pred_rel_labels"]
        rel_scr = uni.extra_fields["pred_rel_scores"]
        if pair is not None and len(pair) > 0 and rel_lab is not None:
            idx_map = -np.ones((len(keep),), dtype=int)
            idx_map[keep] = np.arange(keep.sum())
            s_new = idx_map[pair[:, 0]]
            o_new = idx_map[pair[:, 1]]
            valid = (s_new >= 0) & (o_new >= 0)
            if valid.any():
                uni.extra_fields["rel_pair_idxs"] = np.stack([s_new[valid], o_new[valid]], axis=1)
                uni.extra_fields["pred_rel_labels"] = rel_lab[valid]
                if rel_scr is not None:
                    uni.extra_fields["pred_rel_scores"] = rel_scr[valid]
            else:
                uni.extra_fields["rel_pair_idxs"] = np.zeros((0, 2), dtype=int)
                uni.extra_fields["pred_rel_labels"] = np.zeros((0,), dtype=int)
                uni.extra_fields["pred_rel_scores"] = None
    if rel_thr is not None and uni.extra_fields["pred_rel_scores"] is not None:
        rel_scr = uni.extra_fields["pred_rel_scores"]
        mx = rel_scr.max(axis=1)
        v = mx >= float(rel_thr)
        uni.extra_fields["rel_pair_idxs"] = uni.extra_fields["rel_pair_idxs"][v]
        uni.extra_fields["pred_rel_labels"] = uni.extra_fields["pred_rel_labels"][v]
        uni.extra_fields["pred_rel_scores"] = rel_scr[v]

class _nullcontext:
    def __enter__(self): return self
    def __exit__(self, *exc): return False

def export_rs_scene_graph_for_loader(
    cfg,
    model,
    data_loader,
    logger,
    viz_cfg: VizSgConfig,
    obj_cats: Optional[List[str]] = None,
    rel_cats: Optional[List[str]] = None,
):
    was_training = model.training
    model.eval()
    out_dir = Path(viz_cfg.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    if obj_cats is None:
        classes = getattr(model, "CLASSES", None)
        obj_cats = list(classes) if classes is not None else [f"obj_{i}" for i in range(256)]
    if rel_cats is None:
        rel_cats = [f"rel_{i}" for i in range(256)]

    # 标准化 loaders
    loaders = data_loader if isinstance(data_loader, (list, tuple)) else [data_loader]

    # 推断设备
    try:
        dev = next(model.parameters()).device
    except Exception:
        dev = torch.device(cfg.MODEL.DEVICE) if (torch is not None) else None

    def _to_device(x):
        if torch is None or x is None: return x
        try:
            if hasattr(x, "to"):
                return x.to(dev)
            if isinstance(x, (list, tuple)):
                return type(x)(_to_device(xx) for xx in x)
            return x
        except Exception:
            return x

    global_index = 0
    with torch.no_grad() if torch is not None else _nullcontext():
        for ld_idx, loader in enumerate(loaders):
            for bidx, batch in enumerate(loader):
                # 解析 batch
                if not isinstance(batch, (list, tuple)) or len(batch) == 0:
                    logger.warning(f"[viz] unexpected batch type at loader {ld_idx} batch {bidx}: {type(batch)}")
                    continue

                images = batch[0]
                targets = batch[1] if len(batch) > 1 else None
                imgs_raw = None
                for extra in batch[2:]:
                    if imgs_raw is None and (isinstance(extra, list) or (torch is not None and isinstance(extra, torch.Tensor))):
                        imgs_raw = extra

                # 搬到 device
                images_dev = _to_device(images)
                targets_dev = None
                if targets is not None:
                    if isinstance(targets, list):
                        targets_dev = [_to_device(t) for t in targets]
                    else:
                        targets_dev = _to_device(targets)

                # 前向：尝试多种签名
                results = None
                err_detail = None
                for call_idx in range(3):
                    try:
                        if call_idx == 0:
                            results = model(images_dev, targets_dev)
                        elif call_idx == 1:
                            results = model(images_dev)
                        else:
                            results = model(images=images_dev, targets=targets_dev)
                        break
                    except TypeError as e:
                        err_detail = str(e)
                        continue
                    except Exception as e:
                        err_detail = str(e)
                        break

                if results is None:
                    # 记录详细错误信息 + 输出仅原图（便于定位问题）
                    logger.warning(
                        f"[viz] inference failed at loader {ld_idx} batch {bidx}: {err_detail} | "
                        f"images type={type(images)} targets type={type(targets)}"
                    )

                # 将 batch 拆成 per-image 结果
                results_list = results if isinstance(results, (list, tuple)) else [results]

                # 取 tensors（ImageList.tensors 或纯 tensor）
                tensors = None
                if torch is not None:
                    if hasattr(images, "tensors"):
                        tensors = images.tensors
                    elif isinstance(images, torch.Tensor):
                        tensors = images

                # 遍历每张图
                num_imgs = len(results_list)
                for i in range(num_imgs):
                    res_i = results_list[i]

                    # 统一输出（若推理失败则用空结果）
                    if res_i is not None:
                        try:
                            uni = unify_result(res_i)
                        except Exception as e:
                            logger.warning(f"[viz] unify_result failed at loader {ld_idx} batch {bidx} idx {i}: {e}")
                            uni = UnifiedResult(bbox=np.zeros((0,5), dtype=np.float32),
                                                pred_labels=np.zeros((0,), dtype=np.int32),
                                                pred_scores=np.zeros((0,), dtype=np.float32))
                    else:
                        uni = UnifiedResult(bbox=np.zeros((0,5), dtype=np.float32),
                                            pred_labels=np.zeros((0,), dtype=np.int32),
                                            pred_scores=np.zeros((0,), dtype=np.float32))

                    # 角度单位
                    if viz_cfg.theta_in_deg and uni.bbox is not None and to_numpy(uni.bbox).shape[1] == 5:
                        b = to_numpy(uni.bbox); b[:, 4] = np.deg2rad(b[:, 4]); uni.bbox = b

                    # 分数过滤
                    _filter_scores_inplace(uni, viz_cfg.det_score_thr, viz_cfg.rel_score_thr)

                    # 准备原图
                    file_name = None; img_rgb = None

                    # target->文件名
                    if targets is not None:
                        if isinstance(targets, list) and len(targets) > i:
                            file_name = _try_get_img_path_from_target(targets[i])
                        elif not isinstance(targets, list):
                            file_name = _try_get_img_path_from_target(targets)

                    # dataset->文件名
                    if not file_name:
                        ds = getattr(loader, "dataset", None)
                        if ds is not None:
                            path2 = _try_get_img_path_from_dataset(ds, bidx)
                            if path2:
                                file_name = path2

                    # 从张量还原
                    if img_rgb is None:
                        if isinstance(imgs_raw, list) and len(imgs_raw) > i and torch is not None and isinstance(imgs_raw[i], torch.Tensor):
                            img_rgb = _to_rgb_image_from_tensor(imgs_raw[i])
                        elif torch is not None and isinstance(imgs_raw, torch.Tensor) and imgs_raw.dim() == 4:
                            img_rgb = _to_rgb_image_from_tensor(imgs_raw[i])
                        elif tensors is not None and tensors.dim() == 4:
                            img_rgb = _to_rgb_image_from_tensor(tensors[i])

                    # 从文件读取
                    if img_rgb is None and file_name and os.path.isfile(file_name):
                        img_bgr = cv2.imread(file_name)
                        if img_bgr is not None:
                            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

                    # 白底退化
                    if img_rgb is None:
                        H_est, W_est = 1024, 1024
                        b = to_numpy(uni.bbox)
                        if b is not None and b.size > 0:
                            xc, yc, w, h, *_ = b[0]
                            W_est = int(max(512, xc * 2 + w * 2)); H_est = int(max(512, yc * 2 + h * 2))
                        img_rgb = np.full((H_est, W_est, 3), 255, dtype=np.uint8)
                        file_name = file_name or f"img_{global_index}.jpg"

                    # 生成可视化
                    try:
                        stacked_img, g, g_text = viz_rs_scene_graph(
                            uni=uni,
                            image_rgb=img_rgb,
                            file_name=os.path.basename(file_name) if file_name else f"img_{global_index}.jpg",
                            obj_cats=obj_cats,
                            rel_cats=rel_cats,
                            resize=viz_cfg.resize,
                            n_rels=viz_cfg.n_rels,
                            draw_edges_on_image=viz_cfg.draw_edges_on_image,
                            return_graph=viz_cfg.save_graphviz,
                        )
                    except Exception as e:
                        # 如果可视化也失败，至少保存原图+错误文字
                        logger.warning(f"[viz] viz_rs_scene_graph failed at loader {ld_idx} batch {bidx} idx {i}: {e}")
                        stacked_img = img_rgb.copy()
                        cv2.putText(stacked_img, "VIZ FAILED", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
                        g, g_text = None, None

                    stem = Path(file_name).stem if file_name else f"img_{global_index}"
                    out_img_path = out_dir / f"{stem}_rs_scene_graph.jpg"
                    cv2.imwrite(str(out_img_path), cv2.cvtColor(stacked_img, cv2.COLOR_RGB2BGR))

                    if viz_cfg.save_graphviz and (g is not None) and (graphviz is not None):
                        out_g = out_dir / f"{stem}_rs_graph"
                        g.render(filename=str(out_g), format="png", cleanup=True)
                        if g_text:
                            with open(out_dir / f"{stem}_rs_graph.txt", "w", encoding="utf-8") as f:
                                f.write(g_text)

                    global_index += 1
                    if viz_cfg.max_images is not None and global_index >= viz_cfg.max_images:
                        if hasattr(logger, "info"):
                            logger.info(f"[viz] reach MAX_IMAGES={viz_cfg.max_images}, stop exporting.")
                        model.train(was_training)
                        return

    model.train(was_training)

