#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import json
import os
import cv2
import numpy as np

# 无 GUI 环境也能工作
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import colorsys
import shutil
import subprocess

try:
    import torch
except Exception:
    torch = None

# graphviz 可选
try:
    import graphviz  # type: ignore
except Exception:
    graphviz = None

if TYPE_CHECKING:
    from graphviz import Digraph as GraphvizDigraph
else:
    GraphvizDigraph = object


def _prepare_dot_path_and_probe(verbose: bool = True) -> bool:
    """若设置了 GRAPHVIZ_DOT，把其所在目录加入 PATH；探测 dot -V。"""
    dot_env = os.environ.get("GRAPHVIZ_DOT", "")
    if dot_env:
        dot_path = str(Path(dot_env).expanduser().resolve())
        dot_dir = str(Path(dot_path).parent)
        os.environ["PATH"] = dot_dir + os.pathsep + os.environ.get("PATH", "")
    found = shutil.which("dot")
    if verbose:
        print("[graphviz] GRAPHVIZ_DOT =", dot_env or "<unset>")
        print("[graphviz] PATH head    =", os.environ.get("PATH", "").split(os.pathsep)[0])
        print("[graphviz] which dot    =", found or "<not found>")
    if not found:
        return False
    try:
        out = subprocess.check_output([found, "-V"], stderr=subprocess.STDOUT).decode().strip()
        if verbose:
            print("[graphviz] dot -V      =", out)
        return True
    except Exception as e:
        if verbose:
            print("[graphviz] dot probe failed:", repr(e))
        return False


# ========== 轻量绘图容器（替代 VisImage） ==========
class _Canvas:
    def __init__(self, image_rgb: np.ndarray):
        h, w = image_rgb.shape[:2]
        self.fig, self.ax = plt.subplots(1, 1, figsize=(w / 100.0, h / 100.0), dpi=100)
        self.ax.imshow(image_rgb)
        self.ax.set_axis_off()
        self.fig.set_tight_layout(True)
        self.fig.canvas.draw()

    def get(self) -> np.ndarray:
        self.fig.canvas.draw()
        w, h = self.fig.canvas.get_width_height()
        buf = np.frombuffer(self.fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)
        plt.close(self.fig)
        return buf


# ========== 颜色/文本 ==========
def _colors01(n: int) -> List[Tuple[float, float, float]]:
    cols = []
    for i in range(max(n, 1)):
        h = i / max(n, 1)
        s, v = 0.9, 0.9
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        cols.append((r, g, b))  # 0~1
    return cols

def _text_color(c01: Tuple[float, float, float]) -> Tuple[float, float, float]:
    c = np.maximum(np.array(c01) * 0.7, 0.2)
    c[np.argmax(c)] = max(0.8, np.max(c))
    return tuple(c.tolist())

def _draw_text(can: _Canvas, txt: str, x: float, y: float,
               color=(0, 0, 0), size=10, pad=5, box="black") -> float:
    t = can.ax.text(
        x, y, txt, size=size,
        bbox={"facecolor": box, "alpha": 0.8, "pad": pad, "edgecolor": "none"},
        va="top", ha="left", color=color, zorder=10
    )
    can.fig.canvas.draw()
    ex = t.get_bbox_patch().get_extents()
    return ex.width


# ========== OBB（le90） ==========
def obb_le90_to_poly(obb: np.ndarray) -> np.ndarray:
    # obb: [xc, yc, w, h, theta_rad]
    xc, yc, w, h, th = obb.astype(np.float32)
    pts = np.array([[-w / 2, -h / 2],
                    [ w / 2, -h / 2],
                    [ w / 2,  h / 2],
                    [-w / 2,  h / 2]], dtype=np.float32)
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]], dtype=np.float32)
    return (pts @ R.T) + np.array([xc, yc], dtype=np.float32)

def _draw_obb(ax, obb: np.ndarray, color01: Tuple[float, float, float],
              label: Optional[str], score: Optional[float],
              scale_xy=(1.0, 1.0), lw=2.0):
    poly = obb_le90_to_poly(obb)
    poly[:, 0] *= scale_xy[0]
    poly[:, 1] *= scale_xy[1]
    ax.add_patch(plt.Polygon(poly, fill=False, edgecolor=color01, linewidth=lw, alpha=0.9))
    if label is not None:
        t = f"{label}" if score is None else f"{label} {score:.2f}"
        j = np.argmin(poly[:, 1]); x0, y0 = poly[j, 0], poly[j, 1]
        ax.text(x0, y0 - 3, t, fontsize=8, color="white",
                bbox=dict(facecolor=color01, alpha=0.7, edgecolor="none", pad=1),
                va="bottom", ha="left")


# ========== JSON 词表加载（1-based -> 0-based 列表） ==========
def load_taxonomy(json_path: str) -> Tuple[List[str], List[str]]:
    with open(json_path, "r", encoding="utf-8") as f:
        d = json.load(f)
    # 对象
    idx2lab = d.get("idx_to_label", {})
    if idx2lab:
        obj_max = max(int(k) for k in idx2lab.keys())
        obj_cats = [idx2lab[str(i)] for i in range(1, obj_max + 1)]
    else:
        lab2idx = d.get("label_to_idx", {})
        if not lab2idx:
            raise ValueError("JSON missing idx_to_label/label_to_idx")
        obj_cats = [None] * len(lab2idx)  # type: ignore
        for name, idx in lab2idx.items():
            obj_cats[idx - 1] = name  # type: ignore

    # 关系
    idx2pred = d.get("idx_to_predicate", {})
    if idx2pred:
        rel_max = max(int(k) for k in idx2pred.keys())
        rel_cats = [idx2pred[str(i)] for i in range(1, rel_max + 1)]
    else:
        pred2idx = d.get("predicate_to_idx", {})
        if not pred2idx:
            raise ValueError("JSON missing idx_to_predicate/predicate_to_idx")
        rel_cats = [None] * len(pred2idx)  # type: ignore
        for name, idx in pred2idx.items():
            rel_cats[idx - 1] = name  # type: ignore

    return obj_cats, rel_cats


# ========== all_results[i] -> data 字典 ==========
def _to_np(x):
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def _maybe_to_zero_based(ids: np.ndarray, num_classes: int) -> np.ndarray:
    """如果标签是 1-based，转为 0-based；否则原样返回。"""
    if ids.size == 0:
        return ids
    ids = ids.astype(np.int64)
    mn, mx = int(ids.min()), int(ids.max())
    if mn >= 1 and mx <= num_classes and (0 not in ids):
        return ids - 1
    return ids

def results_to_obb_data(
    result,                       # all_results[i]
    file_name: str,
    H: int, W: int,
    obj_cats: List[str],
    rel_cats: List[str],
    det_score_thr: float = 0.0,
    rel_score_thr: Optional[float] = None
) -> Dict[str, Any]:
    rb = _to_np(result.bbox)  # (N,5)
    lbl = _to_np(result.extra_fields["pred_labels"])   # (N,)
    scr = _to_np(result.extra_fields["pred_scores"])   # (N,)

    pair = _to_np(result.extra_fields.get("rel_pair_idxs", None))        # (M,2) or None
    rlab = _to_np(result.extra_fields.get("pred_rel_labels", None))      # (M,) or None
    rscr = _to_np(result.extra_fields.get("pred_rel_scores", None))      # (M,C) or None

    # 标签统一 0-based
    lbl = _maybe_to_zero_based(lbl, len(obj_cats))
    if rlab is not None and rlab.size > 0:
        rlab = _maybe_to_zero_based(rlab, len(rel_cats))

    # 过滤低分框
    keep = scr >= float(det_score_thr)
    rb, lbl, scr = rb[keep], lbl[keep], scr[keep]

    # 关系索引重映射（idx_map 大小应为原 N）
    if pair is not None and rlab is not None and len(pair) == len(rlab):
        idx_map = np.full(keep.shape[0], -1, dtype=int)  # 原 N = len(keep)
        idx_map[keep] = np.arange(keep.sum())
        s_new = idx_map[pair[:, 0]]
        o_new = idx_map[pair[:, 1]]
        v = (s_new >= 0) & (o_new >= 0)
        pair, rlab = pair[v], rlab[v]
        if rscr is not None:
            rscr = rscr[v]

    # 关系分数过滤（基于 rscr 的最大值）
    if (rel_score_thr is not None) and (rscr is not None):
        vmax = rscr.max(axis=1)
        v = vmax >= float(rel_score_thr)
        pair, rlab = pair[v], rlab[v]
        rscr = rscr[v]

    annos = [{"rbbox": rb[i].tolist(), "category_id": int(lbl[i]), "score": float(scr[i])}
             for i in range(len(rb))]
    relations: List[List[int]] = []
    rel_scores: List[float] = []  # 与 relations 对齐的每条关系的分数(最大谓词得分)
    if pair is not None and rlab is not None:
        for idx, ((s, o), r) in enumerate(zip(pair, rlab)):
            relations.append([int(s), int(o), int(r)])
            if rscr is not None:
                rel_scores.append(float(rscr[idx].max()))

    return {
        "file_name": file_name,
        "height": H, "width": W,
        "annotations": annos,
        "relations": relations,
        "rel_scores": rel_scores  # 可能为空列表
    }


# ========== 可视化（主图 + 可选 Graphviz） ==========
def viz_obb_scene_graph(
    data: Dict[str, Any],
    data_dir: Path,
    obj_cats: List[str],
    rel_cats: List[str],
    resize: Optional[Tuple[int, int]] = None,   # (W,H)
    draw_edges_on_image: bool = True,
    return_graph: bool = False,
    # 新增的可选参数（默认更清爽）
    score_thr: Optional[float] = 0.50,
    edge_topk: Optional[int] = 150,
    per_subject_k: Optional[int] = 50,
    unique_pair: bool = True,
    label_topk: int = 25
) -> Tuple[np.ndarray, Optional[GraphvizDigraph], Optional[str]]:
    img_path = data_dir / data["file_name"]
    img_bgr = cv2.imread(str(img_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Image not found: {img_path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    H0, W0 = img_rgb.shape[:2]

    ann = data.get("annotations", [])
    rels = data.get("relations", [])
    rel_scores = data.get("rel_scores", None)  # 可能为空列表或 None

    # 打包为索引+分数，统一排序/筛选
    edges = list(range(len(rels)))

    def score_of(i: int) -> float:
        if rel_scores and i < len(rel_scores):
            return float(rel_scores[i])
        return 1.0  # 没分数时统一当 1.0

    # 1) unique_pair：每对(s,o)只保留最高分
    if unique_pair and len(edges) > 0:
        best: Dict[Tuple[int, int], Tuple[int, float]] = {}
        for i in edges:
            s, o, _ = rels[i]
            sc = score_of(i)
            if (s, o) not in best or sc > best[(s, o)][1]:
                best[(s, o)] = (i, sc)
        edges = [i for i, _ in best.values()]

    # 2) score_thr：分数阈值
    if score_thr is not None:
        edges = [i for i in edges if score_of(i) >= float(score_thr)]

    # 3) per_subject_k：每个 subject 最多保留 K 条
    if per_subject_k is not None and per_subject_k > 0:
        by_s: Dict[int, List[int]] = {}
        for i in sorted(edges, key=lambda x: score_of(x), reverse=True):
            s = rels[i][0]
            by_s.setdefault(s, [])
            if len(by_s[s]) < per_subject_k:
                by_s[s].append(i)
        edges = [i for lst in by_s.values() for i in lst]

    # 4) edge_topk：全局Top-K
    if edge_topk is not None and edge_topk > 0 and len(edges) > edge_topk:
        edges = sorted(edges, key=lambda x: score_of(x), reverse=True)[:edge_topk]

    # 排序，便于一致的绘制与选择 label_topk
    edges = sorted(edges, key=lambda x: score_of(x), reverse=True)

    rb = np.array([a["rbbox"] for a in ann], dtype=np.float32) if len(ann) > 0 else np.zeros((0, 5), np.float32)
    cats = [int(a["category_id"]) for a in ann]
    scs  = [float(a.get("score", 0.0)) for a in ann]

    sx = sy = 1.0
    if resize:
        tgtW, tgtH = resize
        img_rgb = cv2.resize(img_rgb, (tgtW, tgtH))
        sx, sy = tgtW / W0, tgtH / H0

    can = _Canvas(img_rgb.copy())
    cols = _colors01(max(1, len(rb)))

    # 画 OBB（标签包含实例号，便于一一对应）
    for i in range(len(rb)):
        cid = cats[i]
        base = obj_cats[cid] if 0 <= cid < len(obj_cats) else f"Cat_{cid}"
        name = f"{base} #{i}"
        _draw_obb(can.ax, rb[i], cols[i % len(cols)], label=name, score=scs[i], scale_xy=(sx, sy), lw=2.0)

    # 画边+谓词（按筛选后的 edges）
    if draw_edges_on_image and len(edges) > 0 and len(rb) > 0:
        for rank, i in enumerate(edges):
            si, oi, rid = rels[i]
            if si >= len(rb) or oi >= len(rb):
                continue
            sx0, sy0, _, _, _ = rb[si]
            ox0, oy0, _, _, _ = rb[oi]
            sx1, sy1, ox1, oy1 = sx0 * sx, sy0 * sy, ox0 * sx, oy0 * sy

            rel = rel_cats[rid] if 0 <= rid < len(rel_cats) else f"Rel_{rid}"
            sc = score_of(i)
            # 边样式：高分更粗更深，低分更细更淡
            lw = 1.8 if rank < label_topk else 0.9
            alpha = 0.9 if rank < label_topk else 0.35
            can.ax.plot([sx1, ox1], [sy1, oy1], color="yellow", linewidth=lw, alpha=alpha)

            # 只给前 label_topk 条加标签
            if rank < label_topk:
                mx, my = (sx1 + ox1) / 2.0, (sy1 + oy1) / 2.0
                lbl = f"{rel} {sc:.2f}" if rel_scores else rel
                can.ax.text(mx, my, lbl, fontsize=8, color="black",
                            bbox=dict(facecolor="yellow", alpha=0.7, edgecolor="none", pad=1),
                            va="center", ha="center")

    img_out = can.get()

    # 可选 Graphviz（固定节点位置，减少混乱；节点标签带实例号）
    g, g_txt = None, ""
    if return_graph and (graphviz is not None):
        g = graphviz.Digraph(engine="neato")
        g.graph_attr.update({
            "dpi": "72",           # 1 px ~ 1 pt，便于直接用像素坐标
            "overlap": "false",
            "splines": "true",
            "concentrate": "true",
            "outputorder": "edgesfirst",
        })
        g.attr("node", style="filled", shape="box", fontsize="12")
        g.attr("edge", fontsize="11", penwidth="1.2")

        def _obb_center(obb):
            xc, yc, _, _, _ = obb
            return xc * sx, yc * sy

        H_canvas = img_rgb.shape[0]

        # 放置对象节点到 OBB 中心（翻转 y 坐标系），节点标签含实例号
        for i, cid in enumerate(cats):
            base = obj_cats[cid] if 0 <= cid < len(obj_cats) else f"Cat_{cid}"
            nm = f"{i}: {base}"
            x, y = _obb_center(rb[i])
            y_gv = H_canvas - y
            g.node(f"obj_{i}", nm, color="orange", pos=f"{x:.2f},{y_gv:.2f}!", pin="true")

        # 边上直接标注谓词（使用筛选后的 edges 集合）
        for i in edges:
            si, oi, rid = rels[i]
            if si >= len(cats) or oi >= len(cats):
                continue
            rname = rel_cats[rid] if 0 <= rid < len(rel_cats) else f"Rel_{rid}"
            g.edge(f"obj_{si}", f"obj_{oi}", label=rname, color="gray20")
            sname = obj_cats[cats[si]] if 0 <= cats[si] < len(obj_cats) else f"Cat_{cats[si]}"
            oname = obj_cats[cats[oi]] if 0 <= cats[oi] < len(obj_cats) else f"Cat_{cats[oi]}"
            g_txt += f"({si} {sname} -> {rname} -> {oi} {oname})\n"

    return img_out, g, g_txt


# ========== 可视化（主图 + 下方文本列表） ==========
def viz_obb_scene_graph_alt(
    data: Dict[str, Any],
    data_dir: Path,
    obj_cats: List[str],
    rel_cats: List[str],
    resize: Optional[Tuple[int, int]] = None,
    n_rels: Optional[int] = None
) -> np.ndarray:
    # 主图（不连线）
    img, _, _ = viz_obb_scene_graph(
        data=data, data_dir=data_dir, obj_cats=obj_cats, rel_cats=rel_cats,
        resize=resize, draw_edges_on_image=False, return_graph=False
    )

    ann = data.get("annotations", [])
    rels = list(data.get("relations", []))
    if n_rels is not None:
        rels = rels[:n_rels]

    # 带实例号的标签，便于一一对应
    labels: List[str] = []
    for i, a in enumerate(ann):
        cid = int(a["category_id"])
        base = obj_cats[cid] if 0 <= cid < len(obj_cats) else f"Cat_{cid}"
        labels.append(f"{base} #{i}")

    cols = _colors01(max(1, len(ann)))
    text_cols = [_text_color(c) for c in cols]

    # 文本画布
    top_pad, bottom_pad, left_pad = 20, 20, 20
    text_size, text_pad, row_pad = 10, 5, 10
    text_h = text_size + 2 * text_pad
    n = len(rels)
    Htxt = max(top_pad + bottom_pad + n * (text_h + row_pad) - (row_pad if n > 0 else 0), 60)
    Wtxt = img.shape[1]

    can = _Canvas(np.full((Htxt, Wtxt, 3), 255, dtype=np.uint8))
    x, y = left_pad, top_pad
    for i, (si, oi, rid) in enumerate(rels):
        if si >= len(labels) or oi >= len(labels):
            continue
        s_label, o_label = labels[si], labels[oi]
        r_label = rel_cats[rid] if 0 <= rid < len(rel_cats) else f"Rel_{rid}"

        w = _draw_text(can, f"{i+1}.", x, y, size=text_size, pad=text_pad, box="white"); x += w
        w = _draw_text(can, s_label, x, y, color=text_cols[si % len(text_cols)], size=text_size, pad=text_pad); x += w
        w = _draw_text(can, r_label,  x, y, size=text_size, pad=text_pad, box="gainsboro"); x += w
        w = _draw_text(can, o_label, x, y, color=text_cols[oi % len(text_cols)], size=text_size, pad=text_pad); x += w

        x, y = left_pad, y + text_h + row_pad

    txt_img = can.get()
    return np.vstack([img, txt_img])


# ========== 一次性导出一批 all_results（评估结束时调用） ==========
def export_from_all_results(
    all_results: List[Any],
    img_infos,
    out_dir: str,
    taxonomy_json: str,
    det_score_thr: float = 0.0,
    rel_score_thr: Optional[float] = None,
    draw_edges_on_image: bool = True,
    n_rels: Optional[int] = None,
    resize: Optional[Tuple[int, int]] = None,
    save_graphviz: bool = False
):
    obj_cats, rel_cats = load_taxonomy(taxonomy_json)
    outp = Path(out_dir); outp.mkdir(parents=True, exist_ok=True)

    def get_info(i: int):
        # list/tuple
        if isinstance(img_infos, (list, tuple)):
            return img_infos[i]
        # dict: 尝试 i 或 str(i)
        if isinstance(img_infos, dict):
            if i in img_infos:
                return img_infos[i]
            if str(i) in img_infos:
                return img_infos[str(i)]
            # 单个 dict（仅一张图）
            if all(k in img_infos for k in ("height","width")):
                return img_infos
        raise KeyError(f"img_infos: cannot fetch info for index {i}. "
                       f"Type={type(img_infos)}; expected list/tuple or dict with key {i}/'{i}' or single-info dict.")

    for i, res in enumerate(all_results):
        info = get_info(i)
        file_path = info.get("filename") or info.get("file_name")
        H, W = int(info["height"]), int(info["width"])

        # data dict（自动处理 1-based/0-based 标签）
        data = results_to_obb_data(
            result=res,
            file_name=os.path.basename(file_path) if file_path else f"img_{i}.jpg",
            H=H, W=W,
            obj_cats=obj_cats,
            rel_cats=rel_cats,
            det_score_thr=det_score_thr,
            rel_score_thr=rel_score_thr
        )

        # data_dir：优先图片目录；否则当前目录
        data_dir = Path(file_path).parent if file_path and os.path.isfile(file_path) else Path('.')

        # 主图 + 下方三元组文本列表（不连线）
        combined = viz_obb_scene_graph_alt(
            data=data, data_dir=data_dir, obj_cats=obj_cats, rel_cats=rel_cats,
            resize=resize, n_rels=n_rels
        )
        out_img = outp / f"{Path(data['file_name']).stem}_rs_scene_graph.jpg"
        cv2.imwrite(str(out_img), cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))

        # 可选：主图上连线并标注谓词（带边图）
        if draw_edges_on_image:
            img_edges, g, gtext = viz_obb_scene_graph(
                data=data, data_dir=data_dir, obj_cats=obj_cats, rel_cats=rel_cats,
                resize=resize, draw_edges_on_image=True, return_graph=save_graphviz,
                # 去噪设置；可按需调整
                score_thr=0.30, unique_pair=True, per_subject_k=3, edge_topk=80, label_topk=25
            )
            out_edges = outp / f"{Path(data['file_name']).stem}_rs_scene_graph_edges.jpg"
            cv2.imwrite(str(out_edges), cv2.cvtColor(img_edges, cv2.COLOR_RGB2BGR))

            # Graphviz 输出：优先 SVG（清晰），再 PNG（可选）
            if save_graphviz and (g is not None) and (graphviz is not None):
                if _prepare_dot_path_and_probe(verbose=True):
                    base = str(outp / f"{Path(data['file_name']).stem}_rs_graph")
                    g.render(filename=base, format="svg", cleanup=True)
                    g.graph_attr["dpi"] = "300"
                    g.render(filename=base, format="png", cleanup=True)
                    if gtext:
                        (outp / f"{Path(data['file_name']).stem}_rs_graph.txt").write_text(gtext, encoding="utf-8")
                else:
                    # 降级：写 .dot 与 .txt，后处理时可用 dot 命令渲染
                    (outp / f"{Path(data['file_name']).stem}_rs_graph.dot").write_text(g.source, encoding="utf-8")
                    if gtext:
                        (outp / f"{Path(data['file_name']).stem}_rs_graph.txt").write_text(gtext, encoding="utf-8")
