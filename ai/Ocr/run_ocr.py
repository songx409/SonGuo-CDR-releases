"""松果 CDR 插件 · 本地 OCR 引擎（完全离线）

算法是 PaddleOCR PP-OCRv5 的 ONNX 推理链（文字检测 DB + 方向分类 + 文字识别 CTC），
但只依赖 numpy / onnxruntime / Pillow 三个包 —— 插件里已经带了（见
ai/BackgroundRemoval/python）。刻意不用 OpenCV / pyclipper / shapely：
它们体积大（cv2 就 126MB），而且没有 Python 3.14 的轮子。

用法:
    python run_ocr.py --image <输入图> --output <结果 json> [--precision 1] [--cls 1]

输出 JSON（UTF-8）:
    {"width": 宽, "height": 高,
     "lines": [{"text": "文字", "score": 0.98, "box": [x1, y1, x2, y2]}, ...]}

box 是原文像素坐标下的轴对齐外接矩形，阅读顺序为从上到下、从左到右。
"""

import argparse
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
# 复用插件里已有的 python 依赖，避免重复打包 numpy / onnxruntime / Pillow。
_SHARED = os.path.normpath(os.path.join(ROOT, os.pardir, "BackgroundRemoval", "python"))
if os.path.isdir(_SHARED):
    sys.path.insert(0, _SHARED)

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(ROOT))
from inference import Session, configure

# ---- 与 PaddleOCR 对齐的固定参数 ------------------------------------------
# 检测输入长边上限。PaddleOCR 的默认值是 960，那是给"整幅照片里几行大字"准备的；
# 我们的输入是文档导出的图（一页几十行小字），按 960 缩下去字高会掉到几个像素，
# DB 只能挑出最大的那几块 —— 实测一页 30 行的稿子只出 5 行。这里按"文字要看得见"
# 来定：长边放宽到 2560，再用总像素上限兜住耗时与内存（放大后仍受 DET_MAX_PIXELS 约束）。
DET_LIMIT_SIDE_LEN = 2560.0
DET_MAX_PIXELS = 4000000.0      # 检测输入的像素数上限（约 4MP，解码后约 36MB）
DET_THRESH = 0.3                # 概率图二值化阈值
DET_BOX_THRESH = 0.45           # 候选框平均得分下限（0.6 会漏掉暗底金字这类低对比文字）
DET_UNCLIP_RATIO = 1.5          # 框外扩比例（DB unclip）
DET_MIN_SIZE = 3                # 框最短边下限
DET_MAX_CANDIDATES = 1000
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
REC_HEIGHT = 48
REC_WIDTH = 320
REC_BATCH = 6
DROP_SCORE = 0.5                # 识别置信度低于此值丢弃
CLS_HEIGHT = 48
CLS_WIDTH = 192
CLS_THRESH = 0.9


# ==========================================================================
# 基础图像工具
# ==========================================================================

def load_bgr(path, font_sample=False):
    """读图为 BGR uint8（PaddleOCR 全程用 cv2 的 BGR 通道顺序）。"""
    image = Image.open(path)
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        flat = Image.new("RGB", rgba.size, (255, 255, 255))
        alpha = rgba.getchannel("A")
        flat.paste(rgba, (0, 0), mask=alpha)
        # 透明底的白字合成到白纸会消失。普通识别仅在合成后整幅图都接近白色时
        # 改用透明度作墨迹；字体比对沿用原来的透明底处理。
        if font_sample or min(low for low, _ in flat.getextrema()) >= 224:
            mask = np.asarray(alpha)
            border = np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1]))
            if np.mean(border < 32) > 0.5 and np.mean(mask < 32) > 0.25:
                flat = alpha.point(lambda value: 255 - value).convert("RGB")
        image = flat
    else:
        image = image.convert("RGB")
    array = np.asarray(image, dtype=np.uint8)
    return np.ascontiguousarray(array[:, :, ::-1])


def resize_bgr(image, width, height):
    """双线性缩放（对齐 cv2.resize 默认的 INTER_LINEAR）。"""
    pil = Image.fromarray(image[:, :, ::-1])
    pil = pil.resize((int(width), int(height)), Image.BILINEAR)
    return np.ascontiguousarray(np.asarray(pil, dtype=np.uint8)[:, :, ::-1])


def normalize_chw(region):
    """HWC(BGR,uint8) -> CHW(float32)，ImageNet 均值方差归一化。"""
    data = region.astype(np.float32) * (1.0 / 255.0)
    data = (data - MEAN.reshape(1, 1, 3)) / STD.reshape(1, 1, 3)
    return np.ascontiguousarray(data.transpose(2, 0, 1))


# ==========================================================================
# 连通域（行程编码 + 并查集），替代 cv2.findContours
# ==========================================================================

def _runs_of_row(row):
    """返回该行上所有 True 区间的 [start, end) 列表。"""
    padded = np.concatenate(([0], row.view(np.int8), [0]))
    edges = np.flatnonzero(np.diff(padded))
    return list(zip(edges[0::2].tolist(), edges[1::2].tolist()))


def connected_components(mask):
    """把布尔掩码拆成连通域。

    返回 [(min_x, min_y, max_x, max_y, 外轮廓候选点 ndarray), ...]。
    用行程编码做并查集：每行的连续 True 段是一个「行程」，相邻两行有列重叠的
    行程归到同一个域。比逐像素遍历快得多，也不需要 OpenCV。
    """
    height = mask.shape[0]
    parent = []

    def find(node):
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    runs = []          # 全部行程: (y, x0, x1, label)
    previous = []      # 上一行的行程: (x0, x1, label)
    for y in range(height):
        current = []
        for x0, x1 in _runs_of_row(mask[y]):
            label = -1
            for p0, p1, plabel in previous:
                if x0 < p1 and p0 < x1:          # 列区间有重叠 -> 同一域
                    if label == -1:
                        label = find(plabel)
                    else:
                        union(label, plabel)
            if label == -1:
                label = len(parent)
                parent.append(label)
            current.append((x0, x1, find(label)))
        for x0, x1, label in current:
            runs.append((y, x0, x1, find(label)))
        previous = current

    groups = {}
    for y, x0, x1, label in runs:
        root = find(label)
        box = groups.get(root)
        if box is None:
            groups[root] = [x0, y, x1 - 1, y, [(x0, y), (x1 - 1, y)]]
        else:
            if x0 < box[0]:
                box[0] = x0
            if x1 - 1 > box[2]:
                box[2] = x1 - 1
            if y > box[3]:
                box[3] = y
            box[4].append((x0, y))
            box[4].append((x1 - 1, y))

    result = []
    for min_x, min_y, max_x, max_y, points in groups.values():
        result.append((min_x, min_y, max_x, max_y,
                       np.asarray(points, dtype=np.float64)))
    return result


# ==========================================================================
# 几何：凸包 + 最小外接矩形（替代 cv2.minAreaRect）
# ==========================================================================

def convex_hull(points):
    unique = sorted(set(map(tuple, points.tolist())))
    if len(unique) <= 2:
        return np.asarray(unique, dtype=np.float64)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def min_area_rect(hull):
    """旋转卡壳求最小面积外接矩形，返回 4 个角点（顺序未定）。"""
    count = len(hull)
    if count == 0:
        return None
    if count == 1:
        return np.repeat(hull, 4, axis=0)
    if count == 2:
        return np.asarray([hull[0], hull[1], hull[1], hull[0]], dtype=np.float64)

    best = None
    for index in range(count):
        x0, y0 = hull[index]
        x1, y1 = hull[(index + 1) % count]
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if length < 1e-9:
            continue
        ux, uy = dx / length, dy / length
        vx, vy = -uy, ux
        pu = hull[:, 0] * ux + hull[:, 1] * uy
        pv = hull[:, 0] * vx + hull[:, 1] * vy
        u0, u1 = pu.min(), pu.max()
        v0, v1 = pv.min(), pv.max()
        area = (u1 - u0) * (v1 - v0)
        if best is None or area < best[0]:
            best = (area, ux, uy, vx, vy, u0, u1, v0, v1)

    _, ux, uy, vx, vy, u0, u1, v0, v1 = best
    corners = []
    for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1)):
        corners.append((u * ux + v * vx, u * uy + v * vy))
    return np.asarray(corners, dtype=np.float64)


def order_box(points):
    """按左上、右上、右下、左下排序（对齐 PaddleOCR get_mini_boxes）。"""
    pts = sorted(points.tolist(), key=lambda p: p[0])
    left_top, left_bottom = (pts[0], pts[1]) if pts[1][1] > pts[0][1] else (pts[1], pts[0])
    right_top, right_bottom = (pts[2], pts[3]) if pts[3][1] > pts[2][1] else (pts[3], pts[2])
    return np.asarray([left_top, right_top, right_bottom, left_bottom], dtype=np.float64)


def polygon_area(points):
    total = 0.0
    count = len(points)
    for index in range(count):
        x0, y0 = points[index]
        x1, y1 = points[(index + 1) % count]
        total += x0 * y1 - x1 * y0
    return abs(total) * 0.5


def polygon_perimeter(points):
    total = 0.0
    count = len(points)
    for index in range(count):
        x0, y0 = points[index]
        x1, y1 = points[(index + 1) % count]
        total += math.hypot(x1 - x0, y1 - y0)
    return total


def polygon_mean_score(prob, points):
    """多边形内概率均值（对齐 box_score_fast，用掩码求均值）。"""
    height, width = prob.shape
    x0 = int(max(0, min(width - 1, math.floor(points[:, 0].min()))))
    x1 = int(max(0, min(width - 1, math.ceil(points[:, 0].max()))))
    y0 = int(max(0, min(height - 1, math.floor(points[:, 1].min()))))
    y1 = int(max(0, min(height - 1, math.ceil(points[:, 1].max()))))
    if x1 < x0 or y1 < y0:
        return 0.0
    grid_y, grid_x = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    grid_x = grid_x.astype(np.float64)
    grid_y = grid_y.astype(np.float64)
    inside = np.zeros(grid_x.shape, dtype=bool)
    count = len(points)
    j = count - 1
    for i in range(count):
        xi, yi = points[i]
        xj, yj = points[j]
        if yi != yj:
            cond = ((yi > grid_y) != (yj > grid_y)) & \
                   (grid_x < (xj - xi) * (grid_y - yi) / (yj - yi) + xi)
            inside ^= cond
        j = i
    if not inside.any():
        return 0.0
    return float(prob[y0:y1 + 1, x0:x1 + 1][inside].mean())


# ==========================================================================
# 透视裁剪（替代 cv2.getPerspectiveTransform + warpPerspective）
# ==========================================================================

def perspective_coefficients(source, target):
    """求把 target 四点映射到 source 四点的透视系数（PIL 的 output->input 约定）。"""
    matrix = []
    vector = []
    for (tx, ty), (sx, sy) in zip(target, source):
        matrix.append([tx, ty, 1, 0, 0, 0, -tx * sx, -ty * sx])
        vector.append(sx)
        matrix.append([0, 0, 0, tx, ty, 1, -tx * sy, -ty * sy])
        vector.append(sy)
    solution = np.linalg.solve(np.asarray(matrix, dtype=np.float64),
                               np.asarray(vector, dtype=np.float64))
    return tuple(float(v) for v in solution)


def crop_quad(source_image, box):
    """把四边形容器里的文字区域摆正成矩形（对齐 get_rotate_crop_image）。

    source_image 必须是**整幅图**的 PIL Image（RGB）。这里刻意不在函数内部做
    bgr->rgb 转换：之前每个文本框都转一遍整图，12MP 的图配上几十个框时，
    光这一步就要 10 秒，是整条流水线最贵的地方。
    """
    width = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3])))
    height = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
    if width < 2 or height < 2:
        return None
    target = np.asarray([[0, 0], [width, 0], [width, height], [0, height]],
                        dtype=np.float64)
    coefficients = perspective_coefficients(box, target)
    warped = source_image.transform((width, height), Image.PERSPECTIVE, coefficients,
                                    resample=Image.BILINEAR)
    return np.ascontiguousarray(np.asarray(warped, dtype=np.uint8)[:, :, ::-1])


# ==========================================================================
# 文字检测
# ==========================================================================

class TextDetector(object):
    def __init__(self, model_path, limit_side_len=DET_LIMIT_SIDE_LEN,
                 max_pixels=DET_MAX_PIXELS):
        self.session = Session(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.limit_side_len = float(limit_side_len)
        self.max_pixels = float(max_pixels)

    def _preprocess(self, bgr):
        src_h, src_w = bgr.shape[:2]
        longest = max(src_h, src_w)
        ratio = self.limit_side_len / longest if longest > self.limit_side_len else 1.0
        # 总像素预算：长边达标但面积过大时继续缩，避免 CPU 上等太久。
        if self.max_pixels > 0 and src_h * src_w * ratio * ratio > self.max_pixels:
            ratio = math.sqrt(self.max_pixels / float(src_h * src_w))
        ratio = min(ratio, 1.0)
        resize_h = max(int(round(int(src_h * ratio) / 32.0) * 32), 32)
        resize_w = max(int(round(int(src_w * ratio) / 32.0) * 32), 32)
        scaled = resize_bgr(bgr, resize_w, resize_h)
        tensor = normalize_chw(scaled)[np.newaxis, :, :, :]
        return tensor, (resize_h / float(src_h), resize_w / float(src_w))

    def __call__(self, bgr):
        src_h, src_w = bgr.shape[:2]
        tensor, (ratio_h, ratio_w) = self._preprocess(bgr)
        outputs = self.session.run(None, {self.input_name: tensor})
        prob = np.asarray(outputs[0])[0, 0, :, :]
        mask = prob > DET_THRESH
        height, width = prob.shape

        boxes = []
        for min_x, min_y, max_x, max_y, points in connected_components(mask):
            if len(boxes) >= DET_MAX_CANDIDATES:
                break
            hull = convex_hull(points)
            if len(hull) < 3:
                continue
            rect = min_area_rect(hull)
            if rect is None:
                continue
            quad = order_box(rect)

            side = min(np.linalg.norm(quad[0] - quad[1]), np.linalg.norm(quad[0] - quad[3]))
            if side < DET_MIN_SIZE:
                continue
            if polygon_mean_score(prob, quad) < DET_BOX_THRESH:
                continue

            # unclip：DB 的标准做法，distance = 面积 * 比例 / 周长。
            # 矩形沿各边法向外扩 distance，等价于宽高各加 2*distance。
            distance = polygon_area(quad) * DET_UNCLIP_RATIO / max(polygon_perimeter(quad), 1e-6)
            center = quad.mean(axis=0)
            half_u = np.linalg.norm(quad[0] - quad[1]) / 2.0 + distance
            half_v = np.linalg.norm(quad[0] - quad[3]) / 2.0 + distance
            if min(half_u, half_v) * 2 < DET_MIN_SIZE + 2:
                continue
            unit_u = (quad[1] - quad[0]) / max(np.linalg.norm(quad[1] - quad[0]), 1e-6)
            unit_v = (quad[3] - quad[0]) / max(np.linalg.norm(quad[3] - quad[0]), 1e-6)
            expanded = np.asarray([
                center - unit_u * half_u - unit_v * half_v,
                center + unit_u * half_u - unit_v * half_v,
                center + unit_u * half_u + unit_v * half_v,
                center - unit_u * half_u + unit_v * half_v,
            ], dtype=np.float64)

            expanded[:, 0] = np.clip(np.round(expanded[:, 0] / width * src_w), 0, src_w)
            expanded[:, 1] = np.clip(np.round(expanded[:, 1] / height * src_h), 0, src_h)
            boxes.append(expanded)

        return boxes


# ==========================================================================
# 方向分类（0° / 180°）
# ==========================================================================

class TextClassifier(object):
    def __init__(self, model_path):
        self.session = Session(model_path)
        self.input_name = self.session.get_inputs()[0].name

    def _normalize(self, bgr):
        height, width = bgr.shape[:2]
        ratio = width / float(height)
        resized_w = CLS_WIDTH if math.ceil(CLS_HEIGHT * ratio) > CLS_WIDTH \
            else int(math.ceil(CLS_HEIGHT * ratio))
        resized = resize_bgr(bgr, resized_w, CLS_HEIGHT).astype(np.float32)
        resized = resized.transpose(2, 0, 1) / 255.0
        resized -= 0.5
        resized /= 0.5
        padded = np.zeros((3, CLS_HEIGHT, CLS_WIDTH), dtype=np.float32)
        padded[:, :, 0:resized_w] = resized
        return padded

    def __call__(self, images):
        results = []
        for bgr in images:
            tensor = self._normalize(bgr)[np.newaxis, :, :, :]
            prob = np.asarray(self.session.run(None, {self.input_name: tensor})[0])[0]
            index = int(np.argmax(prob))
            score = float(prob[index])
            if index == 1 and score > CLS_THRESH:
                bgr = np.ascontiguousarray(bgr[::-1, :, :])
            results.append(bgr)
        return results


# ==========================================================================
# 文字识别（CTC）
# ==========================================================================

class TextRecognizer(object):
    def __init__(self, model_path, dict_path):
        self.session = Session(model_path)
        self.input_name = self.session.get_inputs()[0].name
        with open(dict_path, "rb") as handle:
            lines = handle.readlines()
        characters = [line.decode("utf-8").strip("\r\n") for line in lines]
        characters.append(" ")            # use_space_char
        self.characters = ["blank"] + characters

    def _normalize(self, bgr, max_wh_ratio):
        limit = int(REC_HEIGHT * max_wh_ratio)
        height, width = bgr.shape[:2]
        ratio = width / float(height)
        resized_w = limit if math.ceil(REC_HEIGHT * ratio) > limit \
            else int(math.ceil(REC_HEIGHT * ratio))
        resized_w = max(1, min(resized_w, limit))
        resized = resize_bgr(bgr, resized_w, REC_HEIGHT).astype(np.float32)
        resized = resized.transpose(2, 0, 1) / 255.0
        resized -= 0.5
        resized /= 0.5
        padded = np.zeros((3, REC_HEIGHT, limit), dtype=np.float32)
        padded[:, :, 0:resized_w] = resized
        return padded

    def _decode(self, indices, probabilities):
        selection = np.ones(len(indices), dtype=bool)
        selection[1:] = indices[1:] != indices[:-1]
        selection &= indices != 0
        picked = indices[selection]
        text = "".join(self.characters[int(i)] for i in picked)
        if len(picked) == 0:
            return text, 0.0
        return text, float(probabilities[selection].mean())

    def __call__(self, images):
        results = [("", 0.0)] * len(images)
        for start in range(0, len(images), REC_BATCH):
            chunk = images[start:start + REC_BATCH]
            ratios = [image.shape[1] / float(image.shape[0]) for image in chunk]
            max_wh_ratio = max(REC_WIDTH / float(REC_HEIGHT), max(ratios) if ratios else 0.0)
            batch = np.concatenate([
                self._normalize(image, max_wh_ratio)[np.newaxis, :, :, :]
                for image in chunk
            ])
            outputs = self.session.run(None, {self.input_name: np.ascontiguousarray(batch)})
            probabilities = np.asarray(outputs[0])
            indices = probabilities.argmax(axis=2)
            scores = probabilities.max(axis=2)
            for offset in range(len(chunk)):
                results[start + offset] = self._decode(indices[offset], scores[offset])
        return results


# ==========================================================================
# 主流程
# ==========================================================================

def sort_boxes(boxes):
    """从上到下、从左到右（对齐 PaddleOCR sorted_boxes）。"""
    ordered = sorted(boxes, key=lambda b: (b[0][1], b[0][0]))
    for i in range(len(ordered) - 1):
        for j in range(i, -1, -1):
            if abs(ordered[j + 1][0][1] - ordered[j][0][1]) < 10 and \
                    ordered[j + 1][0][0] < ordered[j][0][0]:
                ordered[j], ordered[j + 1] = ordered[j + 1], ordered[j]
            else:
                break
    return ordered


# ---- 分块识别（大图小字漏检的解法）------------------------------------------
# 检测输入的长边会被缩到 DET_LIMIT_SIDE_LEN、总像素受 DET_MAX_PIXELS 约束。
# 图越大，字在图里占得越小，缩完之后有效字高就越低：
#
#   实测（tools/probe_ocr_small_text.py）：
#     1240x1754 字高 20px → 不缩，       有效 20.0px → 20/20 全识别
#     2480x3508 字高 12px → 缩到 0.68，  有效  8.1px → 20/20
#     4000x5600 字高 12px → 缩到 0.42，  有效  5.1px → 18/20 开始漏
#     6000x8000 字高 12px → 缩到 0.29，  有效  3.5px →  1/20 几乎全漏
#
# 单纯放宽预算（--det-max-pixels 0）救不回来：6000x8000 全尺寸跑 DB 很慢，
# 而且 12px 字在那种尺寸下仍然漏。正确做法是**分块**：把图切成若干块，每块
# 单独缩放到"字够大"的尺寸再检测，最后把框平移回整图坐标。
#
# 只在图片**确实会被缩小**时才分块；本来就不缩的小图走原来的整图路径，
# 结果与改动前逐字节一致（verify_local_ocr.py 守着这一点）。
TILE_TRIGGER_PIXELS = 4000000.0   # 超过这个像素数才考虑分块
TILE_TARGET_PIXELS = 1500000.0    # 每块缩放到约 1.5MP，字高约放大 1.6 倍
TILE_OVERLAP = 0.06               # 块间重叠（占块边长比例），避免把一行字切断
TILE_MAX = 64                     # 分块数上限，防止极端图把耗时拉爆


def plan_tiles(width, height):
    """把 (width, height) 切成若干块，返回 [(x0, y0, x1, y1), ...]。

    目标是让每块**缩小后**的有效字高尽量接近"不缩小"时的水平：每块的像素数
    压到 TILE_TARGET_PIXELS 左右，块数按需增加。图不大时返回空列表表示不分块。
    """
    if width * height <= TILE_TRIGGER_PIXELS:
        return []

    # 需要切几块：总面积 / 每块目标面积，开方得到每边的份数。
    scale = math.sqrt((width * float(height)) / TILE_TARGET_PIXELS)
    cols = max(1, int(math.ceil(math.sqrt(scale * width / float(height)))))
    rows = max(1, int(math.ceil(scale / cols)))
    while cols * rows > TILE_MAX and (cols > 1 or rows > 1):
        if cols >= rows and cols > 1:
            cols -= 1
        elif rows > 1:
            rows -= 1
        else:
            break

    tiles = []
    step_x = width / float(cols)
    step_y = height / float(rows)
    pad_x = int(step_x * TILE_OVERLAP)
    pad_y = int(step_y * TILE_OVERLAP)
    for row in range(rows):
        for col in range(cols):
            x0 = max(0, int(col * step_x) - pad_x)
            y0 = max(0, int(row * step_y) - pad_y)
            x1 = min(width, int((col + 1) * step_x) + pad_x)
            y1 = min(height, int((row + 1) * step_y) + pad_y)
            if x1 - x0 >= 8 and y1 - y0 >= 8:
                tiles.append((x0, y0, x1, y1))
    return tiles


def _clip_box(box, tile, width, height):
    """把分块坐标下的框平移回整图坐标，并夹在整图范围内。"""
    x0, y0 = tile[0], tile[1]
    shifted = box.copy()
    shifted[:, 0] = np.clip(shifted[:, 0] + x0, 0, width)
    shifted[:, 1] = np.clip(shifted[:, 1] + y0, 0, height)
    return shifted


def _dedupe_boxes(boxes, overlap_ratio=0.75):
    """去掉重叠块边界上的重复检测结果（同一行被两块各检出一次）。

    判定：两个框的轴对齐矩形高度重叠（IoU 或"交集占较小框面积"够大）。
    保留面积较大的那个（通常是完整行），丢掉碎片。
    """
    if len(boxes) < 2:
        return boxes

    extents = []
    for box in boxes:
        x0, y0, x1, y1 = _extent(box)
        extents.append((x0, y0, x1, y1))

    order = sorted(range(len(boxes)), key=lambda i: -(extents[i][2] - extents[i][0]) * (extents[i][3] - extents[i][1]))
    kept = []
    for i in order:
        ax0, ay0, ax1, ay1 = extents[i]
        area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
        duplicate = False
        for j in kept:
            bx0, by0, bx1, by1 = extents[j]
            inter_w = max(0.0, min(ax1, bx1) - max(ax0, bx0))
            inter_h = max(0.0, min(ay1, by1) - max(ay0, by0))
            inter = inter_w * inter_h
            if inter <= 0:
                continue
            area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
            smaller = min(area_a, area_b)
            if smaller > 0 and inter / smaller >= overlap_ratio:
                duplicate = True
                break
        if not duplicate:
            kept.append(i)
    return [boxes[i] for i in sorted(kept)]


def detect_boxes(detector, bgr, tile_mode=True):
    """检测整图里的文字框（整图坐标）。

    小图直接整图检测；大图分块检测再平移合并，避免"整图缩小导致小字消失"。
    """
    height, width = bgr.shape[:2]
    tiles = plan_tiles(width, height) if tile_mode else []
    if not tiles:
        return detector(bgr), 1

    boxes = []
    for tile in tiles:
        x0, y0, x1, y1 = tile
        patch = bgr[y0:y1, x0:x1]
        for box in detector(patch):
            boxes.append(_clip_box(box, tile, width, height))
    return _dedupe_boxes(boxes), len(tiles)



# DB 检测出来的框并不总是一条完整行：行内的空格、标点、字距稍大一点，概率图就会断开，
# 于是"一句话"被切成 3~5 个框（实测一页 7 行文字被切成 17 个框）。后果有两个：
#   1) 识别时每块单独喂给 CTC，上下文变短，专有名词/中英混排更容易错；
#   2) 重建文本时一行文字被拆成好几个文本框，位置还会互相叠压。
# 判据只有两条：纵向重叠够多（同一个视觉行）+ 横向间距不远（中间只是空格而不是分栏）。
# 间距上限取"框高的 1 倍"——文档里分栏的行间距/栏间沟通常有 1.5 行高以上，
# 因此不会把左右两栏或表格两列误并到一起。
MERGE_GAP_RATIO = 1.0        # 横向间距 <= 较矮那个框的高 × 该比例 -> 并
MERGE_OVERLAP_RATIO = 0.5    # 纵向重叠 >= 较矮那个框的高 × 该比例 -> 同一行
# 竖排文本的框是高瘦的。这类框**不能**参与"同一行"合并：竖排的几列彼此纵向
# 重叠极多、横向只隔一个字距，按横排规则会被整块并成一张大图，识别直接归零
# （喜帖、对联、请柬这类竖排稿实测就是这样"一条都认不出来"）。
VERTICAL_BOX_RATIO = 1.3     # 高 / 宽 超过该比例即视为竖排块


def _extent(box):
    xs = box[:, 0]
    ys = box[:, 1]
    return (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))


# ---- 同一视觉行的合并 -------------------------------------------------------
def _merge_pass(items, gap_ratio, overlap_ratio):
    """一趟贪心合并（items 是 [x0, y0, x1, y1]）。"""
    groups = []
    for item in items:
        target = None
        best_gap = None
        for group in groups:
            top = max(group[1], item[1])
            bottom = min(group[3], item[3])
            overlap = bottom - top
            if overlap <= 0:
                continue
            shorter = min(group[3] - group[1], item[3] - item[1])
            if shorter <= 0 or overlap / shorter < overlap_ratio:
                continue
            gap = max(group[0], item[0]) - min(group[2], item[2])
            if gap > gap_ratio * shorter:
                continue
            # 有多个候选时挑横向最近的那个（而不是"先建出来的那个"），
            # 否则一行里的碎块会因为处理顺序被并到相邻的行/栏上。
            if best_gap is None or gap < best_gap:
                best_gap = gap
                target = group
        if target is None:
            groups.append(list(item))
        else:
            target[0] = min(target[0], item[0])
            target[1] = min(target[1], item[1])
            target[2] = max(target[2], item[2])
            target[3] = max(target[3], item[3])
    return groups


def merge_same_line(boxes, gap_ratio=MERGE_GAP_RATIO, overlap_ratio=MERGE_OVERLAP_RATIO):
    """把属于同一条视觉行的多个框并成一个（返回轴对齐矩形的四角）。

    单趟贪心不够：一个碎块可能先跟"远的"左邻并到一起，等再跟紧挨着的那个比时
    中间已经隔了个并出来的大框。所以反复合并到不再变化（一趟没减少就直接停）。

    竖排（高瘦）的框原样保留、不参与合并，否则几列会被并成一整块。
    """
    items = []
    vertical = []
    for box in boxes:
        x0, y0, x1, y1 = _extent(box)
        if (y1 - y0) >= (x1 - x0) * VERTICAL_BOX_RATIO:
            vertical.append([x0, y0, x1, y1])
        else:
            items.append([x0, y0, x1, y1])
    items.sort(key=lambda item: (item[1], item[0]))

    for _ in range(8):
        groups = _merge_pass(items, gap_ratio, overlap_ratio)
        if len(groups) == len(items):
            break
        items = groups

    merged = []
    for x0, y0, x1, y1 in items + vertical:
        merged.append(np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64))
    return merged


def meaningful_count(text):
    """字母 / 数字 / 汉字数量；标点不算有效文字。"""
    return sum(1 for char in text if char.isalnum())


def normalize_middle_dot(text):
    # 不同缩放下模型会在中、日文间隔号之间跳动。只统一汉字之间的点，
    # 保留含假名的日文、外文和项目符号。
    if "・" not in text or re.search(r"[\u3041-\u309f\u30a1-\u30fa\uff66-\uff9f]", text):
        return text
    return re.sub(r"(?<=[\u4e00-\u9fff])・(?=[\u4e00-\u9fff])", "·", text)


def recover_single_line(bgr, lines, recognizer, drop_score):
    """紧裁的横排标题可能只检出几个高分碎片。用原始像素重读，补回漏字和行内标点。"""
    height, width = bgr.shape[:2]
    if width < 3 * height or width * height > DET_MAX_PIXELS:
        return lines

    # 只处理纯色底的一条墨迹带。用通道色差找墨迹，兼容浅色字和深色底。
    border = np.concatenate((bgr[0], bgr[-1], bgr[:, 0], bgr[:, -1]))
    background = np.median(border, axis=0).astype(np.int16)
    if np.mean(np.max(np.abs(border - background), axis=1) > 24) > 0.2:
        return lines
    ink = np.max(np.abs(bgr - background), axis=2) > 24
    rows = _runs_of_row(ink.any(axis=1))
    if len(rows) != 1:
        return lines
    top, bottom = rows[0]
    columns = _runs_of_row(ink.any(axis=0))
    left, right = columns[0][0], columns[-1][1]
    ink_height = bottom - top
    # 只看真实空白：漏检的字和间隔号都仍有墨迹，分栏之间则有整段空白。
    if ink_height < 8 or not 3 * ink_height <= right - left <= 48 * ink_height:
        return lines
    if any(b[0] - a[1] > 0.75 * ink_height for a, b in zip(columns, columns[1:])):
        return lines

    # 高清图上的笔画可能被单独误读成低分字符，位置也会偏离行中心。
    # 只用可信的文字框核验行方向、长度和阅读顺序。
    reliable = max(drop_score, 0.85)
    parts = [line for line in lines if line["score"] >= reliable and meaningful_count(line["text"])]
    middle = (top + bottom) / 2
    for part in parts:
        x0, y0, x1, y1 = part["box"]
        if len(parts) == 1 and x1 - x0 >= 0.8 * (right - left):
            return lines
        if not y0 <= middle <= y1 or y1 - y0 >= (x1 - x0) * VERTICAL_BOX_RATIO:
            return lines

    text, score = recognizer([bgr[top:bottom, left:right]])[0]
    # 高清导出的浅色字有时只检出间隔号。没有可靠片段可以比对时，
    # 要求更高置信度和至少两个有效字符，防止把边线或图形当作一行文字。
    if not parts:
        reliable = max(reliable, 0.93)
    minimum = sum(meaningful_count(p["text"]) for p in parts) if parts else 2
    if score < reliable or meaningful_count(text) < minimum:
        return lines
    # 碎片原来按从上到下输出，重读后必须按水平位置依次保留高置信文字。
    compact = "".join(normalize_middle_dot(text).split())
    offset = 0
    for part in sorted(parts, key=lambda item: item["box"][0]):
        fragment = "".join(normalize_middle_dot(part["text"]).split())
        start = compact.find(fragment, offset)
        if start < 0:
            return lines
        offset = start + len(fragment)
    return [{"text": text.strip(), "score": round(score, 4), "box": [left, top, right, bottom]}]


def main():
    parser = argparse.ArgumentParser(description="SonGuo local OCR")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--models", default=os.path.join(ROOT, "models"))
    parser.add_argument("--precision", type=int, default=0,
                        help="1 = 使用 server 高精度模型（若存在）")
    parser.add_argument("--cls", type=int, default=1, help="1 = 启用方向分类")
    parser.add_argument("--drop-score", type=float, default=DROP_SCORE)
    parser.add_argument("--det-limit", type=float, default=DET_LIMIT_SIDE_LEN,
                        help="检测输入的长边上限（越大越能保住小字，代价是更慢）")
    parser.add_argument("--det-max-pixels", type=float, default=DET_MAX_PIXELS,
                        help="检测输入的像素数上限，0 表示不限制")
    parser.add_argument("--merge-lines", type=int, default=1,
                        help="1 = 把检测框里属于同一视觉行的碎块合并成一条（默认）")
    parser.add_argument("--tiles", type=int, default=1,
                        help="1 = 大图分块检测（默认，解决大图小字漏检）；0 = 整图检测")
    parser.add_argument("--whole-fallback", type=int, default=0,
                        help="1 = 检测只剩标点/空结果时，把整图作为一行重新识别")
    args = parser.parse_args()

    suffix = "server" if args.precision else "mobile"
    det_path = os.path.join(args.models, "PP-OCRv5_det_%s_infer.onnx" % suffix)
    rec_path = os.path.join(args.models, "PP-OCRv5_rec_%s_infer.onnx" % suffix)
    if not os.path.isfile(det_path) or not os.path.isfile(rec_path):
        suffix = "mobile"
        det_path = os.path.join(args.models, "PP-OCRv5_det_mobile_infer.onnx")
        rec_path = os.path.join(args.models, "PP-OCRv5_rec_mobile_infer.onnx")
    if args.precision and suffix != "server":
        sys.stderr.write("高精度（server）模型未安装，已回落到 mobile 模型。\n")
    dict_path = os.path.join(args.models, "ppocrv5_dict.txt")
    cls_path = os.path.join(args.models, "ch_PP-OCRv4_cls_infer.onnx")
    for path in (det_path, rec_path, dict_path):
        if not os.path.isfile(path):
            raise FileNotFoundError("缺少 OCR 模型文件: %s" % path)

    bgr = load_bgr(args.image, font_sample=bool(args.whole_fallback))
    height, width = bgr.shape[:2]

    # Small pages and mobile models finish faster without DirectML startup.
    configure(suffix == 'server' and width * height >= 3000000, min_vram=3800)
    detector = TextDetector(det_path)
    raw_boxes, tile_count = detect_boxes(detector, bgr, tile_mode=bool(args.tiles))
    if args.merge_lines:
        boxes = sort_boxes(merge_same_line(raw_boxes))
        # 单行保留合并，避免把一个标题拆成几个单字。多行海报上的并排标题、
        # 小字标注常用不同字体，字体比对需要各自原始的位置和方向。
        if args.whole_fallback and len(raw_boxes) > len(boxes):
            heights = sorted((np.ptp(box[:, 1]) for box in raw_boxes), reverse=True)
            if len(boxes) > 1 or len(raw_boxes) >= 4 or (len(heights) > 1 and heights[0] > 3 * heights[1]):
                boxes = sort_boxes(raw_boxes)
    else:
        boxes = sort_boxes(raw_boxes)
    if tile_count > 1:
        sys.stdout.write("tiles %d, det %d -> %d\n" % (tile_count, len(raw_boxes), len(boxes)))
    else:
        sys.stdout.write("det %d -> %d\n" % (len(raw_boxes), len(boxes)))

    crops = []
    keep = []
    source_image = Image.fromarray(bgr[:, :, ::-1])
    for box in boxes:
        crop = crop_quad(source_image, box)
        if crop is None or crop.size == 0:
            continue
        crop_h, crop_w = crop.shape[:2]
        # 竖排文本：CTC 识别模型只认横排，竖着一整列直接喂进去会输出空串（置信度 0）。
        # 逆时针转 90° 让"最上面的字"落到最左边，读出来就是正常语序。
        # 实测「門堂上歷代祖先」竖列原样 0.000、转后 0.935；「鞠躬」0.752 → 0.910。
        if crop_h >= crop_w * VERTICAL_BOX_RATIO:
            crop = np.ascontiguousarray(np.rot90(crop, 1))
        crops.append(crop)
        keep.append(box)

    if args.cls and crops and os.path.isfile(cls_path):
        crops = TextClassifier(cls_path)(crops)

    recognizer = TextRecognizer(rec_path, dict_path)
    recognized = recognizer(crops) if crops else []

    lines = []
    for box, (text, score) in zip(keep, recognized):
        text = text.strip()
        if not text or score < args.drop_score:
            continue
        lines.append({
            "text": text,
            "score": round(score, 4),
            "box": [int(round(box[:, 0].min())), int(round(box[:, 1].min())),
                    int(round(box[:, 0].max())), int(round(box[:, 1].max()))],
        })

    # 字体识别里常遇到「整选区只有两个大字」。字贴着导出图边缘、字号又特别大时，
    # DB 可能只把某个笔画当成逗号，真正的字反而漏掉。实测「掀开」mobile 检测只
    # 返回 [,]，而同一模型直接识别整行可得到 [掀开]（0.999）。
    # 仅在原结果没有有效文字、或总共只有一个字母/汉字时启用，避免把多行海报
    # 误合成一行。整行结果必须比原结果多出有效文字，否则保留原检测。
    if args.whole_fallback:
        old_count = sum(meaningful_count(line["text"]) for line in lines)
        if old_count <= 1:
            whole_result = recognizer([bgr])[0] if bgr.size else ("", 0.0)
            whole_text, whole_score = whole_result
            whole_text = whole_text.strip()
            if meaningful_count(whole_text) > old_count and whole_score >= args.drop_score:
                sys.stdout.write("whole fallback: %s (%.4f)\n" % (whole_text, whole_score))
                lines = [{
                    "text": whole_text,
                    "score": round(whole_score, 4),
                    "box": [0, 0, width, height],
                }]
    elif args.merge_lines:
        lines = recover_single_line(bgr, lines, recognizer, args.drop_score)

    for line in lines:
        line["text"] = normalize_middle_dot(line["text"])
    payload = {"width": width, "height": height, "lines": lines}
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
    sys.stdout.write("ok %d\n" % len(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
