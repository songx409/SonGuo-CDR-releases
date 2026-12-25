"""Offline background-removal entry point."""

import argparse
from collections import deque
import json
import os
import io
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "python"))

import numpy as np
sys.path.insert(0, os.path.dirname(ROOT))
from inference import Session, configure
from PIL import Image, ImageFilter, ImageOps


# 归一化后的选项默认值。批处理 JSON 与命令行都映射到这套下划线键名。
OPTION_DEFAULTS = {
    "transparent_threshold": 0.0,
    "opaque_threshold": 1.0,
    "edge_offset": 0,
    "feather": 0.0,
    "crop_edges": 0,
    "remove_border_white": 1,
    "remove_target_color": 1,
    "target_color": "#ffffff",
    "color_tolerance": 0.18,
}

# 进度行前缀。调用方按行读 stdout，认这个前缀的行才是给它的结构化进度，
# 其它输出（报错、第三方库的提示）一律忽略。
PROGRESS_PREFIX = "#SONGUO#"


def normalize_options(raw):
    """按默认值补全并夹到合法区间，返回统一的 dict。"""
    merged = dict(OPTION_DEFAULTS)
    if raw:
        for key in OPTION_DEFAULTS:
            value = raw.get(key)
            if value is not None:
                merged[key] = value
    transparent = min(max(float(merged["transparent_threshold"]), 0.0), 0.99)
    merged["transparent_threshold"] = transparent
    merged["opaque_threshold"] = min(
        max(float(merged["opaque_threshold"]), transparent + 1e-4), 1.0)
    merged["edge_offset"] = max(-10, min(10, int(merged["edge_offset"])))
    merged["feather"] = min(max(float(merged["feather"]), 0.0), 10.0)
    merged["crop_edges"] = 1 if merged["crop_edges"] else 0
    merged["remove_border_white"] = 1 if merged["remove_border_white"] else 0
    merged["remove_target_color"] = 1 if merged["remove_target_color"] else 0
    merged["target_color"] = str(merged["target_color"] or "#ffffff")
    merged["color_tolerance"] = float(merged["color_tolerance"])
    return merged


def emit(payload):
    """往 stdout 打一行结构化进度（带前缀，flush 到调用方）。"""
    sys.stdout.write(PROGRESS_PREFIX + json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def build_session(model_path):
    """加载一次模型，批处理时所有图片共用这一个会话。

    这一步是整条链路里最慢的（214MB 的 birefnet 权重要几秒到十几秒）。
    单张模式下每张图都要起一次进程，所以 50 张就是 50 次模型加载（实测单张
    17 秒、第二次仍要 18 秒，几乎全是加载开销）；批处理把它摊到 N 张上。
    """
    return Session(model_path)


def process_one(session, input_path, output_path, meta_path, options):
    """处理一张图：写出去背景的 PNG，并按需写出元数据。返回元数据 dict。"""
    image = ImageOps.exif_transpose(Image.open(input_path)).convert("RGB")
    resized = image.resize((1024, 1024), Image.Resampling.LANCZOS)
    pixels = np.asarray(resized).astype(np.float32)
    pixels /= 255.0
    mean = np.array((0.485, 0.456, 0.406), dtype=np.float32)
    std = np.array((0.229, 0.224, 0.225), dtype=np.float32)
    pixels = (pixels - mean) / std
    pixels = np.transpose(pixels, (2, 0, 1))[None, :, :, :]

    prediction = session.run(None, {session.get_inputs()[0].name: pixels})[0][0, 0]
    prediction = 1.0 / (1.0 + np.exp(-prediction))
    prediction = (prediction - prediction.min()) / max(float(prediction.max() - prediction.min()), 1e-6)
    transparent_threshold = options["transparent_threshold"]
    opaque_threshold = options["opaque_threshold"]
    prediction = np.clip(
        (prediction - transparent_threshold) / (opaque_threshold - transparent_threshold),
        0.0,
        1.0,
    )
    alpha = Image.fromarray((prediction * 255).astype("uint8"), mode="L")
    alpha = alpha.resize(image.size, Image.Resampling.LANCZOS)

    if options["remove_border_white"]:
        alpha = remove_connected_light_background(image, alpha)

    if options["remove_target_color"]:
        alpha = remove_target_color(image, alpha, options["target_color"], options["color_tolerance"])

    edge_offset = options["edge_offset"]
    if edge_offset:
        filter_size = abs(edge_offset) * 2 + 1
        alpha = alpha.filter(
            ImageFilter.MaxFilter(filter_size)
            if edge_offset > 0
            else ImageFilter.MinFilter(filter_size)
        )

    feather = options["feather"]
    if feather > 0:
        alpha = alpha.filter(ImageFilter.GaussianBlur(radius=feather))
    image.putalpha(alpha)
    source_size = image.size
    crop_box = None
    if options["crop_edges"]:
        # 只裁掉完全透明的外边距（保留羽化软边与所有主体），同时记下裁切框，
        # 让调用方能把结果按比例摆回原来的位置、而不是硬拉伸到原包围盒。
        bounds = image.getchannel("A").getbbox()
        if bounds is None:
            raise ValueError("没有可裁切的主体：抠图结果完全透明。")
        crop_box = [int(bounds[0]), int(bounds[1]),
                    int(bounds[2] - bounds[0]), int(bounds[3] - bounds[1])]
        image = image.crop(bounds)
    image.save(output_path, "PNG")

    payload = {
        "input": [int(source_size[0]), int(source_size[1])],
        "crop": crop_box,                      # [x, y, w, h]，相对输入图，未裁切时为 null
        "output": [int(image.size[0]), int(image.size[1])],
    }
    if meta_path:
        with io.open(meta_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload))
    return payload


def run_batch(session, batch_path):
    """批处理：一次加载模型，按顺序处理 jobs 里的每一张，逐张报进度。

    单张失败**不打断整批**——把错误写进那一行的进度里，继续下一张。
    """
    with io.open(batch_path, encoding="utf-8") as handle:
        request = json.load(handle)
    options = normalize_options(request.get("options"))
    jobs = request.get("jobs") or []
    for index in range(len(jobs)):
        job = jobs[index]
        try:
            meta = process_one(session, job["input"], job["output"], job.get("meta", ""), options)
            emit({"index": index, "ok": True, "output": job["output"], "meta": meta})
        except Exception as exc:                       # 单张失败继续，不让整批挂掉
            emit({"index": index, "ok": False,
                  "error": "%s: %s" % (type(exc).__name__, exc)})
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="")
    parser.add_argument("--output", default="")
    parser.add_argument("--transparent-threshold", type=float, default=0.0)
    parser.add_argument("--opaque-threshold", type=float, default=1.0)
    parser.add_argument("--edge-offset", type=int, default=0)
    parser.add_argument("--feather", type=float, default=0.0)
    parser.add_argument("--crop-edges", type=int, choices=(0, 1), default=0)
    parser.add_argument("--remove-border-white", type=int, choices=(0, 1), default=1)
    parser.add_argument("--remove-target-color", type=int, choices=(0, 1), default=1)
    parser.add_argument("--target-color", default="#ffffff")
    parser.add_argument("--color-tolerance", type=float, default=0.18)
    # 结果元数据（输入尺寸 + 裁切框），供调用方把结果精确摆回原位置。
    parser.add_argument("--meta", default="")
    # 批处理：一个 JSON 文件，内含 options 与 jobs（每项 input/output/meta）。
    parser.add_argument("--batch", default="")
    args = parser.parse_args()

    model_dir = os.path.join(ROOT, "models")
    os.environ["U2NET_HOME"] = model_dir

    model_path = os.path.join(model_dir, "birefnet-general-lite.onnx")
    if not os.path.isfile(model_path):
        raise FileNotFoundError("Offline background-removal engine file is missing.")

    # BiRefNet graph compilation exhausted a 6 GB card. Amortize it across batches.
    configure(bool(args.batch), min_vram=11000)
    session = build_session(model_path)

    if args.batch:
        return run_batch(session, args.batch)

    if not args.input or not args.output:
        raise SystemExit("需要 --input/--output，或 --batch <jobs.json>。")
    options = normalize_options({
        "transparent_threshold": args.transparent_threshold,
        "opaque_threshold": args.opaque_threshold,
        "edge_offset": args.edge_offset,
        "feather": args.feather,
        "crop_edges": args.crop_edges,
        "remove_border_white": args.remove_border_white,
        "remove_target_color": args.remove_target_color,
        "target_color": args.target_color,
        "color_tolerance": args.color_tolerance,
    })
    process_one(session, args.input, args.output, args.meta, options)
    return 0


def crop_transparent_edges(image):
    """Crop only fully transparent margins, keeping soft edges and all subjects."""
    bounds = image.getchannel("A").getbbox()
    if bounds is None:
        raise ValueError("没有可裁切的主体：抠图结果完全透明。")
    return image.crop(bounds)


def remove_connected_light_background(image, alpha):
    """Remove only pale, low-chroma pixels connected to the image boundary.

    Enclosed white artwork is preserved because the flood fill cannot cross the
    surrounding colored shape. A soft strength removes antialiased white halos.
    """
    rgb = np.asarray(image, dtype=np.uint8)
    height, width = rgb.shape[:2]
    if height == 0 or width == 0:
        return alpha

    minimum = rgb.min(axis=2).astype(np.int16)
    maximum = rgb.max(axis=2).astype(np.int16)
    chroma = maximum - minimum
    traversable = (minimum >= 178) & (chroma <= 92)

    border_values = np.concatenate((
        rgb[0, :, :].reshape(-1, 3),
        rgb[-1, :, :].reshape(-1, 3),
        rgb[:, 0, :].reshape(-1, 3),
        rgb[:, -1, :].reshape(-1, 3),
    ), axis=0)
    pale_border_ratio = float(np.mean((border_values.min(axis=1) >= 225) & ((border_values.max(axis=1) - border_values.min(axis=1)) <= 38)))
    if pale_border_ratio < 0.35:
        return alpha

    connected = np.zeros((height, width), dtype=np.uint8)
    queue = deque()

    def add_seed(y, x):
        if connected[y, x] == 0 and traversable[y, x]:
            connected[y, x] = 1
            queue.append((y, x))

    for x in range(width):
        add_seed(0, x)
        add_seed(height - 1, x)
    for y in range(height):
        add_seed(y, 0)
        add_seed(y, width - 1)

    while queue:
        y, x = queue.popleft()
        if y > 0:
            add_seed(y - 1, x)
        if y + 1 < height:
            add_seed(y + 1, x)
        if x > 0:
            add_seed(y, x - 1)
        if x + 1 < width:
            add_seed(y, x + 1)

    light_strength = np.clip((minimum.astype(np.float32) - 178.0) / 67.0, 0.0, 1.0)
    neutral_strength = np.clip(1.0 - chroma.astype(np.float32) / 92.0, 0.0, 1.0)
    removal_strength = connected.astype(np.float32) * light_strength * neutral_strength
    current_alpha = np.asarray(alpha, dtype=np.float32)
    current_alpha *= 1.0 - removal_strength
    return Image.fromarray(np.clip(current_alpha, 0, 255).astype("uint8"), mode="L")


def remove_target_color(image, alpha, color_text, tolerance):
    """Make every pixel near the selected RGB color transparent.

    Unlike border-white removal, this intentionally affects enclosed regions.
    A narrow transition band keeps antialiased edges from becoming jagged.
    """
    value = str(color_text or "#ffffff").strip().lstrip("#")
    if len(value) == 3:
        value = "".join(character * 2 for character in value)
    try:
        target = np.array(tuple(int(value[index:index + 2], 16) for index in (0, 2, 4)), dtype=np.float32)
    except (TypeError, ValueError):
        target = np.array((255, 255, 255), dtype=np.float32)

    rgb = np.asarray(image, dtype=np.float32)
    distance = np.sqrt(np.sum((rgb - target) ** 2, axis=2))
    maximum_distance = float(np.sqrt(3.0 * 255.0 * 255.0))
    outer = min(max(float(tolerance), 0.01), 0.60) * maximum_distance
    inner = outer * 0.62
    keep_strength = np.clip((distance - inner) / max(outer - inner, 1e-6), 0.0, 1.0)
    current_alpha = np.asarray(alpha, dtype=np.float32) * keep_strength
    return Image.fromarray(np.clip(current_alpha, 0, 255).astype("uint8"), mode="L")


if __name__ == "__main__":
    sys.exit(main())
