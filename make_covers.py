#!/usr/bin/env python3
"""
自媒体多平台封面自动生成工具（跨平台：macOS / Windows / Linux，支持风格参考图自动取色）
一次生成 7 张多平台适配封面：
  01 抖音竖封面 (3:4, 1080x1440)
  02 抖音横封面 (4:3, 1440x1080)
  03 微信视频号竖封面 (3:4, 1080x1440, 底部额外安全区)
  04 微信视频号分享卡片 (6:7, 1080x1260, 聊天/朋友圈转发专用)
  05 小红书封面 (3:4, 1242x1656)
  06 哔哩哔哩封面 (16:9, 1920x1080)
  07 通用视频首帧 (9:16, 1080x1920)
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FONTS_DIR = os.path.join(BASE_DIR, "fonts")

ZH_FONT_CANDIDATES = [
    # 1. 仓库内置字体（优先，确保 macOS / Windows / Linux 100% 一致）
    (os.path.join(FONTS_DIR, "zh_bold.ttf"), 0),
    (os.path.join(FONTS_DIR, "zh_bold.otf"), 0),
    (os.path.join(FONTS_DIR, "zh_bold.ttc"), 0),
    # 2. macOS 系统粗黑体
    ("/System/Library/Fonts/Hiragino Sans GB.ttc", 2),
    ("/System/Library/Fonts/STHeiti Medium.ttc", 1),
    ("/System/Library/Fonts/PingFang.ttc", 0),
    # 3. Windows 系统粗黑体
    (r"C:\Windows\Fonts\msyhbd.ttc", 0),
    (r"C:\Windows\Fonts\simhei.ttf", 0),
    (r"C:\Windows\Fonts\msyh.ttc", 0),
    # 4. Linux 常见中文字体
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 0),
    ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 0),
]

EN_FONT_CANDIDATES = [
    # 1. 仓库内置手写英文字体
    (os.path.join(FONTS_DIR, "en_hand.ttf"), 0),
    (os.path.join(FONTS_DIR, "en_hand.otf"), 0),
    # 2. macOS 系统手写体
    ("/System/Library/Fonts/Supplemental/Bradley Hand Bold.ttf", 0),
    ("/System/Library/Fonts/Supplemental/ChalkboardSE.ttc", 0),
    # 3. Windows 系统手写/休闲体
    (r"C:\Windows\Fonts\segoeprb.ttf", 0),
    (r"C:\Windows\Fonts\comicbd.ttf", 0),
    # 4. Linux 常见手写/无衬线粗体
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf", 0),
]

DEFAULT_STYLE = {
    "title_fill": (126, 34, 28, 255),      # 深酒红主标题
    "title_stroke": (255, 255, 255, 255),  # 纯白粗描边
    "tag_fill": (255, 224, 82, 255),       # 明黄手写角标
    "tag_stroke": (92, 54, 14, 240),       # 暖棕细描边
    "pill_bg": (255, 244, 214, 245),       # 暖白副标胶囊底
    "pill_text": (95, 28, 22, 255),        # 深酒红副标字
    "bg_tint": (1.04, 1.01, 0.94),         # 背景微暖色调
    "border_color": (255, 255, 255, 255),  # 人像贴纸白边
}


def find_executable(name: str) -> str:
    """跨平台查找 ffmpeg / ffprobe 可执行文件。"""
    found = shutil.which(name)
    if found:
        return found
    extra_paths = [
        f"/opt/homebrew/bin/{name}",
        f"/usr/local/bin/{name}",
        rf"C:\ffmpeg\bin\{name}.exe",
    ]
    for p in extra_paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"未找到 {name}，请先安装 FFmpeg（macOS: brew install ffmpeg；Windows: winget install Gyan.FFmpeg）"
    )


def load_font_from_candidates(candidates: list[tuple[str, int]], size: int) -> ImageFont.FreeTypeFont:
    for path, idx in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size, index=idx)
            except Exception:
                try:
                    return ImageFont.truetype(path, size)
                except Exception:
                    continue
    return ImageFont.load_default()


def load_zh_font(size: int) -> ImageFont.FreeTypeFont:
    return load_font_from_candidates(ZH_FONT_CANDIDATES, size)


def load_en_font(size: int) -> ImageFont.FreeTypeFont:
    font = load_font_from_candidates(EN_FONT_CANDIDATES, size)
    if font is ImageFont.load_default():
        return load_zh_font(size)
    return font


def extract_style_from_reference(ref_path: str) -> dict:
    """从风格参考图中自动提取背景氛围色调、主标题强调色与角标亮色。"""
    style = dict(DEFAULT_STYLE)
    im = Image.open(ref_path).convert("RGB").resize((200, 200), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32)

    border_pixels = np.concatenate([
        arr[:20, :, :].reshape(-1, 3),
        arr[-20:, :, :].reshape(-1, 3),
        arr[:, :20, :].reshape(-1, 3),
        arr[:, -20:, :].reshape(-1, 3),
    ], axis=0)
    mean_bg = np.mean(border_pixels, axis=0)
    mean_gray = max(1.0, float(np.mean(mean_bg)))
    tint = np.clip(mean_bg / mean_gray, 0.88, 1.12)
    style["bg_tint"] = (float(tint[0]), float(tint[1]), float(tint[2]))

    pixels = arr.reshape(-1, 3)
    cmax = np.max(pixels, axis=1)
    cmin = np.min(pixels, axis=1)
    sat = (cmax - cmin) / np.maximum(cmax, 1.0)
    val = cmax / 255.0

    deep_mask = (sat > 0.35) & (val > 0.22) & (val < 0.72)
    if np.sum(deep_mask) > 40:
        deep_col = np.median(pixels[deep_mask], axis=0)
        style["title_fill"] = (int(deep_col[0]), int(deep_col[1]), int(deep_col[2]), 255)
        style["pill_text"] = (int(deep_col[0] * 0.85), int(deep_col[1] * 0.85), int(deep_col[2] * 0.85), 255)

    bright_mask = (sat > 0.35) & (val >= 0.72)
    if np.sum(bright_mask) > 40:
        bright_col = np.median(pixels[bright_mask], axis=0)
        style["tag_fill"] = (int(bright_col[0]), int(bright_col[1]), int(bright_col[2]), 255)
        style["pill_bg"] = (
            min(255, int(bright_col[0] * 0.25 + 195)),
            min(255, int(bright_col[1] * 0.25 + 195)),
            min(255, int(bright_col[2] * 0.25 + 190)),
            245,
        )

    return style


def get_video_duration(video_path: str, ffprobe_bin: str) -> float:
    cmd = [
        ffprobe_bin, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", video_path
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def extract_best_frame(
    video_path: str, work_dir: str, ffmpeg_bin: str, ffprobe_bin: str, force_time: float | None = None
) -> tuple[str, float]:
    """自动抽帧并筛选最佳无遮挡人像帧，或按指定时间点抽帧。"""
    if force_time is not None:
        out_jpg = os.path.join(work_dir, "selected_frame.jpg")
        subprocess.run(
            [ffmpeg_bin, "-y", "-v", "error", "-ss", str(force_time), "-i", video_path, "-frames:v", "1", "-q:v", "2", out_jpg],
            check=True
        )
        return out_jpg, force_time

    dur = get_video_duration(video_path, ffprobe_bin)
    start_t = min(0.5, dur * 0.05)
    end_t = max(start_t + 1.0, dur - 1.5)
    fps = 0.5
    pattern = os.path.join(work_dir, "cand_%03d.jpg")
    subprocess.run(
        [
            ffmpeg_bin, "-y", "-v", "error",
            "-ss", f"{start_t:.2f}", "-to", f"{end_t:.2f}",
            "-i", video_path, "-vf", f"fps={fps}", "-q:v", "2", pattern
        ],
        check=True
    )

    candidates = sorted(glob.glob(os.path.join(work_dir, "cand_*.jpg")))
    if not candidates:
        raise RuntimeError("未能从视频中抽取到候选帧")

    best_path = candidates[0]
    best_score = -1.0
    best_idx = 0

    for idx, fpath in enumerate(candidates):
        im = Image.open(fpath).convert("RGB")
        w, h = im.size
        roi = im.crop((int(w * 0.22), int(h * 0.22), int(w * 0.78), int(h * 0.66)))
        arr = np.asarray(roi, dtype=np.float32)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

        cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
        skin_mask = (cb >= 77) & (cb <= 127) & (cr >= 133) & (cr <= 173)

        mid_y = skin_mask.shape[0] // 2
        upper_skin = float(np.mean(skin_mask[:mid_y, :]))
        lower_skin = float(np.mean(skin_mask[mid_y:, :]))
        skin_ratio = float(np.mean(skin_mask))

        if upper_skin < 0.30 or lower_skin < 0.30 or skin_ratio < 0.38:
            continue

        gray = 0.299 * r + 0.587 * g + 0.114 * b
        lap = (
            -4 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1] + gray[2:, 1:-1]
            + gray[1:-1, :-2] + gray[1:-1, 2:]
        )
        sharpness = float(np.var(lap))
        if sharpness > 600.0:
            continue

        eye_band = gray[int(gray.shape[0] * 0.28):int(gray.shape[0] * 0.52), int(gray.shape[1] * 0.15):int(gray.shape[1] * 0.85)]
        eye_lap = (
            -4 * eye_band[1:-1, 1:-1]
            + eye_band[:-2, 1:-1] + eye_band[2:, 1:-1]
            + eye_band[1:-1, :-2] + eye_band[1:-1, 2:]
        )
        eye_sharp = float(np.var(eye_lap))
        eye_contrast = float(np.std(eye_band))

        score = skin_ratio * 120.0 + min(eye_sharp, 220.0) * 0.35 + eye_contrast * 1.1
        if score > best_score:
            best_score = score
            best_path = fpath
            best_idx = idx

    est_time = start_t + best_idx / fps
    return best_path, est_time


def make_warm_blurred_bg(src: Image.Image, target_w: int, target_h: int, style: dict) -> Image.Image:
    """生成柔和虚化、按参考图调色的全幅背景，彻底柔化原视频字幕与角标。"""
    sw, sh = src.size
    clean = src.crop((0, int(sh * 0.14), sw, int(sh * 0.70)))
    cw, ch = clean.size
    scale = max(target_w / cw, target_h / ch) * 1.08
    nw, nh = int(cw * scale), int(ch * scale)
    bg = clean.resize((nw, nh), Image.Resampling.LANCZOS)
    left = (nw - target_w) // 2
    top = (nh - target_h) // 2
    bg = bg.crop((left, top, left + target_w, top + target_h))

    bg = bg.filter(ImageFilter.GaussianBlur(radius=max(20, int(min(target_w, target_h) * 0.022))))
    bg = ImageEnhance.Brightness(bg).enhance(0.92)
    bg = ImageEnhance.Color(bg).enhance(1.12)

    arr = np.asarray(bg, dtype=np.float32)
    yy, xx = np.mgrid[0:target_h, 0:target_w]
    nx = (xx - target_w / 2.0) / (target_w / 2.0)
    ny = (yy - target_h / 2.0) / (target_h / 2.0)
    vignette = 1.0 - 0.24 * np.clip(nx * nx + ny * ny, 0.0, 1.4)
    tr, tg, tb = style["bg_tint"]
    arr[:, :, 0] = np.clip(arr[:, :, 0] * vignette * tr + 6, 0, 255)
    arr[:, :, 1] = np.clip(arr[:, :, 1] * vignette * tg + 3, 0, 255)
    arr[:, :, 2] = np.clip(arr[:, :, 2] * vignette * tb, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), mode="RGB").convert("RGBA")


def make_portrait_sticker(src: Image.Image, box_w: int, box_h: int, style: dict, border: int = 16, tilt: float = -1.5) -> Image.Image:
    """提取头肩清晰人像（自动裁去顶部水印与底部原字幕），制作白色描边贴纸卡片。"""
    sw, sh = src.size
    crop_top = int(sh * 0.132)
    crop_bot = int(sh * 0.715)
    crop_h = crop_bot - crop_top
    target_ratio = box_w / box_h
    crop_w = min(sw, int(crop_h * target_ratio))
    crop_left = (sw - crop_w) // 2
    portrait = src.crop((crop_left, crop_top, crop_left + crop_w, crop_bot))
    portrait = portrait.resize((box_w, box_h), Image.Resampling.LANCZOS)
    portrait = ImageEnhance.Contrast(portrait).enhance(1.06)
    portrait = ImageEnhance.Brightness(portrait).enhance(1.05)
    portrait = ImageEnhance.Sharpness(portrait).enhance(1.15)

    radius = int(min(box_w, box_h) * 0.14)
    inner_mask = Image.new("L", (box_w, box_h), 0)
    ImageDraw.Draw(inner_mask).rounded_rectangle([0, 0, box_w - 1, box_h - 1], radius=radius, fill=255)

    pad = border + 36
    card_w = box_w + pad * 2
    card_h = box_h + pad * 2
    card = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))

    shadow_layer = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    ImageDraw.Draw(shadow_layer).rounded_rectangle(
        [pad - border, pad - border + 10, pad + box_w + border, pad + box_h + border + 10],
        radius=radius + border,
        fill=(20, 15, 12, 115)
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(radius=18))
    card = Image.alpha_composite(card, shadow_layer)

    border_layer = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    ImageDraw.Draw(border_layer).rounded_rectangle(
        [pad - border, pad - border, pad + box_w + border, pad + box_h + border],
        radius=radius + border,
        fill=style["border_color"]
    )
    card = Image.alpha_composite(card, border_layer)

    portrait_rgba = portrait.convert("RGBA")
    portrait_rgba.putalpha(inner_mask)
    card.paste(portrait_rgba, (pad, pad), portrait_rgba)

    if abs(tilt) > 0.01:
        card = card.rotate(tilt, resample=Image.Resampling.BICUBIC, expand=True)
    return card


def draw_styled_text(
    canvas: Image.Image,
    text: str,
    center_xy: tuple[int, int],
    font: ImageFont.FreeTypeFont,
    fill_rgba: tuple[int, int, int, int],
    stroke_rgba: tuple[int, int, int, int],
    stroke_width: int,
    shadow_offset: tuple[int, int] = (0, 8),
    shadow_blur: int = 10,
) -> tuple[int, int, int, int]:
    """绘制带柔和阴影与粗描边的高对比度封面文字。"""
    w, h = canvas.size
    tmp = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(tmp)
    bbox = d.textbbox((0, 0), text, font=font, stroke_width=stroke_width)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = int(center_xy[0] - tw / 2 - bbox[0])
    y = int(center_xy[1] - th / 2 - bbox[1])

    sh_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh_layer)
    sd.text(
        (x + shadow_offset[0], y + shadow_offset[1]),
        text, font=font,
        fill=(25, 10, 8, 130),
        stroke_width=stroke_width,
        stroke_fill=(25, 10, 8, 130),
    )
    sh_layer = sh_layer.filter(ImageFilter.GaussianBlur(radius=shadow_blur))
    canvas.alpha_composite(sh_layer)

    tx_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    td = ImageDraw.Draw(tx_layer)
    td.text(
        (x, y), text, font=font,
        fill=fill_rgba,
        stroke_width=stroke_width,
        stroke_fill=stroke_rgba,
    )
    canvas.alpha_composite(tx_layer)
    return (x + bbox[0], y + bbox[1], x + bbox[2], y + bbox[3])


def draw_subtitle_pill(
    canvas: Image.Image,
    text: str,
    center_xy: tuple[int, int],
    font: ImageFont.FreeTypeFont,
    style: dict,
):
    """绘制高可读性副标题胶囊条。"""
    if not text:
        return
    w, h = canvas.size
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    px, py = int(th * 0.72), int(th * 0.34)
    rx0 = int(center_xy[0] - tw / 2 - px)
    ry0 = int(center_xy[1] - th / 2 - py)
    rx1 = int(center_xy[0] + tw / 2 + px)
    ry1 = int(center_xy[1] + th / 2 + py)
    rad = (ry1 - ry0) // 2

    sh = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([rx0, ry0 + 6, rx1, ry1 + 6], radius=rad, fill=(20, 12, 8, 95))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=10))
    canvas.alpha_composite(sh)

    d.rounded_rectangle([rx0, ry0, rx1, ry1], radius=rad, fill=style["pill_bg"], outline=(255, 255, 255, 255), width=4)
    tx = int(center_xy[0] - tw / 2 - bbox[0])
    ty = int(center_xy[1] - th / 2 - bbox[1])
    d.text((tx, ty), text, font=font, fill=style["pill_text"])
    canvas.alpha_composite(layer)


def render_vertical_card(
    src: Image.Image, w: int, h: int, title: str, tag: str, style: dict,
    subtitle: str = "", extra_bottom_safe: bool = False
) -> Image.Image:
    """竖版封面（抖音 3:4 / 视频号 3:4 / 视频号 6:7 / 小红书 3:4）。"""
    canvas = make_warm_blurred_bg(src, w, h, style)

    has_sub = bool(subtitle)
    is_compact = (h / w) < 1.25

    if is_compact:
        pw = int(w * 0.64)
        ph = int(h * 0.56)
        sy = int(h * 0.16)
        tag_y = int(h * 0.105)
        title_y = int(h * 0.80)
        title_scale = 0.165
    elif extra_bottom_safe:
        pw = int(w * 0.65)
        ph = int(h * 0.54)
        sy = int(h * 0.155)
        tag_y = int(h * 0.10)
        title_y = int(h * 0.775)
        title_scale = 0.17
    else:
        pw = int(w * 0.68)
        ph = int(h * (0.55 if has_sub else 0.59))
        sy = int(h * (0.145 if has_sub else 0.155))
        tag_y = int(h * 0.10)
        title_y = int(h * (0.765 if has_sub else 0.815))
        title_scale = 0.175

    sticker = make_portrait_sticker(src, pw, ph, style, border=int(w * 0.015), tilt=-1.4)
    sw, sh = sticker.size
    canvas.alpha_composite(sticker, ((w - sw) // 2, sy))

    tag_font = load_en_font(int(w * 0.108))
    draw_styled_text(
        canvas, tag, (w // 2, tag_y),
        font=tag_font,
        fill_rgba=style["tag_fill"],
        stroke_rgba=style["tag_stroke"],
        stroke_width=max(5, int(w * 0.006)),
        shadow_offset=(0, 6),
        shadow_blur=8,
    )

    title_size = int(w * (title_scale if len(title) <= 4 else title_scale * 0.82))
    title_font = load_zh_font(title_size)
    draw_styled_text(
        canvas, title, (w // 2, title_y),
        font=title_font,
        fill_rgba=style["title_fill"],
        stroke_rgba=style["title_stroke"],
        stroke_width=max(10, int(w * 0.013)),
        shadow_offset=(0, 10),
        shadow_blur=14,
    )

    if has_sub and not is_compact:
        sub_font = load_zh_font(int(w * 0.048))
        draw_subtitle_pill(canvas, subtitle, (w // 2, int(h * 0.885)), sub_font, style)

    return canvas.convert("RGB")


def render_horizontal(src: Image.Image, w: int, h: int, title: str, tag: str, style: dict, subtitle: str = "", is_bilibili: bool = False) -> Image.Image:
    """横版独立重排封面（抖音 4:3 / B站 16:9），左人像右大字，彻底避免截头。"""
    canvas = make_warm_blurred_bg(src, w, h, style)

    ph = int(h * (0.72 if is_bilibili else 0.68))
    pw = int(ph * 0.78)
    sticker = make_portrait_sticker(src, pw, ph, style, border=int(h * 0.015), tilt=-1.5)
    sw, sh = sticker.size
    left_center_x = int(w * (0.27 if is_bilibili else 0.275))
    sx = left_center_x - sw // 2
    sy = (h - sh) // 2
    canvas.alpha_composite(sticker, (sx, sy))

    right_center_x = int(w * (0.69 if is_bilibili else 0.73))
    base_y = int(h * (0.44 if is_bilibili else 0.48))

    tag_font = load_en_font(int(h * 0.12))
    draw_styled_text(
        canvas, tag, (right_center_x, base_y - int(h * 0.19)),
        font=tag_font,
        fill_rgba=style["tag_fill"],
        stroke_rgba=style["tag_stroke"],
        stroke_width=max(6, int(h * 0.007)),
        shadow_offset=(0, 6),
        shadow_blur=8,
    )

    title_size = int(h * (0.19 if is_bilibili else 0.155))
    if len(title) > 4:
        title_size = int(title_size * 0.82)
    title_font = load_zh_font(title_size)
    draw_styled_text(
        canvas, title, (right_center_x, base_y + int(h * 0.02)),
        font=title_font,
        fill_rgba=style["title_fill"],
        stroke_rgba=style["title_stroke"],
        stroke_width=max(11, int(h * 0.014)),
        shadow_offset=(0, 10),
        shadow_blur=14,
    )

    if subtitle:
        sub_font = load_zh_font(int(h * (0.056 if is_bilibili else 0.048)))
        draw_subtitle_pill(canvas, subtitle, (right_center_x, base_y + int(h * 0.21)), sub_font, style)

    return canvas.convert("RGB")


def render_vertical_9x16(src: Image.Image, title: str, tag: str, style: dict) -> Image.Image:
    """9:16 通用首帧：核心元素严格落在中间 3:4（Y=240~1680）安全区内。"""
    w, h = 1080, 1920
    canvas = make_warm_blurred_bg(src, w, h, style)

    safe_top = 240
    safe_h = 1440

    pw = int(w * 0.68)
    ph = int(safe_h * 0.59)
    sticker = make_portrait_sticker(src, pw, ph, style, border=16, tilt=-1.4)
    sw, sh = sticker.size
    canvas.alpha_composite(sticker, ((w - sw) // 2, safe_top + int(safe_h * 0.155)))

    tag_font = load_en_font(int(w * 0.11))
    draw_styled_text(
        canvas, tag, (w // 2, safe_top + int(safe_h * 0.10)),
        font=tag_font,
        fill_rgba=style["tag_fill"],
        stroke_rgba=style["tag_stroke"],
        stroke_width=7,
        shadow_offset=(0, 6),
        shadow_blur=8,
    )

    title_size = int(w * (0.175 if len(title) <= 4 else 0.145))
    title_font = load_zh_font(title_size)
    draw_styled_text(
        canvas, title, (w // 2, safe_top + int(safe_h * 0.815)),
        font=title_font,
        fill_rgba=style["title_fill"],
        stroke_rgba=style["title_stroke"],
        stroke_width=14,
        shadow_offset=(0, 10),
        shadow_blur=14,
    )

    return canvas.convert("RGB")


def main():
    parser = argparse.ArgumentParser(description="从视频自动抽帧生成全平台自媒体封面（支持风格参考图）")
    parser.add_argument("video", help="输入视频路径（如 初芽巡田.mp4）")
    parser.add_argument("--title", default="", help="封面主标题（默认取视频文件名）")
    parser.add_argument("--tag", default="Vlog", help="顶部英文手写角标（默认 Vlog）")
    parser.add_argument("--subtitle", default="", help="副标题胶囊文案（小红书/B站/抖音横版使用）")
    parser.add_argument("--style-ref", default="", help="风格参考图路径（自动提取色调、标题色与角标色）")
    parser.add_argument("--time", type=float, default=None, help="手动指定抽帧秒数（不填则自动选帧）")
    parser.add_argument("--outdir", default="", help="输出文件夹路径")
    args = parser.parse_args()

    ffmpeg_bin = find_executable("ffmpeg")
    ffprobe_bin = find_executable("ffprobe")

    video_path = os.path.abspath(args.video)
    stem = os.path.splitext(os.path.basename(video_path))[0]
    title = args.title.strip() or stem
    outdir = os.path.abspath(args.outdir) if args.outdir else os.path.join(os.path.dirname(video_path), f"{stem}_封面输出")
    os.makedirs(outdir, exist_ok=True)

    style = extract_style_from_reference(args.style_ref) if args.style_ref else dict(DEFAULT_STYLE)

    work_dir = tempfile.mkdtemp(prefix="cover_gen_")
    try:
        frame_path, picked_sec = extract_best_frame(video_path, work_dir, ffmpeg_bin, ffprobe_bin, force_time=args.time)
        src = Image.open(frame_path).convert("RGB")
        src.save(os.path.join(outdir, "00_自动选中原帧.jpg"), quality=95)

        outputs = [
            ("01_抖音_竖封面_3x4.jpg", render_vertical_card(src, 1080, 1440, title, args.tag, style, subtitle="")),
            ("02_抖音_横封面_4x3.jpg", render_horizontal(src, 1440, 1080, title, args.tag, style, subtitle=args.subtitle, is_bilibili=False)),
            ("03_微信视频号_竖封面_3x4.jpg", render_vertical_card(src, 1080, 1440, title, args.tag, style, subtitle="", extra_bottom_safe=True)),
            ("04_微信视频号_分享卡片_6x7.jpg", render_vertical_card(src, 1080, 1260, title, args.tag, style, subtitle="")),
            ("05_小红书_封面_3x4.jpg", render_vertical_card(src, 1242, 1656, title, args.tag, style, subtitle=args.subtitle)),
            ("06_哔哩哔哩_封面_16x9.jpg", render_horizontal(src, 1920, 1080, title, args.tag, style, subtitle=args.subtitle, is_bilibili=True)),
            ("07_通用首帧_9x16.jpg", render_vertical_9x16(src, title, args.tag, style)),
        ]

        for fname, img in outputs:
            out_path = os.path.join(outdir, fname)
            img.save(out_path, quality=94)
            print(f"SAVED: {fname} ({img.size[0]}x{img.size[1]})")

        print(f"PICKED_TIME: {picked_sec:.2f}s")
        print(f"OUTPUT_DIR: {outdir}")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
