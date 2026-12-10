#!/usr/bin/env python3
"""
Commercial 54-Part Nano Banana Live2D Rig Extractor & Verifier (v2 - Zero-Halo HD)
Extracts pixel-aligned, chroma-key-cleaned, green-despilled HD RGBA textures
from 22 Nano Banana layers across 3 super-resolution coordinate spaces:
  - Canonical Full-Body Space: 1008 x 1792 (9:16)
  - Full-Body NB3 Space:       756 x 1344  -> (0, 0, 1008, 1792)
  - Upper-Body HD NB3 Space:   864 x 1152  -> (129, 280, 750, 1000)
  - Head Close-Up HD Space:    1024 x 1024 -> (264, 60, 480, 480)
"""

import json
import math
import os
from collections import deque
import numpy as np
from PIL import Image, ImageDraw

ART_DIR = os.environ.get("NB3_ART_DIR", "./raw_assets")
SCRATCH_DIR = os.environ.get("NB3_SCRATCH_DIR", "./scratch")
PROJ_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_MODEL_DIR = os.path.join(PROJ_DIR, "public", "model")
OUT_PARTS_DIR = os.path.join(OUT_MODEL_DIR, "parts")

os.makedirs(OUT_PARTS_DIR, exist_ok=True)
for fname in os.listdir(OUT_PARTS_DIR):
    if fname.endswith(".png"):
        os.unlink(os.path.join(OUT_PARTS_DIR, fname))

CANVAS_W = 1008
CANVAS_H = 1792
HEAD_BOX = {"x": 264.0, "y": 60.0, "w": 480.0, "h": 480.0}
UPPER_BOX = {"x": 129.0, "y": 280.0, "w": 750.0, "h": 1000.0}
FULL_BOX = {"x": 0.0, "y": 0.0, "w": float(CANVAS_W), "h": float(CANVAS_H)}


def chroma_key_extract(
    img_path: str,
    high_cut: float = 196.0,
    low_cut: float = 20.0,
    min_component_px: int = 12,
    bleed_iters: int = 6,
    warm_despill: bool = True,
) -> np.ndarray:
    """
    Zero-halo Primatte-style chroma-key matte extraction + opaque-RGB edge dilation
    for warm/neutral anime artwork over pure #00FF00 chroma green.
    """
    rgb = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32)
    h, w, _ = rgb.shape
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    max_rb = np.maximum(r, b)
    green_excess = np.maximum(0.0, g - max_rb)

    # Tight, smooth anti-aliased alpha matte (eliminates outer green/olive fringe ring!)
    alpha_f = np.clip((high_cut - green_excess) / max(1.0, high_cut - low_cut), 0.0, 1.0)
    alpha_f[green_excess >= high_cut] = 0.0
    # Smooth S-curve tightening on faint JPEG edge halo (< 0.22)
    low_ring = (alpha_f > 0.0) & (alpha_f < 0.22)
    alpha_f[low_ring] = np.power(alpha_f[low_ring] / 0.22, 1.85) * 0.22

    # Clean foreground RGB for solidly opaque core pixels (alpha >= 0.84)
    out_r = r.copy()
    if warm_despill:
        # On any pixel with slight green spill, cap G cleanly toward warm/neutral envelope
        spill = green_excess > 6.0
        g_cap = np.where(r > b + 20.0, r * 0.86 + b * 0.14, max_rb)
        out_g = np.where(spill, np.minimum(g, g_cap), g)
    else:
        out_g = np.minimum(g, max_rb)
    out_b = b.copy()

    # For ALL edge/anti-aliased pixels (0 < alpha < 0.86), replace potentially green-tainted RGB
    # by dilating pure RGB strictly outward from the solid opaque interior (alpha >= 0.86)!
    bleed_src = np.stack([out_r, out_g, out_b], axis=-1)
    valid = alpha_f >= 0.86
    for _ in range(bleed_iters):
        need = (alpha_f > 0.004) & (~valid)
        if not np.any(need):
            break
        acc = np.zeros_like(bleed_src)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]:
            ys_s = slice(max(0, -dy), min(h, h - dy))
            xs_s = slice(max(0, -dx), min(w, w - dx))
            ys_d = slice(max(0, dy), min(h, h + dy))
            xs_d = slice(max(0, dx), min(w, w + dx))
            v = valid[ys_s, xs_s]
            acc[ys_d, xs_d] += bleed_src[ys_s, xs_s] * v[:, :, None]
            cnt[ys_d, xs_d] += v
        fillable = need & (cnt > 0)
        if not np.any(fillable):
            break
        avg_rgb = acc[fillable] / cnt[fillable][:, None]
        # Strong replacement on outer fringe, gentle blend near solid core
        w_rep = np.clip((0.86 - alpha_f[fillable]) / 0.45, 0.25, 1.0)[:, None]
        bleed_src[fillable] = bleed_src[fillable] * (1.0 - w_rep) + avg_rgb * w_rep
        valid[fillable] = True

    # Final safety despill pass on any thin strokes that had no >=0.86 core (e.g. 2px eyebrow/crease)
    rem_mask = (alpha_f > 0.004) & (~valid)
    if np.any(rem_mask):
        rr = bleed_src[rem_mask, 0]
        gg = bleed_src[rem_mask, 1]
        bb = bleed_src[rem_mask, 2]
        # Un-premultiply cautiously and clamp green below warm envelope
        aa = np.maximum(alpha_f[rem_mask], 0.38)
        rr = np.clip(rr / aa, 0.0, 255.0)
        bb = np.clip(bb / aa, 0.0, 255.0)
        gg = np.minimum(np.clip(gg / aa, 0.0, 255.0), np.maximum(rr * 0.85 + bb * 0.15, np.minimum(rr, bb)))
        bleed_src[rem_mask, 0] = rr
        bleed_src[rem_mask, 1] = gg
        bleed_src[rem_mask, 2] = bb

    # Remove tiny isolated JPEG dust speckles in the green void
    if min_component_px > 1:
        fg_bin = alpha_f > 0.06
        visited = np.zeros((h, w), dtype=np.uint8)
        ys_all, xs_all = np.where(fg_bin)
        for sy, sx in zip(ys_all, xs_all):
            if visited[sy, sx]:
                continue
            comp = []
            q = deque([(int(sy), int(sx))])
            visited[sy, sx] = 1
            while q:
                cy, cx = q.popleft()
                comp.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and fg_bin[ny, nx]:
                        visited[ny, nx] = 1
                        q.append((ny, nx))
            if len(comp) < min_component_px:
                for cy, cx in comp:
                    alpha_f[cy, cx] = 0.0

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, 0] = np.clip(np.round(bleed_src[:, :, 0]), 0, 255).astype(np.uint8)
    rgba[:, :, 1] = np.clip(np.round(bleed_src[:, :, 1]), 0, 255).astype(np.uint8)
    rgba[:, :, 2] = np.clip(np.round(bleed_src[:, :, 2]), 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip(np.round(alpha_f * 255.0), 0, 255).astype(np.uint8)
    rgba[rgba[:, :, 3] == 0] = 0
    return rgba


def find_bbox(rgba: np.ndarray, alpha_thr: int = 8):
    ys, xs = np.where(rgba[:, :, 3] > alpha_thr)
    if len(xs) == 0:
        return {"x": 0, "y": 0, "w": 1, "h": 1}
    return {
        "x": int(xs.min()),
        "y": int(ys.min()),
        "w": int(xs.max() - xs.min() + 1),
        "h": int(ys.max() - ys.min() + 1),
    }


def crop_and_save(
    rgba: np.ndarray,
    part_id: str,
    space_box: dict,
    pad: int = 8,
    alpha_thr: int = 8,
):
    h, w, _ = rgba.shape
    raw = find_bbox(rgba, alpha_thr)
    x0 = max(0, raw["x"] - pad)
    y0 = max(0, raw["y"] - pad)
    x1 = min(w - 1, raw["x"] + raw["w"] - 1 + pad)
    y1 = min(h - 1, raw["y"] + raw["h"] - 1 + pad)
    cw = x1 - x0 + 1
    ch = y1 - y0 + 1

    cropped = rgba[y0 : y1 + 1, x0 : x1 + 1]
    out_path = os.path.join(OUT_PARTS_DIR, f"{part_id}.png")
    Image.fromarray(cropped).save(out_path, optimize=True)

    sx = space_box["w"] / float(w)
    sy = space_box["h"] / float(h)
    bounds_canvas = {
        "x": round(space_box["x"] + x0 * sx, 2),
        "y": round(space_box["y"] + y0 * sy, 2),
        "w": round(cw * sx, 2),
        "h": round(ch * sy, 2),
    }
    raw_cx_canvas = space_box["x"] + (raw["x"] + raw["w"] * 0.5) * sx
    raw_cy_canvas = space_box["y"] + (raw["y"] + raw["h"] * 0.5) * sy
    return {
        "src": f"./model/parts/{part_id}.png",
        "bounds": bounds_canvas,
        "texSize": [cw, ch],
        "rawCanvasCenter": [raw_cx_canvas / CANVAS_W, raw_cy_canvas / CANVAS_H],
        "rawBox": raw,
    }


def to_canvas_norm(px: float, py: float, src_w: int, src_h: int, space_box: dict):
    cx = space_box["x"] + (px / float(src_w)) * space_box["w"]
    cy = space_box["y"] + (py / float(src_h)) * space_box["h"]
    return [round(cx / CANVAS_W, 6), round(cy / CANVAS_H, 6)]


def mask_region(rgba: np.ndarray, cond: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rgba)
    out[cond] = rgba[cond]
    return out


def extract_clean_nose_from_master(master_head_rgba: np.ndarray, face_base_rgba: np.ndarray) -> np.ndarray:
    """
    Extracts the 100% authentic, zero-green warm nose contour & subtle bridge shading
    straight from the unobstructed original master_head_rgba.png by comparing against
    the spotless earless face_base skin tone!
    """
    H, W, _ = master_head_rgba.shape
    nose = np.zeros((H, W, 4), dtype=np.uint8)
    m = master_head_rgba.astype(np.float32)
    f = face_base_rgba.astype(np.float32)

    # Sample local clean cheek/bridge skin around nose (y=470..525, x=480..545)
    y0, y1, x0, x1 = 472, 534, 480, 544
    cx, cy, rx, ry = 512.0, 506.0, 26.0, 28.0

    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            d = math.hypot((x - cx) / rx, (y - cy) / ry)
            if d > 1.0:
                continue
            # Compare master vs clean face skin
            mr, mg, mb, ma = m[y, x]
            fr, fg, fb, fa = f[y, x]
            if ma < 128 or fa < 128:
                continue
            # Nose features are darker/warmer than flat cheek skin (nostrils, tip shadow, soft bridge)
            lum_m = 0.299 * mr + 0.587 * mg + 0.114 * mb
            lum_f = 0.299 * fr + 0.587 * fg + 0.114 * fb
            darken = lum_f - lum_m
            brighten = lum_m - lum_f
            diff = max(darken * 1.35, brighten * 0.75)

            # Soft elliptical boundary falloff so zero rectangular box ever appears
            env = max(0.0, min(1.0, (1.0 - d) / 0.25))
            if diff > 9.0:
                al = min(255.0, (diff - 8.0) * 6.5 * env)
                # Keep authentic warm skin/brown nose tone directly from original art!
                nose[y, x] = (
                    int(round(mr)),
                    int(round(mg)),
                    int(round(mb)),
                    int(round(al)),
                )
    return nose


def split_amber_eye_jelly(features_rgba: np.ndarray, x_min: int, x_max: int, y_min: int, y_max: int):
    """
    Surgical 7-Layer Commercial "Eye Jelly" Separation for warm AMBER-BROWN anime eyes:
      - Zero stair-stepping, 100% smooth almond sclera, complete circular amber iris + pupil,
        pure white specular dot ONLY inside iris, glowing warm golden lower crescent,
        crisp thick upper lash + outer wing, clean lower lash rim, and true upper double-eyelid crease!
    """
    H, W, _ = features_rgba.shape
    sub = features_rgba[y_min : y_max + 1, x_min : x_max + 1].astype(np.float32)
    sh, sw, _ = sub.shape
    r, g, b, a = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2], sub[:, :, 3]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    sat = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)

    # 1. Find EXACT circular amber iris center & radius using pure saturated amber pixels ONLY!
    pure_amber = (a > 160) & (r > 125) & ((r - b) > 65) & (r > g + 15) & (lum > 55) & (lum < 185)
    ays, axs = np.where(pure_amber)
    if len(axs) > 15:
        cx_l = float(0.5 * (axs.min() + axs.max()))
        cy_l = float(0.5 * (ays.min() + ays.max()))
        r_iris = max(14.0, 0.5 * max(float(axs.max() - axs.min()), float(ays.max() - ays.min())) * 1.05)
    else:
        cx_l, cy_l, r_iris = sw * 0.5, sh * 0.55, 16.5
    cx = x_min + cx_l
    cy = y_min + cy_l

    # 2. Fit smooth parabolic upper-lash arch & crease boundary (zero jagged vertical spikes!)
    is_crease = np.zeros((sh, sw), dtype=bool)
    thick_lash_top = np.full(sw, 9999, dtype=np.int32)
    thick_lash_bot = np.full(sw, -1, dtype=np.int32)
    for lx in range(sw):
        # Scan only the upper arch region above iris center (excluding dark pupil inside r_iris*0.72)
        dark_ys = [
            ly for ly in range(sh)
            if a[ly, lx] > 110 and lum[ly, lx] < 78 and (r[ly, lx] - b[ly, lx]) < 42
            and ly <= int(cy_l - 2)
            and math.hypot(lx - cx_l, ly - cy_l) > r_iris * 0.72
        ]
        if len(dark_ys) >= 2:
            bot_y = dark_ys[-1]
            top_y = bot_y
            for y_cand in reversed(dark_ys[:-1]):
                if top_y - y_cand <= 2:
                    top_y = y_cand
                else:
                    break
            thick_lash_top[lx] = top_y
            thick_lash_bot[lx] = bot_y

    valid_l = np.where(thick_lash_top < 9999)[0]
    xs_all = np.arange(sw, dtype=np.float32)
    if len(valid_l) >= 5:
        poly_top = np.poly1d(np.polyfit(valid_l.astype(np.float32), thick_lash_top[valid_l].astype(np.float32), 2))
        poly_bot = np.poly1d(np.polyfit(valid_l.astype(np.float32), thick_lash_bot[valid_l].astype(np.float32), 2))
        lash_top_smooth = np.clip(poly_top(xs_all), 0.0, sh - 1.0)
        lash_bot_smooth = np.clip(poly_bot(xs_all), 0.0, sh - 1.0)
    else:
        lash_top_smooth = np.full(sw, cy_l - r_iris * 0.85, dtype=np.float32)
        lash_bot_smooth = np.full(sw, cy_l - r_iris * 0.45, dtype=np.float32)

    for lx in range(sw):
        for ly in range(sh):
            if a[ly, lx] < 16:
                continue
            # Strictly above the smooth parabolic upper-lash top (>= 1.8px gap) -> double eyelid crease!
            if ly < lash_top_smooth[lx] - 1.8:
                is_crease[ly, lx] = True

    # 3. Identify smooth ALMOND EYE OPENING (white sclera + circular iris interior below upper lash!)
    yy_l, xx_l = np.mgrid[0:sh, 0:sw]
    d_iris = np.hypot((xx_l - cx_l) / r_iris, (yy_l - cy_l) / r_iris)
    white_sclera = (a > 120) & (lum > 165) & (sat < 55) & (~is_crease)
    inside_iris_disk = (d_iris <= 1.03) & (a > 80) & (~is_crease) & (yy_l >= lash_bot_smooth[None, :] - 1.5)

    almond_seed = white_sclera | inside_iris_disk
    col_top = np.full(sw, 9999.0, dtype=np.float32)
    col_bot = np.full(sw, -1.0, dtype=np.float32)
    for lx in range(sw):
        oys = np.where(almond_seed[:, lx])[0]
        if len(oys) >= 2:
            col_top[lx] = float(oys.min())
            col_bot[lx] = float(oys.max())

    valid_a = np.where(col_bot >= col_top)[0]
    ax_min = int(valid_a.min()) if len(valid_a) else 10
    ax_max = int(valid_a.max()) if len(valid_a) else sw - 10
    smooth_top = np.full(sw, 9999.0, dtype=np.float32)
    smooth_bot = np.full(sw, -1.0, dtype=np.float32)
    if len(valid_a) >= 5:
        xs_span = np.arange(ax_min, ax_max + 1, dtype=np.float32)
        pt = np.poly1d(np.polyfit(valid_a.astype(np.float32), col_top[valid_a], 2))
        pb = np.poly1d(np.polyfit(valid_a.astype(np.float32), col_bot[valid_a], 2))
        smooth_top[ax_min : ax_max + 1] = np.minimum(pt(xs_span), lash_bot_smooth[ax_min : ax_max + 1] + 0.5)
        smooth_bot[ax_min : ax_max + 1] = pb(xs_span)
    elif len(valid_a) >= 2:
        xs_span = np.arange(ax_min, ax_max + 1)
        smooth_top[ax_min : ax_max + 1] = np.interp(xs_span, valid_a, col_top[valid_a])
        smooth_bot[ax_min : ax_max + 1] = np.interp(xs_span, valid_a, col_bot[valid_a])

    # 4. Allocate all 7 crisp HD layers
    sclera = np.zeros((H, W, 4), dtype=np.uint8)
    iris = np.zeros((H, W, 4), dtype=np.uint8)
    hl_main = np.zeros((H, W, 4), dtype=np.uint8)
    hl_sub = np.zeros((H, W, 4), dtype=np.uint8)
    lashes_upper = np.zeros((H, W, 4), dtype=np.uint8)
    lashes_lower = np.zeros((H, W, 4), dtype=np.uint8)
    crease = np.zeros((H, W, 4), dtype=np.uint8)

    # 4A. Paint silky smooth almond SCLERA (WebGL2 Hardware Stencil Mask!)
    for lx in range(ax_min, ax_max + 1):
        t_f = max(0.0, smooth_top[lx] - 1.5)
        b_f = min(float(sh - 1), smooth_bot[lx] + 1.0)
        if b_f <= t_f + 1.0:
            continue
        span = b_f - t_f
        gx = x_min + lx
        for ly in range(int(math.floor(t_f)), int(math.ceil(b_f)) + 1):
            if ly < 0 or ly >= sh:
                continue
            gy = y_min + ly
            # Anti-aliased top/bottom edge coverage
            cov_top = np.clip(ly - t_f + 0.5, 0.0, 1.0)
            cov_bot = np.clip(b_f - ly + 0.5, 0.0, 1.0)
            # Soft taper at extreme inner/outer corners
            corner_fade = np.clip(min(lx - ax_min + 1, ax_max - lx + 1) / 3.0, 0.35, 1.0)
            al = int(round(255.0 * min(cov_top, cov_bot) * corner_fade))
            if al < 8:
                continue
            t_norm = np.clip((ly - t_f) / span, 0.0, 1.0)
            upper_shadow = max(0.0, 1.0 - t_norm / 0.38)
            sclera[gy, gx] = (
                int(round(253 - upper_shadow * 28)),
                int(round(248 - upper_shadow * 34)),
                int(round(245 - upper_shadow * 30)),
                al,
            )

    # 4B. Classify every genuine source pixel into Crease / Upper Lash / Lower Lash / Iris / Highlights!
    for ly in range(sh):
        gy = y_min + ly
        for lx in range(sw):
            gx = x_min + lx
            pa = int(round(a[ly, lx]))
            if pa < 14:
                continue
            pr, pg, pb = int(round(r[ly, lx])), int(round(g[ly, lx])), int(round(b[ly, lx]))
            p_lum = lum[ly, lx]
            p_sat = sat[ly, lx]
            d = float(d_iris[ly, lx])

            if is_crease[ly, lx]:
                crease[gy, gx] = (pr, pg, pb, pa)
                continue

            # Outside almond horizontal span -> outer/inner upper lash wing!
            if lx < ax_min or lx > ax_max:
                lashes_upper[gy, gx] = (pr, pg, pb, pa)
                continue

            # Strictly above the smooth almond eye opening -> thick upper lash!
            if ly <= smooth_top[lx] + 0.5:
                # Never steal amber iris pixels into upper lashes!
                if d <= 1.02 and (pr > 95 and pr - pb > 40):
                    iris[gy, gx] = (pr, pg, pb, pa)
                elif p_lum < 145:
                    lashes_upper[gy, gx] = (pr, pg, pb, pa)
                continue

            # At or below the bottom of the almond opening -> lower lash contour!
            if ly >= smooth_bot[lx] - 0.8 and p_lum < 170:
                lashes_lower[gy, gx] = (pr, pg, pb, pa)
                continue

            # Strictly inside almond eye opening -> Iris + Highlights!
            if d > 1.06:
                continue
            # Do not leak white outer sclera into iris
            if d > 0.84 and p_lum > 180 and p_sat < 45:
                continue

            edge_fade = 1.0 if d < 0.94 else max(0.0, (1.06 - d) / 0.12)
            # 1) Pure white specular catchlight strictly in upper-inner iris (d < 0.65, ly < cy_l!)
            is_main_hl = (d < 0.65) and (p_lum > 190) and (p_sat < 70) and (ly < cy_l + 1.0)
            # 2) Warm luminous golden lower crescent strictly inside lower iris
            is_sub_hl = (
                (not is_main_hl)
                and (d < 0.86)
                and (ly >= cy_l + r_iris * 0.16)
                and (pr > 168)
                and (pg > 88)
                and ((pr - pb) > 72)
            )

            if is_main_hl:
                hl_main[gy, gx] = (255, 253, 248, int(round(pa * edge_fade)))
                # Inpaint matching deep dark-amber iris behind the catchlight so jelly bounce looks rich!
                iris[gy, gx] = (92, 42, 16, int(round(pa * edge_fade)))
            elif is_sub_hl:
                hl_sub[gy, gx] = (
                    min(255, pr + 24),
                    min(255, pg + 28),
                    min(255, pb + 18),
                    int(round(pa * 0.88 * edge_fade)),
                )
                iris[gy, gx] = (
                    int(round(pr * 0.84)),
                    int(round(pg * 0.78)),
                    int(round(pb * 0.72)),
                    int(round(pa * edge_fade)),
                )
            else:
                iris[gy, gx] = (pr, pg, pb, int(round(pa * edge_fade)))

    # 4C. Slightly extend top of circular iris 3px upward under the upper lash so looking DOWN
    #     never reveals a flat clipped top edge on the iris!
    for ly in range(max(0, int(cy_l - r_iris * 1.15)), int(cy_l)):
        gy = y_min + ly
        for lx in range(max(0, int(cx_l - r_iris * 1.08)), min(sw, int(cx_l + r_iris * 1.08))):
            gx = x_min + lx
            if iris[gy, gx, 3] > 200:
                continue
            d = float(d_iris[ly, lx])
            if d <= 0.98 and ly >= lash_top_smooth[lx]:
                # Rich dark-brown/amber upper iris gradient tucked behind upper lash
                rim = 1.0 if d < 0.78 else max(0.0, (0.98 - d) / 0.20)
                if d > 0.75:
                    iris[gy, gx] = (54, 24, 14, int(round(255 * rim)))
                else:
                    iris[gy, gx] = (108, 48, 18, 255)

    return {
        "sclera": sclera,
        "iris": iris,
        "hl_main": hl_main,
        "hl_sub": hl_sub,
        "lashes_upper": lashes_upper,
        "lashes_lower": lashes_lower,
        "crease": crease,
        "center": to_canvas_norm(cx, cy, W, H, HEAD_BOX),
    }


def split_commercial_open_mouth(expr_alt_rgba: np.ndarray):
    H, W, _ = expr_alt_rgba.shape
    cavity = np.zeros((H, W, 4), dtype=np.uint8)
    teeth = np.zeros((H, W, 4), dtype=np.uint8)
    tongue = np.zeros((H, W, 4), dtype=np.uint8)
    lip_open = np.zeros((H, W, 4), dtype=np.uint8)

    y0, y1, x0, x1 = 515, 588, 455, 572
    sub = expr_alt_rgba[y0 : y1 + 1, x0 : x1 + 1]
    ys_fg, _ = np.where(sub[:, :, 3] > 30)
    top_mouth_y = y0 + int(ys_fg.min()) if len(ys_fg) else 522
    bot_mouth_y = y0 + int(ys_fg.max()) if len(ys_fg) else 578
    mid_mouth_y = top_mouth_y + (bot_mouth_y - top_mouth_y) * 0.42

    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            r, g, b, a = [int(v) for v in expr_alt_rgba[y, x]]
            if a < 18:
                continue
            lum = 0.299 * r + 0.587 * g + 0.114 * b

            is_outline = lum < 88 or (y <= top_mouth_y + 5 and lum < 125)
            is_teeth = (not is_outline) and lum > 192 and (r - b) < 38 and y <= mid_mouth_y
            is_tongue = (not is_outline) and (not is_teeth) and r > 175 and g > 85 and y >= mid_mouth_y - 4

            if is_outline:
                lip_open[y, x] = (r, g, b, a)
                cavity[y, x] = (122, 46, 56, int(round(a * 0.92)))
            else:
                cavity[y, x] = (132, 50, 62, a)
                if is_teeth:
                    teeth[y, x] = (min(255, r + 6), min(255, g + 6), min(255, b + 6), a)
                elif is_tongue:
                    tongue[y, x] = (r, g, b, a)
                else:
                    cavity[y, x] = (r, g, b, a)

    return cavity, teeth, tongue, lip_open


def build_glasses_lens_sheen(glasses_rgba: np.ndarray) -> np.ndarray:
    H, W, _ = glasses_rgba.shape
    frame_solid = glasses_rgba[:, :, 3] > 65
    ry0, ry1, rx0, rx1 = 390, 515, 345, 685
    sh, sw = ry1 - ry0, rx1 - rx0
    blocked = frame_solid[ry0:ry1, rx0:rx1].copy()
    ext = np.zeros((sh, sw), dtype=np.uint8)
    q = deque()
    for x in range(sw):
        if not blocked[0, x]:
            ext[0, x] = 1; q.append((0, x))
        if not blocked[sh - 1, x]:
            ext[sh - 1, x] = 1; q.append((sh - 1, x))
    for y in range(sh):
        if not blocked[y, 0]:
            ext[y, 0] = 1; q.append((y, 0))
        if not blocked[y, sw - 1]:
            ext[y, sw - 1] = 1; q.append((y, sw - 1))
    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < sh and 0 <= nx < sw and not ext[ny, nx] and not blocked[ny, nx]:
                ext[ny, nx] = 1
                q.append((ny, nx))

    interior = (ext == 0) & (~blocked)
    lens = np.zeros((H, W, 4), dtype=np.uint8)
    _, xx = np.mgrid[0:sh, 0:sw]
    mid_x = sw * 0.5
    for side_mask in (interior & (xx < mid_x), interior & (xx >= mid_x)):
        ys, xs = np.where(side_mask)
        if len(xs) < 20:
            continue
        cx_l = float(xs.mean())
        cy_l = float(ys.mean())
        diag = (xs - cx_l) * 0.72 + (ys - cy_l) * 0.95
        streak1 = np.exp(-np.power((diag + 24.0) / 8.5, 2.0))
        streak2 = np.exp(-np.power((diag - 8.0) / 4.2, 2.0)) * 0.65
        alpha_l = np.clip(14.0 + streak1 * 56.0 + streak2 * 32.0, 0.0, 88.0)
        for y_i, x_i, al in zip(ys, xs, alpha_l):
            lens[ry0 + y_i, rx0 + x_i] = (246, 250, 255, int(round(al)))

    return lens


def split_ahoge_and_bangs(bangs_rgba: np.ndarray):
    H, W, _ = bangs_rgba.shape
    ahoge = np.zeros_like(bangs_rgba)
    bangs_clean = bangs_rgba.copy()

    for y in range(104, 148):
        for x in range(440, 528):
            a = int(bangs_rgba[y, x, 3])
            if a == 0:
                continue
            if y <= 128:
                w_ahoge = 1.0
            elif x <= 488 and y <= 144:
                w_ahoge = max(0.0, 1.0 - (y - 128) / 16.0)
            else:
                w_ahoge = 0.0
            if w_ahoge > 0.01:
                ahoge[y, x, :3] = bangs_rgba[y, x, :3]
                ahoge[y, x, 3] = int(round(a * w_ahoge))
                if y <= 126:
                    bangs_clean[y, x, 3] = 0
                elif y <= 134:
                    fade_b = (y - 126) / 8.0
                    bangs_clean[y, x, 3] = int(round(a * fade_b))

    for y in range(285, H):
        for x in range(W):
            if bangs_clean[y, x, 3] == 0:
                continue
            if 385 <= x <= 640:
                continue
            if y >= 345:
                bangs_clean[y, x, 3] = 0
            else:
                keep = 1.0 - (y - 285) / 60.0
                bangs_clean[y, x, 3] = int(round(bangs_clean[y, x, 3] * keep))

    return ahoge, bangs_clean


def split_neck_bow_and_brooch(neck_bow_rgba: np.ndarray):
    H, W, _ = neck_bow_rgba.shape
    brooch = np.zeros_like(neck_bow_rgba)
    bow_only = neck_bow_rgba.copy()

    cx, cy, rx, ry = 432.5, 139.5, 22.5, 26.0
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot((xx - cx) / rx, (yy - cy) / ry)
    r = neck_bow_rgba[:, :, 0].astype(np.float32)
    g = neck_bow_rgba[:, :, 1].astype(np.float32)
    b = neck_bow_rgba[:, :, 2].astype(np.float32)
    a = neck_bow_rgba[:, :, 3]

    in_brooch = (a > 10) & (d <= 1.08) & (
        (d <= 0.94) | ((r > 130) & (r - b > 55)) | (r + g + b < 240)
    )
    brooch[in_brooch] = neck_bow_rgba[in_brooch]

    inner_fill = d <= 0.88
    bow_only[inner_fill] = (76, 46, 38, 255)
    return bow_only, brooch


def build_neck_shadow(body_inner_rgba: np.ndarray) -> np.ndarray:
    H, W, _ = body_inner_rgba.shape
    shadow = np.zeros((H, W, 4), dtype=np.uint8)
    ncx, ncy, nrx, nry = W * 0.5, 256.0, 34.0, 20.0
    for y in range(int(ncy - 24), int(ncy + 26)):
        for x in range(int(ncx - 38), int(ncx + 39)):
            if body_inner_rgba[y, x, 3] < 100:
                continue
            d = math.hypot((x - ncx) / nrx, (y - ncy) / nry)
            if d < 1.0:
                falloff = math.pow(1.0 - d, 1.5)
                shadow[y, x] = (138, 76, 66, int(round(falloff * 125)))
    return shadow


def trim_arms_behind_capelet(arms_rgba: np.ndarray, master_full_rgba: np.ndarray) -> np.ndarray:
    """
    Prevents the top upper-shoulder corners of body_arms_sleeves from poking above the
    sloping shoulder line of the capelet by masking only pixels above y=365 (in 756x1344)
    that sit outside the canonical master character silhouette!
    """
    H, W, _ = arms_rgba.shape
    m_rs = np.array(
        Image.fromarray(master_full_rgba).resize((W, H), Image.LANCZOS)
    )
    out = arms_rgba.copy()
    # Above y=355 (upper shoulder / capelet slope), clip cleanly to master silhouette + 2px inset
    outside_master = m_rs[:, :, 3] < 180
    clip_zone = np.zeros((H, W), dtype=bool)
    clip_zone[:355, :] = outside_master[:355, :]
    out[clip_zone] = 0
    return out


def composite_part_on_canvas(dst_img: Image.Image, part_meta: dict, shift_x: float = 0.0, shift_y: float = 0.0):
    part_path = os.path.join(OUT_MODEL_DIR, part_meta["src"].replace("./model/", ""))
    im = Image.open(part_path).convert("RGBA")
    b = part_meta["bounds"]
    tw = max(1, int(round(b["w"])))
    th = max(1, int(round(b["h"])))
    im_rs = im.resize((tw, th), Image.LANCZOS)
    px = int(round(b["x"] + shift_x))
    py = int(round(b["y"] + shift_y))
    dst_img.alpha_composite(im_rs, dest=(px, py))


def main():
    print("=== Loading & Zero-Halo Extracting 22 Nano Banana Layers (v2) ===")
    master_full_rgba = np.array(Image.open(os.path.join(SCRATCH_DIR, "master_full_rgba.png")).convert("RGBA"))
    master_head_rgba = np.array(Image.open(os.path.join(SCRATCH_DIR, "master_head_rgba.png")).convert("RGBA"))

    # 1. Head Close-Up HD Layers (1024 x 1024 -> HEAD_BOX)
    h_face = chroma_key_extract(os.path.join(ART_DIR, "head_face_earless_v2_1796874818209.jpg"))
    h_ears = chroma_key_extract(os.path.join(ART_DIR, "head_ears_only_v2_1796874814032.jpg"))
    h_feat = chroma_key_extract(
        os.path.join(ART_DIR, "head_features_neutral_v2_1796874809922.jpg"),
        high_cut=190.0,
        low_cut=22.0,
        min_component_px=6,
    )
    h_expr = chroma_key_extract(
        os.path.join(ART_DIR, "head_expr_alt_1796874782965.jpg"),
        high_cut=190.0,
        min_component_px=8,
    )
    h_pout = chroma_key_extract(
        os.path.join(ART_DIR, "head_mouth_pout_o_1796874813391.jpg"),
        high_cut=190.0,
        min_component_px=8,
    )
    # Starry eyes: crisp tight cutoff + pure warm gold/white RGB boost (zero lime halo!)
    h_starry = chroma_key_extract(
        os.path.join(ART_DIR, "head_eyes_starry_1796874821980.jpg"),
        high_cut=150.0,
        low_cut=26.0,
        min_component_px=4,
    )
    st_m = h_starry[:, :, 3] > 0
    sr = h_starry[st_m, 0].astype(np.float32)
    sg = h_starry[st_m, 1].astype(np.float32)
    sb = h_starry[st_m, 2].astype(np.float32)
    h_starry[st_m, 0] = np.clip(sr * 1.06 + 10, 0, 255).astype(np.uint8)
    h_starry[st_m, 1] = np.clip(np.minimum(sg, sr * 0.92) + 4, 0, 255).astype(np.uint8)
    h_starry[st_m, 2] = np.clip(sb * 0.92, 0, 255).astype(np.uint8)

    h_glasses = chroma_key_extract(
        os.path.join(ART_DIR, "head_glasses_only_1796874775829.jpg"),
        high_cut=175.0,
        low_cut=24.0,
        min_component_px=10,
    )
    h_flower = chroma_key_extract(os.path.join(ART_DIR, "head_flower_clip_v3_1796874870862.jpg"))
    h_bangs_raw = chroma_key_extract(os.path.join(ART_DIR, "head_hair_bangs_1796874859026.jpg"))
    h_sides = chroma_key_extract(os.path.join(ART_DIR, "head_hair_sides_v2_1796874841123.jpg"))
    h_back = chroma_key_extract(os.path.join(ART_DIR, "head_back_hair_1796874820624.jpg"))

    # 2. Upper-Body HD Layers (864 x 1152 -> UPPER_BOX)
    u_corset = chroma_key_extract(os.path.join(ART_DIR, "upper_corset_waist_v2_1796875063392.jpg"))
    u_capelet = chroma_key_extract(os.path.join(ART_DIR, "upper_capelet_1796875039592.jpg"))
    u_jabot = chroma_key_extract(os.path.join(ART_DIR, "upper_chest_jabot_1796875122134.jpg"))
    u_neck_bow_raw = chroma_key_extract(os.path.join(ART_DIR, "upper_neck_bow_1796875040261.jpg"))
    u_waist_sash = chroma_key_extract(os.path.join(ART_DIR, "upper_waist_sash_1796875051754.jpg"))

    # 3. Full-Body Layers (756 x 1344 -> FULL_BOX)
    b_inner = chroma_key_extract(os.path.join(ART_DIR, "body_inner_v2_1796875038299.jpg"))
    b_arms_raw = chroma_key_extract(os.path.join(ART_DIR, "body_arms_sleeves_final_1796875115219.jpg"))
    b_arms = trim_arms_behind_capelet(b_arms_raw, master_full_rgba)
    b_petticoat = chroma_key_extract(os.path.join(ART_DIR, "body_skirt_petticoat_1796875003659.jpg"))
    b_skirt = chroma_key_extract(os.path.join(ART_DIR, "body_skirt_main_1796875007676.jpg"))
    b_overskirt = chroma_key_extract(os.path.join(ART_DIR, "body_overskirt_sides_1796875021319.jpg"))
    b_skirt_bows = chroma_key_extract(os.path.join(ART_DIR, "body_skirt_bows_1796875006479.jpg"))

    # --- Micro-Splitting & Symmetry Splitting ---
    HH, HW, _ = h_face.shape
    H_MID = HW // 2
    BH, BW, _ = b_inner.shape
    B_MID = BW // 2
    UH, UW, _ = u_corset.shape

    hyy, hxx = np.mgrid[0:HH, 0:HW]
    _, bxx = np.mgrid[0:BH, 0:BW]

    arm_R = mask_region(b_arms, bxx < B_MID)
    arm_L = mask_region(b_arms, bxx >= B_MID)
    overskirt_R = mask_region(b_overskirt, bxx < B_MID)
    overskirt_L = mask_region(b_overskirt, bxx >= B_MID)
    skirt_bow_R = mask_region(b_skirt_bows, bxx < B_MID)
    skirt_bow_L = mask_region(b_skirt_bows, bxx >= B_MID)
    neck_shadow = build_neck_shadow(b_inner)
    neck_bow, neck_brooch = split_neck_bow_and_brooch(u_neck_bow_raw)

    ear_R = mask_region(h_ears, hxx < H_MID)
    ear_L = mask_region(h_ears, hxx >= H_MID)
    hair_side_R = mask_region(h_sides, hxx < H_MID)
    hair_side_L = mask_region(h_sides, hxx >= H_MID)
    ahoge, hair_bangs = split_ahoge_and_bangs(h_bangs_raw)

    # Eyebrows, Authentic Zero-Green Nose (from master_head_rgba!), Closed Mouth
    brow_R = mask_region(h_feat, (hyy >= 390) & (hyy <= 420) & (hxx < H_MID))
    brow_L = mask_region(h_feat, (hyy >= 390) & (hyy <= 420) & (hxx >= H_MID))
    nose = extract_clean_nose_from_master(master_head_rgba, h_face)

    # Clean warm closed smile line (strictly lip line y=535..556, plus authentic lower-lip shadow from master!)
    mouth_closed = mask_region(h_feat, (hyy >= 535) & (hyy <= 556) & (hxx >= 460) & (hxx <= 572))
    # Restore natural warm terracotta-brown lip line color
    mc_m = mouth_closed[:, :, 3] > 0
    mouth_closed[mc_m, 1] = np.minimum(mouth_closed[mc_m, 1], np.clip(mouth_closed[mc_m, 0].astype(np.int32) - 18, 0, 255).astype(np.uint8))
    # Blend subtle warm lower-lip shadow from original master_head_rgba (y=556..570)
    m_f = master_head_rgba.astype(np.float32)
    f_f = h_face.astype(np.float32)
    for y in range(554, 572):
        for x in range(494, 534):
            d = math.hypot((x - 513.0) / 18.0, (y - 562.0) / 8.0)
            if d > 1.0:
                continue
            lum_diff = (0.299 * f_f[y, x, 0] + 0.587 * f_f[y, x, 1] + 0.114 * f_f[y, x, 2]) - (
                0.299 * m_f[y, x, 0] + 0.587 * m_f[y, x, 1] + 0.114 * m_f[y, x, 2]
            )
            if lum_diff > 6.0 and mouth_closed[y, x, 3] < 40:
                env = max(0.0, 1.0 - d)
                mouth_closed[y, x] = (
                    int(round(m_f[y, x, 0])),
                    int(round(m_f[y, x, 1])),
                    int(round(m_f[y, x, 2])),
                    int(round(min(180.0, (lum_diff - 5.0) * 8.0 * env))),
                )

    eye_R = split_amber_eye_jelly(h_feat, 396, 502, 420, 468)
    eye_L = split_amber_eye_jelly(h_feat, 522, 632, 420, 468)
    eye_R_closed = mask_region(h_expr, (hyy >= 418) & (hyy <= 466) & (hxx < H_MID))
    eye_L_closed = mask_region(h_expr, (hyy >= 418) & (hyy <= 466) & (hxx >= H_MID))
    starry_R = mask_region(h_starry, hxx < H_MID)
    starry_L = mask_region(h_starry, hxx >= H_MID)

    mouth_cavity, mouth_teeth, mouth_tongue, mouth_lip_open = split_commercial_open_mouth(h_expr)
    glasses_lens = build_glasses_lens_sheen(h_glasses)

    # Save all 54 tightly-cropped HD RGBA part PNGs!
    saved = {
        "back_hair": crop_and_save(h_back, "back_hair", HEAD_BOX, pad=12),
        "skirt_petticoat": crop_and_save(b_petticoat, "skirt_petticoat", FULL_BOX, pad=10),
        "arm_R": crop_and_save(arm_R, "arm_R", FULL_BOX, pad=10),
        "arm_L": crop_and_save(arm_L, "arm_L", FULL_BOX, pad=10),
        "body_inner": crop_and_save(b_inner, "body_inner", FULL_BOX, pad=8),
        "neck_shadow": crop_and_save(neck_shadow, "neck_shadow", FULL_BOX, pad=6),
        "skirt_main": crop_and_save(b_skirt, "skirt_main", FULL_BOX, pad=10),
        "overskirt_R": crop_and_save(overskirt_R, "overskirt_R", FULL_BOX, pad=10),
        "overskirt_L": crop_and_save(overskirt_L, "overskirt_L", FULL_BOX, pad=10),
        "corset_waist": crop_and_save(u_corset, "corset_waist", UPPER_BOX, pad=10),
        "capelet": crop_and_save(u_capelet, "capelet", UPPER_BOX, pad=10),
        "chest_jabot": crop_and_save(u_jabot, "chest_jabot", UPPER_BOX, pad=8),
        "waist_sash": crop_and_save(u_waist_sash, "waist_sash", UPPER_BOX, pad=10),
        "skirt_bow_R": crop_and_save(skirt_bow_R, "skirt_bow_R", FULL_BOX, pad=8),
        "skirt_bow_L": crop_and_save(skirt_bow_L, "skirt_bow_L", FULL_BOX, pad=8),
        "neck_bow": crop_and_save(neck_bow, "neck_bow", UPPER_BOX, pad=8),
        "neck_brooch": crop_and_save(neck_brooch, "neck_brooch", UPPER_BOX, pad=6),
        "ear_R": crop_and_save(ear_R, "ear_R", HEAD_BOX, pad=8),
        "ear_L": crop_and_save(ear_L, "ear_L", HEAD_BOX, pad=8),
        "face_base": crop_and_save(h_face, "face_base", HEAD_BOX, pad=10),
        "nose": crop_and_save(nose, "nose", HEAD_BOX, pad=6, alpha_thr=6),
        "eye_R_sclera": crop_and_save(eye_R["sclera"], "eye_R_sclera", HEAD_BOX, pad=6),
        "eye_L_sclera": crop_and_save(eye_L["sclera"], "eye_L_sclera", HEAD_BOX, pad=6),
        "eye_R_iris": crop_and_save(eye_R["iris"], "eye_R_iris", HEAD_BOX, pad=6),
        "eye_L_iris": crop_and_save(eye_L["iris"], "eye_L_iris", HEAD_BOX, pad=6),
        "eye_R_highlight_sub": crop_and_save(eye_R["hl_sub"], "eye_R_highlight_sub", HEAD_BOX, pad=4),
        "eye_L_highlight_sub": crop_and_save(eye_L["hl_sub"], "eye_L_highlight_sub", HEAD_BOX, pad=4),
        "eye_R_highlight_main": crop_and_save(eye_R["hl_main"], "eye_R_highlight_main", HEAD_BOX, pad=4),
        "eye_L_highlight_main": crop_and_save(eye_L["hl_main"], "eye_L_highlight_main", HEAD_BOX, pad=4),
        "eye_R_starry": crop_and_save(starry_R, "eye_R_starry", HEAD_BOX, pad=6, alpha_thr=6),
        "eye_L_starry": crop_and_save(starry_L, "eye_L_starry", HEAD_BOX, pad=6, alpha_thr=6),
        "eye_R_lashes_lower": crop_and_save(eye_R["lashes_lower"], "eye_R_lashes_lower", HEAD_BOX, pad=4),
        "eye_L_lashes_lower": crop_and_save(eye_L["lashes_lower"], "eye_L_lashes_lower", HEAD_BOX, pad=4),
        "eye_R_lashes_upper": crop_and_save(eye_R["lashes_upper"], "eye_R_lashes_upper", HEAD_BOX, pad=6),
        "eye_L_lashes_upper": crop_and_save(eye_L["lashes_upper"], "eye_L_lashes_upper", HEAD_BOX, pad=6),
        "eye_R_crease": crop_and_save(eye_R["crease"], "eye_R_crease", HEAD_BOX, pad=4),
        "eye_L_crease": crop_and_save(eye_L["crease"], "eye_L_crease", HEAD_BOX, pad=4),
        "eye_R_closed": crop_and_save(eye_R_closed, "eye_R_closed", HEAD_BOX, pad=6),
        "eye_L_closed": crop_and_save(eye_L_closed, "eye_L_closed", HEAD_BOX, pad=6),
        "mouth_cavity": crop_and_save(mouth_cavity, "mouth_cavity", HEAD_BOX, pad=6),
        "mouth_tongue": crop_and_save(mouth_tongue, "mouth_tongue", HEAD_BOX, pad=6),
        "mouth_teeth": crop_and_save(mouth_teeth, "mouth_teeth", HEAD_BOX, pad=4),
        "mouth_lip_open": crop_and_save(mouth_lip_open, "mouth_lip_open", HEAD_BOX, pad=6),
        "mouth_pout": crop_and_save(h_pout, "mouth_pout", HEAD_BOX, pad=6),
        "mouth_closed": crop_and_save(mouth_closed, "mouth_closed", HEAD_BOX, pad=6, alpha_thr=6),
        "brow_R": crop_and_save(brow_R, "brow_R", HEAD_BOX, pad=6),
        "brow_L": crop_and_save(brow_L, "brow_L", HEAD_BOX, pad=6),
        "glasses_lens": crop_and_save(glasses_lens, "glasses_lens", HEAD_BOX, pad=4, alpha_thr=4),
        "glasses_frame": crop_and_save(h_glasses, "glasses_frame", HEAD_BOX, pad=6),
        "hair_side_R": crop_and_save(hair_side_R, "hair_side_R", HEAD_BOX, pad=10),
        "hair_side_L": crop_and_save(hair_side_L, "hair_side_L", HEAD_BOX, pad=10),
        "hair_bangs": crop_and_save(hair_bangs, "hair_bangs", HEAD_BOX, pad=10),
        "ahoge": crop_and_save(ahoge, "ahoge", HEAD_BOX, pad=8),
        "flower_hairclip": crop_and_save(h_flower, "flower_hairclip", HEAD_BOX, pad=8),
    }

    Image.fromarray(master_full_rgba).save(os.path.join(OUT_MODEL_DIR, "master_front.png"))

    head_pivot = [0.5, round(344.0 / CANVAS_H, 6)]
    neck_pivot = [0.5, round(388.0 / CANVAS_H, 6)]
    mouth_center = [round(saved["mouth_closed"]["rawCanvasCenter"][0], 6), round(saved["mouth_closed"]["rawCanvasCenter"][1], 6)]

    parts_spec = [
        ("back_hair", "Back Curly Hair (3-Step)", "后发卷发底层（三段摆锤）", "hair", 0, to_canvas_norm(512, 310, HW, HH, HEAD_BOX), 16, 14, None),
        ("arm_R", "Right Arm & Puff Sleeve", "右臂与灯笼袖（肩关节）", "body", 1, [round(375.0 / CANVAS_W, 6), round(455.0 / CANVAS_H, 6)], 10, 14, None),
        ("arm_L", "Left Arm & Puff Sleeve", "左臂与灯笼袖（肩关节）", "body", 2, [round(633.0 / CANVAS_W, 6), round(455.0 / CANVAS_H, 6)], 10, 14, None),
        ("body_inner", "Inner Blouse, Neck & Boots", "内搭躯干、高领与短靴", "body", 3, neck_pivot, 16, 36, None),
        ("neck_shadow", "Dynamic Chin Shadow", "动态下颌颈影", "body", 4, [0.5, round(344.0 / CANVAS_H, 6)], 6, 4, "body_inner"),
        ("skirt_petticoat", "Lace Petticoat Ruffle", "蕾丝裙撑衬裙（布料物理）", "body", 5, [0.5, round(980.0 / CANVAS_H, 6)], 14, 10, None),
        ("skirt_main", "Cream Filigree Pleated Skirt", "奶油色金纹百褶主裙摆", "body", 6, [0.5, round(660.0 / CANVAS_H, 6)], 16, 16, None),
        ("overskirt_R", "Right Layered Overskirt", "右侧棕橙金纹外裙片", "body", 7, [round(458.0 / CANVAS_W, 6), round(665.0 / CANVAS_H, 6)], 10, 14, None),
        ("overskirt_L", "Left Layered Overskirt", "左侧棕橙金纹外裙片", "body", 8, [round(550.0 / CANVAS_W, 6), round(665.0 / CANVAS_H, 6)], 10, 14, None),
        ("corset_waist", "Chocolate Gold-Button Corset", "深棕金扣束腰马甲", "body", 9, [0.5, round(610.0 / CANVAS_H, 6)], 12, 10, None),
        ("capelet", "Gold-Embroidered Capelet", "金纹蕾丝披肩斗篷", "body", 10, [0.5, round(410.0 / CANVAS_H, 6)], 14, 10, None),
        ("chest_jabot", "Tiered Ruffled Jabot", "胸前层叠荷叶边领饰", "body", 11, [0.5, round(425.0 / CANVAS_H, 6)], 8, 8, None),
        ("waist_sash", "Orange Flower Sash & Tassels", "腰间橙花长飘带与流苏", "accessory", 12, to_canvas_norm(500, 420, UW, UH, UPPER_BOX), 8, 16, None),
        ("skirt_bow_R", "Right Skirt Daisy Bow", "右裙侧雏菊蝴蝶结与流苏", "accessory", 13, [round(366.0 / CANVAS_W, 6), round(882.0 / CANVAS_H, 6)], 6, 10, None),
        ("skirt_bow_L", "Left Skirt Daisy Bow", "左裙侧雏菊蝴蝶结与流苏", "accessory", 14, [round(682.0 / CANVAS_W, 6), round(882.0 / CANVAS_H, 6)], 6, 10, None),
        ("neck_bow", "Chocolate Satin Neck Bow", "领口深棕缎面蝴蝶结", "accessory", 15, to_canvas_norm(432, 140, UW, UH, UPPER_BOX), 8, 8, None),
        ("neck_brooch", "Amber Gem Brooch (Glow)", "琥珀宝石胸针（流光）", "accessory", 16, to_canvas_norm(432, 140, UW, UH, UPPER_BOX), 4, 4, None),
        ("ear_R", "Right Ear (Rear Parallax)", "右耳（反视差景深）", "head", 17, to_canvas_norm(385, 480, HW, HH, HEAD_BOX), 4, 4, None),
        ("ear_L", "Left Ear (Rear Parallax)", "左耳（反视差景深）", "head", 18, to_canvas_norm(642, 480, HW, HH, HEAD_BOX), 4, 4, None),
        ("face_base", "Earless Face (4x4 Bezier)", "无耳脸部底模（四阶贝塞尔）", "head", 19, head_pivot, 14, 14, None),
        ("nose", "Nose (+2.5D Parallax)", "鼻尖（高景深视差）", "face", 20, saved["nose"]["rawCanvasCenter"], 2, 2, None),
        ("eye_R_sclera", "Right Sclera (Mask)", "右眼眼白（蒙版）", "face", 21, eye_R["center"], 8, 4, None),
        ("eye_L_sclera", "Left Sclera (Mask)", "左眼眼白（蒙版）", "face", 22, eye_L["center"], 8, 4, None),
        ("eye_R_iris", "Right Amber Iris (Jelly)", "右眼琥珀虹膜（果冻物理）", "face", 23, eye_R["center"], 6, 6, "eye_R_sclera"),
        ("eye_L_iris", "Left Amber Iris (Jelly)", "左眼琥珀虹膜（果冻物理）", "face", 24, eye_L["center"], 6, 6, "eye_L_sclera"),
        ("eye_R_highlight_sub", "Right Warm Sub-Sparkle", "右眼暖金次高光", "face", 25, eye_R["center"], 4, 4, "eye_R_sclera"),
        ("eye_L_highlight_sub", "Left Warm Sub-Sparkle", "左眼暖金次高光", "face", 26, eye_L["center"], 4, 4, "eye_L_sclera"),
        ("eye_R_highlight_main", "Right Jelly Highlight", "右眼果冻主高光", "face", 27, eye_R["center"], 4, 4, "eye_R_sclera"),
        ("eye_L_highlight_main", "Left Jelly Highlight", "左眼果冻主高光", "face", 28, eye_L["center"], 4, 4, "eye_L_sclera"),
        ("eye_R_starry", "Right Golden Starry Eye", "右眼暖金星芒（星星眼）", "face", 29, eye_R["center"], 4, 4, "eye_R_sclera"),
        ("eye_L_starry", "Left Golden Starry Eye", "左眼暖金星芒（星星眼）", "face", 30, eye_L["center"], 4, 4, "eye_L_sclera"),
        ("eye_R_lashes_lower", "Right Lower Lash", "右眼下睫毛", "face", 31, eye_R["center"], 6, 2, None),
        ("eye_L_lashes_lower", "Left Lower Lash", "左眼下睫毛", "face", 32, eye_L["center"], 6, 2, None),
        ("eye_R_lashes_upper", "Right Upper Lash (Path)", "右眼上睫毛（路径变形）", "face", 33, eye_R["center"], 8, 4, None),
        ("eye_L_lashes_upper", "Left Upper Lash (Path)", "左眼上睫毛（路径变形）", "face", 34, eye_L["center"], 8, 4, None),
        ("eye_R_crease", "Right Double Eyelid", "右眼双眼皮褶皱", "face", 35, eye_R["center"], 6, 2, None),
        ("eye_L_crease", "Left Double Eyelid", "左眼双眼皮褶皱", "face", 36, eye_L["center"], 6, 2, None),
        ("eye_R_closed", "Right Closed Smile", "右眼微笑闭眼", "face", 37, eye_R["center"], 8, 4, None),
        ("eye_L_closed", "Left Closed Smile", "左眼微笑闭眼", "face", 38, eye_L["center"], 8, 4, None),
        ("mouth_cavity", "Mouth Cavity (Mask)", "口腔内壁（蒙版）", "face", 39, mouth_center, 8, 6, None),
        ("mouth_tongue", "Mouth Tongue", "舌头（蒙版裁剪）", "face", 40, mouth_center, 6, 4, "mouth_cavity"),
        ("mouth_teeth", "Upper Teeth", "上排牙齿（蒙版裁剪）", "face", 41, mouth_center, 6, 2, "mouth_cavity"),
        ("mouth_lip_open", "Open Lip Outline", "张口唇线（A/I/E）", "face", 42, mouth_center, 8, 6, None),
        ("mouth_pout", "Rounded Pout O/U", "嘟嘴圆唇（O/U 专用）", "face", 43, mouth_center, 6, 6, None),
        ("mouth_closed", "Closed Lip Line", "闭口微笑唇线", "face", 44, mouth_center, 8, 4, None),
        ("brow_R", "Right Eyebrow (Path)", "右眉毛（三点曲线）", "face", 45, saved["brow_R"]["rawCanvasCenter"], 8, 2, None),
        ("brow_L", "Left Eyebrow (Path)", "左眉毛（三点曲线）", "face", 46, saved["brow_L"]["rawCanvasCenter"], 8, 2, None),
        ("glasses_lens", "Eyeglasses Lens Glint", "眼镜片微光反射", "accessory", 47, to_canvas_norm(512, 450, HW, HH, HEAD_BOX), 8, 4, None),
        ("glasses_frame", "Round Eyeglasses Frame", "细框眼镜架（高视差）", "accessory", 48, to_canvas_norm(512, 450, HW, HH, HEAD_BOX), 10, 4, None),
        ("hair_side_R", "Right Side Curls (3-Step)", "右侧蓬松卷发（三段摆）", "hair", 49, to_canvas_norm(370, 260, HW, HH, HEAD_BOX), 10, 14, None),
        ("hair_side_L", "Left Side Curls (3-Step)", "左侧蓬松卷发（三段摆）", "hair", 50, to_canvas_norm(655, 260, HW, HH, HEAD_BOX), 10, 14, None),
        ("hair_bangs", "Crown & Forehead Curls", "头顶卷发冠与前刘海", "hair", 51, to_canvas_norm(512, 185, HW, HH, HEAD_BOX), 14, 12, None),
        ("ahoge", "Bouncy Top Curl Ahoge", "顶部高弹卷翘呆毛", "hair", 52, to_canvas_norm(486, 136, HW, HH, HEAD_BOX), 6, 6, None),
        ("flower_hairclip", "Golden Daisy Hairclip", "发间金黄雏菊发饰", "accessory", 53, saved["flower_hairclip"]["rawCanvasCenter"], 6, 6, None),
    ]

    parts = []
    for pid, name_en, name_zh, group, z_idx, pivot, cols, rows, clip_by in parts_spec:
        s = saved[pid]
        entry = {
            "id": pid,
            "name": name_en,
            "nameZh": name_zh,
            "group": group,
            "zIndex": z_idx,
            "pivot": pivot,
            "meshCols": cols,
            "meshRows": rows,
            "src": s["src"],
            "bounds": s["bounds"],
            "visible": True,
            "opacity": 1,
        }
        if clip_by:
            entry["clipBy"] = clip_by
        parts.append(entry)

    manifest = {
        "modelName": "Ginger Daisy · 54-Part NB3 Live2D",
        "version": "3.0.0-nb3-54parts-v2",
        "canvasWidth": CANVAS_W,
        "canvasHeight": CANVAS_H,
        "headPivot": head_pivot,
        "neckPivot": neck_pivot,
        "eyeLCenter": eye_L["center"],
        "eyeRCenter": eye_R["center"],
        "mouthCenter": mouth_center,
        "parts": parts,
    }

    with open(os.path.join(OUT_MODEL_DIR, "rig.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"Successfully exported {len(parts)} zero-halo HD Live2D parts and rig.json!")

    # --- Verification Composites ---
    part_by_id = {p["id"]: p for p in parts}
    neutral_ids = [
        "back_hair", "skirt_petticoat", "arm_R", "arm_L", "body_inner", "neck_shadow",
        "skirt_main", "overskirt_R", "overskirt_L", "corset_waist", "capelet",
        "chest_jabot", "waist_sash", "skirt_bow_R", "skirt_bow_L", "neck_bow", "neck_brooch",
        "ear_R", "ear_L", "face_base", "nose",
        "eye_R_sclera", "eye_L_sclera", "eye_R_iris", "eye_L_iris",
        "eye_R_highlight_sub", "eye_L_highlight_sub", "eye_R_highlight_main", "eye_L_highlight_main",
        "eye_R_lashes_lower", "eye_L_lashes_lower", "eye_R_lashes_upper", "eye_L_lashes_upper",
        "eye_R_crease", "eye_L_crease", "mouth_closed", "brow_R", "brow_L",
        "glasses_lens", "glasses_frame",
        "hair_side_R", "hair_side_L", "hair_bangs", "ahoge", "flower_hairclip",
    ]
    happy_ids = [
        "back_hair", "skirt_petticoat", "arm_R", "arm_L", "body_inner", "neck_shadow",
        "skirt_main", "overskirt_R", "overskirt_L", "corset_waist", "capelet",
        "chest_jabot", "waist_sash", "skirt_bow_R", "skirt_bow_L", "neck_bow", "neck_brooch",
        "ear_R", "ear_L", "face_base", "nose",
        "eye_R_closed", "eye_L_closed",
        "mouth_cavity", "mouth_tongue", "mouth_teeth", "mouth_lip_open",
        "brow_R", "brow_L", "glasses_lens", "glasses_frame",
        "hair_side_R", "hair_side_L", "hair_bangs", "ahoge", "flower_hairclip",
    ]
    starry_ids = [
        "back_hair", "skirt_petticoat", "arm_R", "arm_L", "body_inner", "neck_shadow",
        "skirt_main", "overskirt_R", "overskirt_L", "corset_waist", "capelet",
        "chest_jabot", "waist_sash", "skirt_bow_R", "skirt_bow_L", "neck_bow", "neck_brooch",
        "ear_R", "ear_L", "face_base", "nose",
        "eye_R_sclera", "eye_L_sclera", "eye_R_iris", "eye_L_iris",
        "eye_R_starry", "eye_L_starry",
        "eye_R_lashes_lower", "eye_L_lashes_lower", "eye_R_lashes_upper", "eye_L_lashes_upper",
        "eye_R_crease", "eye_L_crease", "mouth_pout", "brow_R", "brow_L",
        "glasses_lens", "glasses_frame",
        "hair_side_R", "hair_side_L", "hair_bangs", "ahoge", "flower_hairclip",
    ]

    p1 = Image.new("RGBA", (CANVAS_W, CANVAS_H), (242, 245, 250, 255))
    p1.alpha_composite(Image.fromarray(master_full_rgba))

    p2 = Image.new("RGBA", (CANVAS_W, CANVAS_H), (242, 245, 250, 255))
    for pid in neutral_ids:
        composite_part_on_canvas(p2, part_by_id[pid])

    p3 = Image.new("RGBA", (CANVAS_W, CANVAS_H), (22, 28, 42, 255))
    for pid in starry_ids:
        sx = 14.0 if pid == "waist_sash" else (-10.0 if pid == "overskirt_R" else (10.0 if pid == "overskirt_L" else 0.0))
        composite_part_on_canvas(p3, part_by_id[pid], shift_x=sx)

    p4 = Image.new("RGBA", (CANVAS_W, CANVAS_H), (242, 245, 250, 255))
    for pid in happy_ids:
        composite_part_on_canvas(p4, part_by_id[pid])

    full_comp = Image.new("RGBA", (CANVAS_W * 3, CANVAS_H))
    full_comp.paste(p1, (0, 0))
    full_comp.paste(p2, (CANVAS_W, 0))
    full_comp.paste(p3, (CANVAS_W * 2, 0))
    full_comp.resize((1512, 896), Image.LANCZOS).save(os.path.join(SCRATCH_DIR, "verify_54_full_v2.png"))

    hb = (int(HEAD_BOX["x"]), int(HEAD_BOX["y"]), int(HEAD_BOX["x"] + HEAD_BOX["w"]), int(HEAD_BOX["y"] + HEAD_BOX["h"]))
    head_strip = Image.new("RGBA", (480 * 4, 480))
    head_strip.paste(p1.crop(hb), (0, 0))
    head_strip.paste(p2.crop(hb), (480, 0))
    head_strip.paste(p4.crop(hb), (960, 0))
    head_strip.paste(p3.crop(hb), (1440, 0))
    head_strip.save(os.path.join(SCRATCH_DIR, "verify_54_head_v2.png"))

    # Also save 3x zoomed eye-layer breakdown verification strip
    mh_crop = Image.fromarray(master_head_rgba).crop((395, 415, 505, 470))
    fn_crop = Image.fromarray(h_feat).crop((395, 415, 505, 470))
    eye_layers = [
        ("sclera", eye_R["sclera"]),
        ("iris", eye_R["iris"]),
        ("lashes_upper", eye_R["lashes_upper"]),
        ("lashes_lower", eye_R["lashes_lower"]),
        ("crease", eye_R["crease"]),
        ("hl_main", eye_R["hl_main"]),
        ("hl_sub", eye_R["hl_sub"]),
    ]
    tiles = [mh_crop, fn_crop]
    for _, arr_l in eye_layers:
        bg = Image.new("RGBA", (110, 55), (242, 224, 212, 255))
        bg.alpha_composite(Image.fromarray(arr_l).crop((395, 415, 505, 470)))
        tiles.append(bg)
    # Final tile: assembled eye over clean skin!
    asm = Image.new("RGBA", (110, 55), (242, 224, 212, 255))
    for _, arr_l in [
        ("sclera", eye_R["sclera"]),
        ("iris", eye_R["iris"]),
        ("hl_sub", eye_R["hl_sub"]),
        ("hl_main", eye_R["hl_main"]),
        ("lashes_lower", eye_R["lashes_lower"]),
        ("lashes_upper", eye_R["lashes_upper"]),
        ("crease", eye_R["crease"]),
    ]:
        asm.alpha_composite(Image.fromarray(arr_l).crop((395, 415, 505, 470)))
    tiles.append(asm)

    estrip = Image.new("RGBA", (110 * len(tiles), 55))
    for i, t in enumerate(tiles):
        estrip.paste(t, (i * 110, 0))
    estrip.resize((estrip.width * 3, estrip.height * 3), Image.NEAREST).save(os.path.join(SCRATCH_DIR, "debug_eye_layers_v2.png"))


if __name__ == "__main__":
    main()
