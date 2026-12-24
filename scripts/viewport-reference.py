"""Independent NumPy reference for the pinned OIDN 3 Viewport weights.

Run from the repository root with Python 3.11+ and NumPy. Use small image
fixtures: the reference materializes every integer convolution and head.
"""

import argparse
import math
import struct

import numpy as np


def read_tza(path):
    with open(path, "rb") as stream:
        blob = stream.read()
    magic, major, _, table = struct.unpack_from("<HBBQ", blob)
    if (magic, major) != (0x41D7, 3):
        raise ValueError("expected TZA v3")
    count, = struct.unpack_from("<I", blob, table)
    cursor = table + 4
    weights = {}
    for _ in range(count):
        length, = struct.unpack_from("<H", blob, cursor)
        cursor += 2
        name = blob[cursor:cursor + length].decode()
        cursor += length
        rank = blob[cursor]
        cursor += 1
        shape = struct.unpack_from(f"<{rank}I", blob, cursor)
        cursor += 5 * rank
        dtype, compression, offset, size = struct.unpack_from("<cBQQ", blob, cursor)
        cursor += 18
        if compression:
            raise ValueError(f"compressed tensor {name}")
        dt = {b"f": "<f4", b"h": "<f2", b"b": "i1", b"B": "u1"}[dtype]
        weights[name] = np.frombuffer(blob[offset:offset + size], dtype=dt).reshape(shape)
    return weights


def half(x):
    return np.asarray(x, dtype=np.float16).astype(np.float32)


def pu(x, exposure):
    a, b, c, d = 1412.83765, 1.64593172, .431384981, -.00294139609
    e, f, g = .192653254, .00626026094, .998620152
    x = np.clip(np.nan_to_num(x * exposure), 0, np.finfo(np.float32).max)
    curve = np.where(x <= 1.57945760e-6, a * x,
                     np.where(x <= .0322087631, b * x ** c + d, e * np.log(x + f) + g))
    return curve / (e * np.log(65504 + f) + g)


CODES = np.array([
    (code & 15) / 32 if code < 16 else (1 + (code & 15) / 16) * 2 ** ((code >> 4) - 2)
    for code in range(128)
], dtype=np.float32)


def e3m4(x):
    """Round to the nearest representable value, choosing an even code on ties."""
    magnitude = np.abs(x / 32)
    high = np.minimum(127, np.searchsorted(CODES, magnitude))
    low = np.maximum(0, high - 1)
    dlo, dhi = magnitude - CODES[low], CODES[high] - magnitude
    choose_low = (dlo < dhi) | ((dlo == dhi) & (low % 2 == 0))
    return np.copysign(CODES[np.where(choose_low, low, high)], x)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def softmax(x):
    result = np.exp(x - x.max(axis=-1, keepdims=True))
    return result / result.sum(axis=-1, keepdims=True)


def quantized(weights, name, x, capture, residual=None, head=False):
    w = weights[name + ".weight"].astype(np.int32)
    x = x.astype(np.int32)
    _, _, kh, kw = w.shape
    if kh == kw == 1:
        acc = x @ w[:, :, 0, 0].T
    else:
        h, width, _ = x.shape
        p = np.pad(x, ((kh // 2, kh // 2), (kw // 2, kw // 2), (0, 0)))
        acc = np.zeros((h, width, w.shape[0]), dtype=np.int32)
        for y in range(kh):
            for col in range(kw):
                acc += p[y:y + h, col:col + width] @ w[:, :, y, col].T
    value = acc.astype(np.float32) * weights[name + ".scale"] + weights[name + ".bias"]
    if residual is not None:
        value += residual * weights[name + ".residual_scale"]
    if head:
        result = e3m4(value)
    else:
        result = np.clip(np.rint(value), 0, 255).astype(np.uint8)
    if capture is not None:
        capture[name + ".acc"] = acc
        capture[name] = result
    return result


def network(weights, x, capture):
    first = weights["embed.conv_a.weight"][:, :, 0, 0].astype(np.float32)
    second = weights["embed.conv_b.weight"][:, :, 0, 0].astype(np.float32)
    middle = half(np.maximum(half(x) @ first.T + weights["embed.conv_a.bias"], 0))
    embedded = np.clip(np.rint(middle @ second.T + weights["embed.conv_b.bias"]), 0, 255).astype(np.uint8)
    h, w, c = embedded.shape
    x = embedded.reshape(h // 2, 2, w // 2, 2, c).transpose(0, 2, 4, 1, 3).reshape(h // 2, w // 2, c * 4)
    if capture is not None:
        capture["embed"] = x
    skip = [x]
    prediction = {}
    for block in ("enc0", "enc1", "enc2", "enc3", "enc4a", "enc4b", "dec3", "dec2", "dec1", "dec0"):
        if block.startswith("dec"):
            x = np.minimum(255, x.repeat(2, 0).repeat(2, 1).astype(np.uint16) + skip.pop())
        stem = quantized(weights, block + ".spat_conv", x, capture)
        x = stem
        if block + ".expd_conv.weight" in weights:
            x = quantized(weights, block + ".expd_conv", x, capture)
        if block + ".proj_conv.weight" in weights:
            x = quantized(weights, block + ".proj_conv", x, capture, residual=stem)
        if block in ("enc0", "enc1", "enc2", "enc3"):
            h, w, c = x.shape
            x = x.reshape(h // 2, 2, w // 2, 2, c).max(axis=(1, 3))
            if block != "enc3":
                skip.append(x)
        if block.startswith("dec") or block == "enc4b":
            level = 4 if block == "enc4b" else int(block[-1])
            head = quantized(weights, block + ".fe_conv", x, capture, head=True)
            h, w, c = head.shape
            prediction[level] = head.reshape(h, w, c // 4, 2, 2).transpose(0, 3, 1, 4, 2).reshape(h * 2, w * 2, c // 4)
    return prediction


def exposure_for(color, previous):
    h, w = color.shape[:2]
    nx, ny = math.ceil(w / 16), math.ceil(h / 16)
    rgb = color[..., np.minimum(np.arange(3), color.shape[2] - 1)]
    lum = np.clip(np.nan_to_num(rgb), 0, None) @ np.array([.212671, .71516, .072169], dtype=np.float32)
    bins = [lum[y * h // ny:(y + 1) * h // ny, x * w // nx:(x + 1) * w // nx].mean()
            for y in range(ny) for x in range(nx)]
    logs = [np.log2(v) for v in bins if v > 1e-8]
    if not logs:
        return previous or 1
    value = .18 / (2 ** np.mean(logs))
    return value if previous is None else 1 / (.05 / value + .95 / previous)


def gather(surface, x, y, zero=False):
    h, w = surface.shape[:2]
    value = surface[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)]
    if zero:
        mask = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        if value.ndim > mask.ndim:
            mask = mask[..., None]
        value = np.where(mask, value, 0)
    return value


def geometry(depth, motion, previous, jitter, previous_jitter, scale, threshold):
    max_float = np.finfo(np.float32).max
    depth = np.where((depth > 0) & (depth < max_float), depth, max_float)
    y, x = np.indices(depth.shape)
    nearest = depth.copy()
    dilation = motion[..., :2].copy()
    dz = np.nan_to_num(motion[..., 2])
    projected = np.minimum(depth + dz, max_float)
    for j in range(-1, 2):
        for i in range(-1, 2):
            d = gather(depth, x + i, y + j)
            m = gather(motion, x + i, y + j)
            dilation = np.where((d < nearest)[..., None], m[..., :2], dilation)
            nearest = np.minimum(nearest, d)
            projected = np.minimum(projected, d + np.nan_to_num(m[..., 2]))
    slope = (depth - nearest) / np.maximum(depth, np.finfo(np.float32).tiny)
    dtype = np.float32
    with np.errstate(invalid="ignore"):
        scaled = np.clip(np.nan_to_num(dilation * np.array(scale, dtype=dtype)), -65504, 65504)
    if previous is None:
        return nearest, half(scaled), half(slope), np.zeros_like(depth)
    pos_x, pos_y = [pos.astype(dtype) + scaled[..., axis] + np.float32(previous_jitter[axis] - jitter[axis])
                    for axis, pos in enumerate((x, y))]
    ix, iy = np.floor(pos_x).astype(int), np.floor(pos_y).astype(int)
    fx, fy = pos_x - ix.astype(dtype), pos_y - iy.astype(dtype)
    visible = np.zeros_like(depth)
    for dy in range(2):
        for dx in range(2):
            px, py = ix + dx, iy + dy
            old = gather(previous, px, py)
            valid = (px >= 0) & (px < depth.shape[1]) & (py >= 0) & (py < depth.shape[0])
            visible += ((np.abs((projected - old) / np.maximum(old, 1e-7)) < threshold) & valid) * (
                fx if dx else 1 - fx) * (fy if dy else 1 - fy)
    return nearest, half(scaled), half(slope), half(visible)


def warp(surface, x, y):
    def weights(t):
        return [t * (-.5 + t * (1 - .5 * t)), 1 + t * t * (-2.5 + 1.5 * t),
                t * (.5 + t * (2 - 1.5 * t)), t * t * (-.5 + .5 * t)]

    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    wx, wy = weights(x - ix.astype(np.float32)), weights(y - iy.astype(np.float32))
    taps = [[gather(surface, ix + a - 1, iy + b - 1, zero=True) for a in range(4)] for b in range(4)]
    result = sum(taps[b][a] * (wy[b] * wx[a])[..., None] for b in range(4) for a in range(4))
    central = [taps[b][a] for b in (1, 2) for a in (1, 2)]
    return np.clip(result, np.minimum.reduce(central), np.maximum.reduce(central))


def apply_filter(image, weights, k):
    y, x = np.indices(image.shape[:2])
    return sum(gather(image, x + j - k // 2, y + i - k // 2) * weights[..., i * k + j, None]
               for i in range(k) for j in range(k))


def reference(weights, images, out_size, jitter=(0, 0), exposure=None, previous=None, capture=None):
    color = images["color"]
    iw, ih = color.shape[1], color.shape[0]
    w, h = out_size
    temporal = "accum_scale" in weights
    k = 3 if temporal else 5
    if exposure is None:
        exposure = exposure_for(color, previous["auto_exposure"] if previous else None)
        auto = exposure
    else:
        auto = None
    scale = (1, 1) if previous else (0, 0)
    y, x = np.indices((h, w))
    xsrc = (x.astype(np.float32) + .5) * np.float32(iw / w) + np.float32(jitter[0] if temporal else 0)
    ysrc = (y.astype(np.float32) + .5) * np.float32(ih / h) + np.float32(jitter[1] if temporal else 0)
    ix, iy = np.floor(xsrc).astype(int), np.floor(ysrc).astype(int)
    c = gather(color, ix, iy)
    rgb = np.minimum(np.arange(3), c.shape[2] - 1)
    albedo = gather(images["diffuseAlbedo" if temporal else "albedo"], ix, iy)
    normal = gather(images["normal"], ix, iy)
    pieces = [pu(c[..., rgb], exposure), np.clip(albedo[..., np.minimum(np.arange(3), albedo.shape[2] - 1)], 0, 1)]
    next_state = {"jitter": jitter, "auto_exposure": auto}
    if temporal:
        motion = images["motion"]
        nearest, mv, slope, visibility = geometry(
            images["depth"][..., 0], motion, previous["depth"] if previous else None, jitter,
            previous["jitter"] if previous else (0, 0), scale, weights["disocclusion_threshold"][0])
        next_state["depth"] = nearest
        raw = gather(motion[..., :2], ix, iy) * np.asarray(scale, dtype=np.float32)
        upscale = np.array([w / iw, h / ih], dtype=np.float32)
        speed = np.linalg.norm(np.clip(raw, -65504, 65504) * upscale, axis=-1)
        mv = gather(mv, ix, iy) * upscale
        specular = gather(images["specularAlbedo"], ix, iy)
        warped_color = warp(previous["color"], x.astype(np.float32) + mv[..., 0], y.astype(np.float32) + mv[..., 1]) if previous else np.zeros_like(c)
        warped_hidden = warp(previous["hidden"], x.astype(np.float32) + mv[..., 0], y.astype(np.float32) + mv[..., 1]) if previous else np.zeros((h, w, 4), np.float32)
        pieces.extend([
            np.clip(specular[..., np.minimum(np.arange(3), specular.shape[2] - 1)], 0, 1),
            np.clip(normal, -1, 1) * .5 + .5, np.clip(gather(images["roughness"], ix, iy), 0, 1),
            gather(visibility, ix, iy)[..., None], gather(slope, ix, iy)[..., None],
            (xsrc - ix.astype(np.float32))[..., None], (ysrc - iy.astype(np.float32))[..., None],
            np.minimum(speed, 1)[..., None], np.minimum(speed / 64, 1)[..., None],
            pu(warped_color[..., rgb], exposure), warped_hidden,
        ])
    else:
        pieces.append(np.clip(normal, -1, 1) * .5 + .5)
    features = np.concatenate(pieces, axis=-1)
    ph, pw = math.ceil(h / 32) * 32, max(64, math.ceil(w / 32) * 32)
    padded = np.pad(features, ((0, ph - h), (0, pw - w), (0, 0)))
    heads = network(weights, padded, capture)
    clean = np.clip(np.nan_to_num(color), 0, 65504)
    if temporal:
        rec = heads[0][:h, :w, 14:]
        gate = sigmoid(rec[..., 5]) * (weights["accum_scale"][0] if previous else 0)
        new_hidden = sigmoid(rec[..., :4])
        next_state["hidden"] = half(new_hidden + (half(warped_hidden) - new_hidden) * (gate * sigmoid(rec[..., 4]))[..., None])
        taps = softmax(rec[..., 6:15])
        sampled = sum(gather(clean, ix + j - 1, iy + i - 1) * taps[..., i * 3 + j, None]
                      for i in range(3) for j in range(3))
        clean = sampled + (half(warped_color) - sampled) * (gate * sigmoid(rec[..., 15]))[..., None]
    pyramid = [half(np.pad(clean, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge"))]
    for _ in range(4):
        a = pyramid[-1]
        pyramid.append(half((a[::2, ::2] + a[::2, 1::2] + a[1::2, ::2] + a[1::2, 1::2]) * .25))
    result = None
    for level in reversed(range(5)):
        logits = heads[level]
        fine = apply_filter(pyramid[level], softmax(logits[..., :k * k]), k)
        if result is not None:
            y, x = np.indices(fine.shape[:2])
            qy, qx = (y - 1) // 2, (x - 1) // 2
            t = softmax(logits[..., k * k:k * k + 4])
            up = sum(gather(result, qx + dx, qy + dy) * t[..., 2 * dy + dx, None]
                     for dy in range(2) for dx in range(2))
            fine += (up - fine) * sigmoid(logits[..., k * k + 4, None])
        result = half(fine)
    next_state["color"] = result[:h, :w].copy()
    return np.maximum(next_state["color"], 0), next_state


def fixture():
    h, w = 7, 9
    seq = np.arange(w * h * 3)
    rgb = lambda a: np.broadcast_to(np.asarray(a, np.float32), (h, w, 3)).copy()
    one = lambda a: np.full((h, w, 1), a, dtype=np.float32)
    return dict(color=(.2 + 1.4 * ((seq * 7) % 19) / 18).astype(np.float32).reshape(h, w, 3),
                normal=rgb([0, 0, 1]), albedo=rgb(.3), diffuseAlbedo=rgb(.3), specularAlbedo=rgb(.07),
                roughness=one(.2), depth=one(2), motion=rgb([1, 0, 0]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("weights")
    cli.add_argument("output", help="NPZ destination")
    cli.add_argument("--capture", action="store_true", help="include integer accumulators and intermediate outputs")
    args = cli.parse_args()
    weights = read_tza(args.weights)
    temporal = "accum_scale" in weights
    shape = (19, 15) if temporal else (9, 7)
    intermediate = {} if args.capture else None
    first, state = reference(weights, fixture(), shape, jitter=(-.25, .25), capture=intermediate)
    second, _ = reference(weights, fixture(), shape, previous=state if temporal else None)
    np.savez_compressed(args.output, first=first, second=second, **(intermediate or {}))
    print("first", first.reshape(-1)[:9].tolist())
    print("second", second.reshape(-1)[:9].tolist())
