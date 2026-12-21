"""Minimal PNG reader — 8-bit, non-interlaced, greyscale/RGB/RGBA.

Pairs with pyrite_viz's writer. zlib is stdlib, so the only thing PNG really
asks of us is undoing the per-scanline filters, which is the whole of _unfilter
below. That is enough to read what gdk-pixbuf-thumbnailer emits, which is how
JPEGs get in without a third-party decoder.
"""
import struct, subprocess, zlib
import numpy as np

_BPP = {0: 1, 2: 3, 4: 2, 6: 4}       # colour type -> bytes per pixel


def _paeth(a, b, c):
    p = a + b - c
    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    return b if pb <= pc else c


def _unfilter(raw, w, h, bpp):
    """raw is the decompressed stream: each row is a filter byte then w*bpp bytes."""
    stride = w * bpp
    out = bytearray(h * stride)
    prev = bytearray(stride)                       # row -1 is all zeros
    pos = 0
    for y in range(h):
        ft = raw[pos]; pos += 1
        line = bytearray(raw[pos:pos + stride]); pos += stride

        if ft == 0:
            pass
        elif ft == 2:                              # Up: vectorisable
            a = np.frombuffer(bytes(line), np.uint8) + np.frombuffer(bytes(prev), np.uint8)
            line = bytearray(a.astype(np.uint8).tobytes())
        elif ft == 1:                              # Sub
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 0xFF
        elif ft == 3:                              # Average
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ft == 4:                              # Paeth
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                ul = prev[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + _paeth(left, prev[i], ul)) & 0xFF
        else:
            raise ValueError(f"bad PNG filter type {ft}")

        out[y * stride:(y + 1) * stride] = line
        prev = line
    return out


def read_png(path):
    """-> HxWx3 uint8 (alpha dropped, greyscale expanded)."""
    d = open(path, "rb").read()
    if d[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path}: not a PNG")
    w, h, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", d[16:29])
    if depth != 8 or interlace != 0 or ctype not in _BPP:
        raise ValueError(f"{path}: unsupported (depth={depth} type={ctype} interlace={interlace})")

    i, idat = 8, []
    while i < len(d):
        ln, = struct.unpack(">I", d[i:i + 4])
        if d[i + 4:i + 8] == b"IDAT":
            idat.append(d[i + 8:i + 8 + ln])
        i += 12 + ln

    bpp = _BPP[ctype]
    flat = _unfilter(zlib.decompress(b"".join(idat)), w, h, bpp)
    a = np.frombuffer(bytes(flat), np.uint8).reshape(h, w, bpp)
    if ctype == 0:
        return np.repeat(a, 3, axis=2)
    if ctype == 4:
        return np.repeat(a[:, :, :1], 3, axis=2)
    return a[:, :, :3]                              # RGB, or RGBA with A dropped


def read_jpeg(path, box=96, tmp="/tmp/_pyrite_decode.png"):
    """JPEG -> HxWx3 uint8, via gdk-pixbuf-thumbnailer (no Python image lib needed).

    `box` bounds the LONG side and aspect ratio is preserved, so the short side
    comes back smaller — the caller is responsible for cropping to square.
    """
    subprocess.run(["gdk-pixbuf-thumbnailer", "-s", str(box), str(path), tmp],
                   check=True, capture_output=True)
    return read_png(tmp)
