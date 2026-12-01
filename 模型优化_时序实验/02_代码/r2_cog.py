"""轻量级远端 COG 窗口读取（不依赖 GDAL 的网络栈）。

背景：本机受限沙箱下 GDAL 的 schannel 无法初始化；放宽权限后虽可读，但同一 AOI
窗口需要 90-150 s，远超实测 850 KB/s 的链路能力。因此改为自行解析 TIFF IFD、
按 tile 一次性 HTTP Range 取回、zlib 解压，再交给 rasterio 做本地重投影。

支持范围：Sentinel-2 L2A COG / ESA WorldCover COG 常见情形
（tiled、deflate 或 none、predictor 1/2、单波段、GeoTIFF 标签或 geokeys）。
"""
from __future__ import annotations

import time
import urllib.request
import zlib
from dataclasses import dataclass, field

import numpy as np
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.warp import transform_bounds

UA = {"User-Agent": "Mozilla/5.0 (farmland-round2)"}


class HTTPRangeFile:
    """带块缓存的只读 HTTP 文件对象（tifffile 可接受）。"""

    def __init__(self, url: str, block: int = 1 << 20, timeout: int = 60):
        self.url = url
        self.block = block
        self.timeout = timeout
        self.cache: dict[int, bytes] = {}
        self.pos = 0
        self.nreq = 0
        self.nbytes = 0
        rq = urllib.request.Request(url, method="HEAD", headers=UA)
        with urllib.request.urlopen(rq, timeout=timeout) as r:
            self.size = int(r.headers["Content-Length"])

    def _range(self, start: int, end: int) -> bytes:
        rq = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={start}-{end - 1}"})
        with urllib.request.urlopen(rq, timeout=self.timeout) as r:
            data = r.read()
        self.nreq += 1
        self.nbytes += len(data)
        if len(data) != end - start:
            raise IOError(f"short read {len(data)} != {end - start}")
        return data

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = max(0, self.size - self.pos)
        out = self.readat(self.pos, n)
        self.pos += len(out)
        return out

    def readat(self, offset: int, length: int) -> bytes:
        end = min(offset + length, self.size)
        if end <= offset:
            return b""
        b0, b1 = offset // self.block, (end - 1) // self.block
        parts = []
        for b in range(b0, b1 + 1):
            if b not in self.cache:
                self.cache[b] = self._range(b * self.block, min((b + 1) * self.block, self.size))
            parts.append(self.cache[b])
        buf = b"".join(parts)
        off = offset - b0 * self.block
        return buf[off:off + length]

    def direct(self, offset: int, length: int) -> bytes:
        return self._range(offset, offset + length)

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readable(self):
        return True

    def seekable(self):
        return True

    def close(self):
        self.cache.clear()


@dataclass
class COGInfo:
    width: int
    height: int
    dtype: np.dtype
    tile_w: int
    tile_h: int
    transform: Affine
    crs: CRS | None
    nodata: float | None
    compression: int
    predictor: int


@dataclass
class ReadStats:
    requests: int = 0
    bytes: int = 0
    tiles: int = 0
    scale: float = 1.0
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)


def _geokeys(tags) -> dict:
    out = {}
    if "GeoKeyDirectoryTag" not in tags:
        return out
    v = tags["GeoKeyDirectoryTag"].value
    n = int(v[3])
    for i in range(n):
        base = 4 + 4 * i
        key, loc, _cnt, off = v[base], v[base + 1], v[base + 2], v[base + 3]
        if loc == 0:
            out[int(key)] = int(off)
    return out


def open_cog(url: str):
    import tifffile
    f = HTTPRangeFile(url)
    tif = tifffile.TiffFile(f)
    page = tif.pages[0]
    tags = page.tags
    if not page.is_tiled:
        raise NotImplementedError("仅支持 tiled COG")
    sc = tags["ModelPixelScaleTag"].value
    sx, sy = float(sc[0]), float(sc[1])
    tp = tags["ModelTiepointTag"].value
    i, j, _, x, y, _ = tp[:6]
    tf = Affine(sx, 0.0, x - i * sx, 0.0, -sy, y + j * sy)
    gk = _geokeys(tags)
    epsg = gk.get(3072) or gk.get(2048)
    comp = int(page.compression) if page.compression is not None else 1
    pred = int(tags["Predictor"].value) if "Predictor" in tags else 1
    nod = None
    if "GDAL_NODATA" in tags:
        try:
            nod = float(str(tags["GDAL_NODATA"].value).strip("\x00 "))
        except Exception:
            nod = None
    info = COGInfo(width=int(page.imagewidth), height=int(page.imagelength),
                   dtype=np.dtype(page.dtype), tile_w=int(page.tilewidth),
                   tile_h=int(page.tilelength), transform=tf,
                   crs=CRS.from_epsg(int(epsg)) if epsg else None, nodata=nod,
                   compression=comp, predictor=pred)
    return f, tif, page, info


def _all_levels(tif, page):
    cands = [page]
    try:
        if page.pages:
            cands += list(page.pages)
    except Exception:
        pass
    cands += list(tif.pages[1:])
    return cands


def _pick_level(tif, page, decim: float):
    """挑选降采样不小于 decim 且最精细的金字塔层级（decim<=1 用全分辨率）。"""
    W0 = int(page.imagewidth)
    if decim <= 1.0:
        return page
    best, best_scale = page, 1.0
    for p in _all_levels(tif, page)[1:]:
        w = int(p.imagewidth)
        if w <= 0 or w >= W0:
            continue
        s = W0 / w
        if s >= decim * 0.999 and s < best_scale:
            best, best_scale = p, s
    return best


def _decode_tile(raw: bytes, dtype: np.dtype, tw: int, th: int, predictor: int,
                 compression: int) -> np.ndarray:
    if compression in (8, 32946, 50000):
        try:
            buf = zlib.decompress(raw)
        except zlib.error:
            buf = zlib.decompressobj().decompress(raw)
    elif compression == 1:
        buf = raw
    else:
        raise NotImplementedError(f"compression={compression}")
    arr = np.frombuffer(buf, dtype=dtype)
    need = tw * th
    if arr.size < need:
        arr = np.pad(arr, (0, need - arr.size))
    arr = arr[:need].reshape(th, tw).copy()
    if predictor == 2:
        arr = np.cumsum(arr.astype(np.int64), axis=1, dtype=np.int64).astype(dtype)
    elif predictor == 3:
        arr = np.cumsum(arr.astype(np.int64), axis=0, dtype=np.int64).astype(dtype)
    return arr


def read_window(url: str, row0: int, row1: int, col0: int, col1: int, decim: float = 1.0,
                info_cached=None, page_cached=None, tif_cached=None, f_cached=None):
    """按源像元窗口读取（可指定降采样倍数）。返回 (数组, 变换, COGInfo, ReadStats)。"""
    t_start = time.time()
    if info_cached is None:
        f, tif, page, info = open_cog(url)
    else:
        f, tif, page, info = f_cached, tif_cached, page_cached, info_cached
    base_w = info.width
    pg = _pick_level(tif, page, decim)
    scale = base_w / int(pg.imagewidth)
    tw, th = int(pg.tilewidth), int(pg.tilelength)
    W, H = int(pg.imagewidth), int(pg.imagelength)
    r0 = max(0, min(int(np.floor(row0 / scale)), H))
    r1 = max(0, min(int(np.ceil(row1 / scale)), H))
    c0 = max(0, min(int(np.floor(col0 / scale)), W))
    c1 = max(0, min(int(np.ceil(col1 / scale)), W))
    if r1 <= r0 or c1 <= c0:
        raise ValueError(f"空窗口 rows=({r0},{r1}) cols=({c0},{c1}) 栅格 {W}x{H} scale={scale}")
    tcols = (W + tw - 1) // tw
    out = np.zeros((r1 - r0, c1 - c0), dtype=info.dtype)
    st = ReadStats(scale=scale)
    for tr in range(r0 // th, (r1 - 1) // th + 1):
        for tc in range(c0 // tw, (c1 - 1) // tw + 1):
            idx = tr * tcols + tc
            if idx >= len(pg.dataoffsets):
                continue
            off, cnt = int(pg.dataoffsets[idx]), int(pg.databytecounts[idx])
            if cnt <= 0:
                continue
            tile = _decode_tile(f.direct(off, cnt), info.dtype, tw, th,
                                info.predictor, info.compression)
            st.tiles += 1
            y0, x0 = tr * th, tc * tw
            ya, yb = max(r0, y0), min(r1, y0 + th)
            xa, xb = max(c0, x0), min(c1, x0 + tw)
            out[ya - r0:yb - r0, xa - c0:xb - c0] = tile[ya - y0:yb - y0, xa - x0:xb - x0]
    tf = Affine(info.transform.a / scale, 0.0, info.transform.c,
                0.0, info.transform.e / scale, info.transform.f) * Affine.translation(c0, r0)
    st.requests, st.bytes = f.nreq, f.nbytes
    st.seconds = time.time() - t_start
    f.close()
    return out, tf, info, st


def read_bbox(url: str, dst_crs, bbox, decim: float = 1.0, margin_px: int = 2):
    """按目标 CRS 下的 bbox 读取。返回 (数组, 该数组的 Affine, COGInfo, ReadStats)。"""
    f, tif, page, info = open_cog(url)
    if info.crs is None:
        f.close()
        raise ValueError("COG 缺少 CRS")
    sb = transform_bounds(dst_crs, info.crs, bbox[0], bbox[1], bbox[2], bbox[3], densify_pts=21)
    tf = info.transform
    col0 = int(np.floor((sb[0] - tf.c) / tf.a)) - margin_px
    col1 = int(np.ceil((sb[2] - tf.c) / tf.a)) + margin_px
    row0 = int(np.floor((sb[3] - tf.f) / tf.e)) - margin_px
    row1 = int(np.ceil((sb[1] - tf.f) / tf.e)) + margin_px
    return read_window(url, row0, row1, col0, col1, decim,
                       info_cached=info, page_cached=page, tif_cached=tif, f_cached=f)
