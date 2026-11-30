"""
Turn a zip that holds a bare Zarr v2 array (a .zarray and its chunks, no group) into
an OME-Zarr the rest of the pipeline and the viewer can use.

Some datasets ship segmentations this way (e.g. SPARC dataset 692). Without a group
there are no multiscales, so nothing downstream could read them, and with a single
full-resolution level the viewer and thumbnail would have to read the whole volume.

wrap_bare_array():
  1. moves the array to level "0" of a new group at the output root,
  2. builds smaller levels by taking every other voxel (no averaging, so label
     values in a segmentation stay exact),
  3. writes .zgroup and .zattrs with OME-Zarr 0.4 multiscales.
The result is still Zarr v2; the existing v2 -> v3 conversion and omero step follow.

Physical size: a bare array has none. VOXEL_SIZE_UM (one number, or one per spatial
axis in z,y,x order) sets it in micrometers. Without it the axes get no unit and the
scale is in voxels, so viewers don't claim a physical size.
"""

import json
import logging
import os
import shutil

import numcodecs
import numpy as np
import zarr
from zarr.storage import LocalStore

log = logging.getLogger(__name__)

# Axis names by number of dimensions (OME-Zarr order: slowest first)
AXES_BY_NDIM = {2: ["y", "x"], 3: ["z", "y", "x"], 4: ["c", "z", "y", "x"]}
# Stop adding levels once Y and X are both at most this many voxels
MIN_XY = 256
MAX_LEVELS = 8
# Voxels read per slab while downsampling (~512 MB of uint8)
SLAB_VOXELS = 512 * 1024 * 1024


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def _write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def find_bare_array(output_dir: str) -> str | None:
    """The one bare v2 array directory in output_dir, or None.

    None when there is any group (.zgroup or zarr.json), or not exactly one .zarray.
    """
    arrays = []
    for root, _dirs, files in os.walk(output_dir):
        if ".zgroup" in files or "zarr.json" in files:
            return None
        if ".zarray" in files:
            arrays.append(root)
    return arrays[0] if len(arrays) == 1 else None


def parse_voxel_size(value: str | None, n_spatial: int) -> list[float] | None:
    """'11.4' -> [11.4]*n; '2.5,0.65,0.65' -> per axis (z,y,x order). None when unset."""
    if value is None or not str(value).strip():
        return None
    parts = [float(p) for p in str(value).replace(" ", "").split(",") if p]
    if len(parts) == 1:
        parts = parts * n_spatial
    if len(parts) != n_spatial or any(not p > 0 for p in parts):
        raise ValueError(
            f"VOXEL_SIZE_UM={value!r}: give one positive number, or {n_spatial} (z,y,x order)")
    return parts


def _halve_axes(shape, axes, voxel):
    """Which axes to halve for the next level: Y and X always (while > 1); Z too when
    its voxel isn't much longer than the XY voxel, so voxels stay near-cubic."""
    spatial = {a: i for i, a in enumerate(axes) if a in ("z", "y", "x")}
    halve = [False] * len(shape)
    for a in ("y", "x"):
        if a in spatial and shape[spatial[a]] > 1:
            halve[spatial[a]] = True
    if "z" in spatial and shape[spatial["z"]] > 1:
        zi, yi = spatial["z"], spatial.get("y")
        z_ok = voxel is None or yi is None or voxel[zi] <= 2 * voxel[yi]
        halve[zi] = z_ok
    return halve


def _downsample(src, dst_path, halve, chunks, compressor, has_channel):
    """Write src[::2 on halved axes] to a new v2 array at dst_path, slab by slab.

    Slabs run along the first spatial axis (per channel when there is a channel axis),
    so memory stays near SLAB_VOXELS whatever the volume size.
    """
    steps = [2 if h else 1 for h in halve]
    shape = tuple(-(-s // st) for s, st in zip(src.shape, steps))
    dst = zarr.create_array(
        store=LocalStore(dst_path), shape=shape, dtype=src.dtype, zarr_format=2,
        chunks=tuple(min(c, s) for c, s in zip(chunks, shape)),
        compressors=compressor, fill_value=src.fill_value,
    )
    ax = 1 if has_channel else 0
    row_voxels = int(np.prod(src.shape[ax + 1:])) * steps[ax]
    rows = max(dst.chunks[ax], (SLAB_VOXELS // max(row_voxels, 1)) // dst.chunks[ax] * dst.chunks[ax])
    for c in (range(shape[0]) if has_channel else [None]):
        for o0 in range(0, shape[ax], rows):
            o1 = min(shape[ax], o0 + rows)
            src_sel = (slice(o0 * steps[ax], o1 * steps[ax], steps[ax]),) + tuple(
                slice(None, None, st) for st in steps[ax + 1:])
            dst_sel = (slice(o0, o1),)
            if has_channel:
                src_sel, dst_sel = (c,) + src_sel, (c,) + dst_sel
            dst[dst_sel] = src[src_sel]
    return dst


def wrap_bare_array(output_dir: str, voxel_size_um: str | None = None, name: str = "") -> bool:
    """Make output_dir an OME-Zarr v2 group around its bare array. False if there's none.

    name: the image name for the multiscales (the archive's name without extension).
    """
    src_dir = find_bare_array(output_dir)
    if src_dir is None:
        return False
    zarray = _read_json(os.path.join(src_dir, ".zarray"))
    ndim = len(zarray["shape"])
    if ndim not in AXES_BY_NDIM:
        log.warning(f"Bare array with {ndim} dimensions; left as is (expected 2-4)")
        return False
    axes = AXES_BY_NDIM[ndim]
    spatial = [a for a in axes if a != "c"]
    voxel_list = parse_voxel_size(voxel_size_um, len(spatial))
    log.info(f"Bare Zarr array {zarray['shape']} {zarray['dtype']} at {src_dir}; wrapping as OME-Zarr "
             f"(axes {axes}, voxel size {voxel_list or 'not given, so scales are in voxels'})")

    # Move the array to <output_dir>/0 by way of a temporary name, since its own
    # chunk files or directories can be called "0".
    tmp = os.path.join(output_dir, ".level0-tmp")
    os.makedirs(tmp)
    for item in os.listdir(src_dir):
        if os.path.join(src_dir, item) != tmp:
            shutil.move(os.path.join(src_dir, item), os.path.join(tmp, item))
    if src_dir != output_dir:
        # Remove the now-empty folder chain the array came in
        cur = src_dir
        while cur != output_dir and not os.listdir(cur):
            os.rmdir(cur)
            cur = os.path.dirname(cur)
    level0 = os.path.join(output_dir, "0")
    os.rename(tmp, level0)

    # Per-axis voxel size, with 1 for the channel axis
    voxel = [1.0] * ndim
    if voxel_list:
        for a, v in zip(spatial, voxel_list):
            voxel[axes.index(a)] = v

    comp = zarray.get("compressor")
    compressor = numcodecs.get_codec(comp) if comp else None
    chunks = [1 if a == "c" else (64 if a == "z" else 256) for a in axes]

    levels = [{"path": "0", "scale": list(voxel)}]
    src = zarr.open_array(LocalStore(level0), mode="r", zarr_format=2)
    yx = [axes.index("y"), axes.index("x")]
    while max(src.shape[i] for i in yx) > MIN_XY and len(levels) < MAX_LEVELS:
        halve = _halve_axes(src.shape, axes, voxel if voxel_list else None)
        path = str(len(levels))
        dst = _downsample(src, os.path.join(output_dir, path), halve, chunks, compressor, "c" in axes)
        scale = [s * (2 if h else 1) for s, h in zip(levels[-1]["scale"], halve)]
        levels.append({"path": path, "scale": scale})
        log.info(f"  Level {path}: {list(dst.shape)}")
        src = dst

    axes_meta = []
    for a in axes:
        if a == "c":
            axes_meta.append({"name": "c", "type": "channel"})
        else:
            axes_meta.append({"name": a, "type": "space", **({"unit": "micrometer"} if voxel_list else {})})
    _write_json(os.path.join(output_dir, ".zgroup"), {"zarr_format": 2})
    _write_json(os.path.join(output_dir, ".zattrs"), {"multiscales": [{
        "version": "0.4",
        "name": name,
        "axes": axes_meta,
        "datasets": [{"path": lv["path"], "coordinateTransformations": [{"type": "scale", "scale": lv["scale"]}]}
                     for lv in levels],
        "type": "nearest",
        "metadata": {
            "description": "Wrapped from a bare Zarr array by processor-unzip; lower levels take every other voxel",
            **({"voxel_size_um": voxel_list} if voxel_list else {}),
        },
    }]})
    log.info(f"  Wrote OME-Zarr group with {len(levels)} levels")
    return True
