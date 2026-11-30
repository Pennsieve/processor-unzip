import json
import os
import zipfile

import numcodecs
import numpy as np
import pytest
import zarr
from zarr.storage import LocalStore

import processor.bare_array as bare_array
from processor.bare_array import find_bare_array, parse_voxel_size, wrap_bare_array
from processor.extractor import ArchiveExtractor


def _bare_array(path, data, chunks):
    """A bare Zarr v2 array (no group) like the SPARC 692 segmentations."""
    arr = zarr.create_array(
        store=LocalStore(path), shape=data.shape, dtype=data.dtype, chunks=chunks, zarr_format=2,
        compressors=numcodecs.Blosc(cname="lz4", clevel=5, shuffle=1), fill_value=0,
    )
    arr[...] = data
    return arr


def _labels(shape, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 6, size=shape, dtype=np.uint8)


def _zip_dir(src_dir, zip_path, prefix=""):
    with zipfile.ZipFile(zip_path, "w") as zf:
        for root, _dirs, files in os.walk(src_dir):
            for f in files:
                full = os.path.join(root, f)
                zf.write(full, os.path.join(prefix, os.path.relpath(full, src_dir)))


def _run(tmp_path, data, chunks, prefix="", voxel=None, name="SC001-SCL2-Segmentation.zarr.zip"):
    src = tmp_path / "src"
    _bare_array(str(src), data, chunks)
    inp, out = tmp_path / "input", tmp_path / "output"
    inp.mkdir()
    _zip_dir(str(src), str(inp / name), prefix)
    ArchiveExtractor(str(inp), str(out), voxel).process()
    return out


@pytest.fixture(autouse=True)
def small_levels(monkeypatch):
    # Small test volumes: stop at 16 px and use tiny slabs so slab boundaries are exercised
    monkeypatch.setattr(bare_array, "MIN_XY", 16)
    monkeypatch.setattr(bare_array, "SLAB_VOXELS", 3000)


def test_bare_array_at_root_becomes_ome_zarr_with_pyramid(tmp_path):
    data = _labels((20, 60, 90))
    out = _run(tmp_path, data, (1, 60, 90), voxel="11.4")

    root = json.load(open(out / "zarr.json"))
    assert root["node_type"] == "group"
    ms = root["attributes"]["multiscales"][0]
    assert ms["name"] == "SC001-SCL2-Segmentation"
    assert [a["name"] for a in ms["axes"]] == ["z", "y", "x"]
    assert all(a["unit"] == "micrometer" for a in ms["axes"])
    scales = [d["coordinateTransformations"][0]["scale"] for d in ms["datasets"]]
    assert scales[0] == [11.4, 11.4, 11.4]
    assert scales[1] == [22.8, 22.8, 22.8]
    assert ms["metadata"]["voxel_size_um"] == [11.4, 11.4, 11.4]

    g = zarr.open_group(str(out), mode="r")
    np.testing.assert_array_equal(g["0"][...], data)
    expect = data
    for d in ms["datasets"][1:]:
        expect = expect[::2, ::2, ::2]
        np.testing.assert_array_equal(g[d["path"]][...], expect)
    assert max(g[ms["datasets"][-1]["path"]].shape[1:]) <= 16

    # The usual omero step ran on the small level
    assert "omero" in root["attributes"]
    # Where the voxel size came from is recorded for the viewer
    assert root["attributes"]["pennsieve"]["source"] == {
        "file_name": "SC001-SCL2-Segmentation.zarr.zip",
        "voxel_size_um": {"value": [11.4, 11.4, 11.4], "from": "VOXEL_SIZE_UM run setting"}}
    assert not os.path.exists(out / ".level0-tmp")


def test_bare_array_inside_a_folder(tmp_path):
    data = _labels((8, 40, 40), seed=1)
    out = _run(tmp_path, data, (1, 40, 40), prefix="seg.zarr", voxel="2.5,0.65,0.65")
    assert sorted(os.listdir(out))[:2] == ["0", "1"]
    assert not os.path.exists(out / "seg.zarr")
    ms = json.load(open(out / "zarr.json"))["attributes"]["multiscales"][0]
    s = [d["coordinateTransformations"][0]["scale"] for d in ms["datasets"]]
    assert s[0] == [2.5, 0.65, 0.65]
    # Z (2.5 µm) is more than twice the XY voxel, so only Y and X halve at first
    assert s[1] == [2.5, 1.3, 1.3]
    np.testing.assert_array_equal(zarr.open_group(str(out), mode="r")["0"][...], data)


def test_without_voxel_size_scales_are_in_voxels(tmp_path):
    out = _run(tmp_path, _labels((4, 40, 40)), (1, 40, 40))
    ms = json.load(open(out / "zarr.json"))["attributes"]["multiscales"][0]
    assert all("unit" not in a for a in ms["axes"])
    assert ms["datasets"][0]["coordinateTransformations"][0]["scale"] == [1.0, 1.0, 1.0]


def test_channel_first_4d(tmp_path):
    data = _labels((2, 6, 40, 40), seed=2)
    out = _run(tmp_path, data, (1, 1, 40, 40), voxel="1")
    ms = json.load(open(out / "zarr.json"))["attributes"]["multiscales"][0]
    assert [a["name"] for a in ms["axes"]] == ["c", "z", "y", "x"]
    assert ms["datasets"][1]["coordinateTransformations"][0]["scale"] == [1.0, 2.0, 2.0, 2.0]
    lvl1 = zarr.open_group(str(out), mode="r")["1"][...]
    np.testing.assert_array_equal(lvl1, data[:, ::2, ::2, ::2])


def test_stores_with_a_group_are_left_alone(tmp_path):
    g = zarr.open_group(str(tmp_path / "g"), mode="w", zarr_format=2)
    g.create_array("0", shape=(4, 4), dtype="u1")
    assert find_bare_array(str(tmp_path / "g")) is None
    assert wrap_bare_array(str(tmp_path / "g"), "1") is False


def test_parse_voxel_size():
    assert parse_voxel_size(None, 3) is None
    assert parse_voxel_size("", 3) is None
    assert parse_voxel_size("11.4", 3) == [11.4, 11.4, 11.4]
    assert parse_voxel_size("2.5, 0.65, 0.65", 3) == [2.5, 0.65, 0.65]
    with pytest.raises(ValueError):
        parse_voxel_size("1,2", 3)
    with pytest.raises(ValueError):
        parse_voxel_size("0", 3)
