"""
The "pennsieve" block in the output's root zarr.json, as the other converters write it,
for the image viewer's side panel:

  converter    name and version of this processor
  source       the archive's file name, and where the voxel size came from when it
               was set by VOXEL_SIZE_UM (a bare array has none of its own)
  acquisition  objective, imaging mode, microscope, dyes... when the archive includes
               OME-XML (bioformats2raw writes OME/METADATA.ome.xml); see ome_metadata.py

It also names the image after the archive when the store's multiscales name is empty
or "/". Existing keys in the block are kept unless replaced.
"""

import json
import logging
import os

from processor import version
from processor.ome_metadata import ACQUISITION_KEY, ATTR_KEY, acquisition_metadata

log = logging.getLogger(__name__)


def find_ome_xml(output_dir: str) -> str | None:
    """OME-XML shipped inside the archive: OME/METADATA.ome.xml first, else any *.ome.xml."""
    preferred = os.path.join(output_dir, "OME", "METADATA.ome.xml")
    if os.path.isfile(preferred):
        return preferred
    for root, _dirs, files in os.walk(output_dir):
        for f in sorted(files):
            if f.lower().endswith(".ome.xml"):
                return os.path.join(root, f)
    return None


def write_pennsieve_block(output_dir: str, archive_name: str, image_name: str) -> bool:
    """Add the block to output_dir/zarr.json when it's a group. False when there's no such store."""
    path = os.path.join(output_dir, "zarr.json")
    if not os.path.isfile(path):
        return False
    with open(path) as f:
        meta = json.load(f)
    if meta.get("node_type") != "group":
        return False
    attrs = meta.setdefault("attributes", {})

    block = dict(attrs.get(ATTR_KEY) or {})
    block["converter"] = {"name": version.NAME, "version": version.VERSION}
    source = {"file_name": archive_name}
    ms = attrs.get("multiscales")
    # Set by bare_array.wrap_bare_array when VOXEL_SIZE_UM gave the size
    voxel_size_um = ((ms or [{}])[0].get("metadata") or {}).get("voxel_size_um") if isinstance(ms, list) else None
    if voxel_size_um:
        source["voxel_size_um"] = {"value": voxel_size_um, "from": "VOXEL_SIZE_UM run setting"}
    block["source"] = source

    xml_path = find_ome_xml(output_dir)
    if xml_path:
        try:
            with open(xml_path, encoding="utf-8", errors="replace") as f:
                md = acquisition_metadata(f.read(), source=f"OME-XML in the archive ({os.path.relpath(xml_path, output_dir)})")
            if md:
                block[ACQUISITION_KEY] = md
                log.info(f"  Acquisition metadata from {xml_path}")
        except Exception as e:  # metadata must never fail the run
            log.warning(f"  Could not read {xml_path}: {e}")
    attrs[ATTR_KEY] = block

    if ms and isinstance(ms, list) and str(ms[0].get("name") or "").strip() in ("", "/") and image_name:
        ms[0]["name"] = image_name

    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
    log.info(f"  Wrote pennsieve metadata to {path}")
    return True
