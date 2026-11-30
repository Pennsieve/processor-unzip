import json
import os
import zipfile

import numpy as np
import zarr

from processor import version
from processor.extractor import ArchiveExtractor

OME_XML = """<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" Creator="bioformats2raw 0.9">
 <Instrument ID="Instrument:0"><Microscope Manufacturer="Nikon" Model="Ti2"/>
  <Objective ID="Objective:0" NominalMagnification="40" LensNA="1.3" Immersion="Oil"/></Instrument>
 <Image ID="Image:0" Name="cells"><InstrumentRef ID="Instrument:0"/><ObjectiveSettings ID="Objective:0"/>
  <Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="8" SizeY="8" SizeZ="1" SizeC="1" SizeT="1">
   <Channel ID="Channel:0:0" Name="GFP" Fluor="EGFP" ExcitationWavelength="488" EmissionWavelength="509"
            AcquisitionMode="WideField"/></Pixels></Image>
</OME>"""


def _ome_zarr_v2(root, name="/"):
    g = zarr.open_group(root, mode="w", zarr_format=2)
    g.create_array("0", data=np.arange(64, dtype=np.uint16).reshape(1, 8, 8), chunks=(1, 8, 8))
    g.attrs["multiscales"] = [{"version": "0.4", "name": name,
                               "axes": [{"name": "z", "type": "space", "unit": "micrometer"},
                                        {"name": "y", "type": "space", "unit": "micrometer"},
                                        {"name": "x", "type": "space", "unit": "micrometer"}],
                               "datasets": [{"path": "0", "coordinateTransformations": [
                                   {"type": "scale", "scale": [1.0, 0.5, 0.5]}]}]}]


def _zip(src, zip_path, prefix):
    with zipfile.ZipFile(zip_path, "w") as zf:
        for r, _d, files in os.walk(src):
            for f in files:
                full = os.path.join(r, f)
                zf.write(full, os.path.join(prefix, os.path.relpath(full, src)))


def test_block_with_ome_xml_and_name_from_archive(tmp_path):
    src = tmp_path / "src"
    _ome_zarr_v2(str(src))
    (src / "OME").mkdir()
    (src / "OME" / "METADATA.ome.xml").write_text(OME_XML)
    inp, out = tmp_path / "in", tmp_path / "out"
    inp.mkdir()
    _zip(str(src), str(inp / "sam-1.zarr.zip"), "sam-1.zarr")
    ArchiveExtractor(str(inp), str(out)).process()

    attrs = json.load(open(out / "zarr.json"))["attributes"]
    assert attrs["multiscales"][0]["name"] == "sam-1"
    p = attrs["pennsieve"]
    assert p["converter"] == {"name": version.NAME, "version": version.VERSION}
    assert p["source"] == {"file_name": "sam-1.zarr.zip"}
    acq = p["acquisition"]
    assert acq["objective"] == {"magnification": 40, "numerical_aperture": 1.3, "immersion": "Oil"}
    assert acq["microscope"] == "Nikon Ti2"
    assert acq["imaging_mode"] == "Widefield"
    assert acq["channels"] == [{"name": "GFP", "fluor": "EGFP", "excitation_nm": 488, "emission_nm": 509}]
    assert acq["from"] == "OME-XML in the archive (OME/METADATA.ome.xml)"


def test_block_without_ome_xml_keeps_real_name(tmp_path):
    src = tmp_path / "src"
    _ome_zarr_v2(str(src), name="my image")
    inp, out = tmp_path / "in", tmp_path / "out"
    inp.mkdir()
    _zip(str(src), str(inp / "x.zarr.zip"), "")
    ArchiveExtractor(str(inp), str(out)).process()
    attrs = json.load(open(out / "zarr.json"))["attributes"]
    assert attrs["multiscales"][0]["name"] == "my image"
    assert set(attrs["pennsieve"]) == {"converter", "source"}
