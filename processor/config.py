import os


class Config:
    """Configuration management for the unzip processor."""

    def __init__(self):
        self.INPUT_DIR = os.getenv("INPUT_DIR")
        self.OUTPUT_DIR = os.getenv("OUTPUT_DIR")
        # Voxel size in µm for zips holding a bare Zarr array (no metadata of their own):
        # one number, or z,y,x. Ignored for OME-Zarr stores, which carry their own.
        self.VOXEL_SIZE_UM = os.getenv("VOXEL_SIZE_UM")
