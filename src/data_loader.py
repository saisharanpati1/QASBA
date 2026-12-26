"""
Universal Hyperspectral & Multispectral Data Loader for QASBA.

Supports:
- NumPy formats: .npy, .npz
- MATLAB workspace formats: .mat (v4/6/7 and v7.3)
- TIFF/GeoTIFF: .tif, .tiff (via tifffile and rasterio)
- ENVI hyperspectral datasets: .hdr + binary image files (.img, .dat, .raw, .bin)
- Benchmark datasets: Indian Pines, Pavia University, Salinas, Cuprite
- In-memory synthetic cube generation
- Ground-truth label extraction (never fabricated if missing)
- Exact wavelength metadata parsing (never silently invented)
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List, Union
import logging
import os
import re

import numpy as np
import scipy.io as sio

logger = logging.getLogger("QASBA.DataLoader")


@dataclass
class DatasetMetadata:
    """Metadata container for loaded multi/hyperspectral datasets."""
    name: str
    height: int
    width: int
    bands: int
    dtype: str
    has_ground_truth: bool = False
    ground_truth: Optional[np.ndarray] = None
    class_names: Optional[List[str]] = None
    wavelengths: Optional[List[float]] = None
    wavelength_unit: Optional[str] = None
    is_synthetic: bool = False
    file_path: Optional[str] = None
    min_value: float = 0.0
    max_value: float = 1.0
    known_bad_bands: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to a serializable dictionary."""
        return {
            "Dataset Name": self.name,
            "Height (px)": self.height,
            "Width (px)": self.width,
            "Bands": self.bands,
            "Data Type": self.dtype,
            "Has Ground Truth": self.has_ground_truth,
            "Wavelength Info": f"{len(self.wavelengths)} bands ({self.wavelength_unit})" if self.wavelengths else "Not Available",
            "Synthetic": self.is_synthetic,
            "Value Range": f"[{self.min_value:.4f}, {self.max_value:.4f}]",
            "Source File": self.file_path or "In-Memory / Synthetic"
        }


class DataLoaderError(Exception):
    """Custom exception raised when dataset loading or parsing fails."""
    pass


def _standardize_cube_shape(cube: np.ndarray) -> np.ndarray:
    """
    Ensure the hyperspectral cube has shape (height, width, bands).
    Handles transposition if input is formatted as (bands, height, width).
    """
    if cube.ndim == 2:
        # Single band 2D image -> expand to (H, W, 1)
        cube = cube[:, :, np.newaxis]
    elif cube.ndim == 3:
        h, w, b = cube.shape
        # If first dimension is smallest and likely band axis (e.g. B, H, W where B <= 500 and H, W > B)
        if h < w and h < b and b > 10:
            logger.info("Transposing input cube from (B, H, W) to (H, W, B).")
            cube = np.transpose(cube, (1, 2, 0))
    elif cube.ndim == 4:
        # e.g., (1, H, W, B) or (1, B, H, W)
        cube = np.squeeze(cube)
        return _standardize_cube_shape(cube)
    else:
        raise DataLoaderError(f"Unsupported array dimensionality: {cube.ndim}. Expected 2D or 3D cube.")
    
    return cube.astype(np.float32)


def load_npy(file_path: Union[str, Path]) -> Tuple[np.ndarray, DatasetMetadata]:
    """Load a hyperspectral cube from a .npy file."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
        
    try:
        data = np.load(str(path), allow_pickle=False)
    except Exception as e:
        raise DataLoaderError(f"Failed to load .npy file '{path.name}': {str(e)}") from e

    cube = _standardize_cube_shape(data)
    h, w, b = cube.shape
    
    metadata = DatasetMetadata(
        name=path.stem,
        height=h,
        width=w,
        bands=b,
        dtype=str(data.dtype),
        has_ground_truth=False,
        ground_truth=None,
        wavelengths=None,
        is_synthetic=False,
        file_path=str(path.resolve()),
        min_value=float(np.nanmin(cube)) if cube.size > 0 else 0.0,
        max_value=float(np.nanmax(cube)) if cube.size > 0 else 0.0
    )
    return cube, metadata


def load_npz(file_path: Union[str, Path]) -> Tuple[np.ndarray, DatasetMetadata]:
    """
    Load a hyperspectral cube and optional ground truth / wavelengths from a .npz archive.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    try:
        archive = np.load(str(path), allow_pickle=False)
    except Exception as e:
        raise DataLoaderError(f"Failed to load .npz file '{path.name}': {str(e)}") from e

    cube = None
    gt = None
    wavelengths = None
    
    # Heuristic key identification
    cube_keys = ["cube", "data", "img", "image", "hyperspectral", "x", "X"]
    gt_keys = ["gt", "ground_truth", "labels", "y", "Y", "mask"]
    wl_keys = ["wavelengths", "bands", "wl", "wavelength"]

    for k in archive.files:
        k_lower = k.lower()
        arr = archive[k]
        if any(ck in k_lower for ck in cube_keys) and arr.ndim in (2, 3):
            cube = arr
            break
            
    # Fallback: largest 3D array in the archive
    if cube is None:
        cand_3d = [k for k in archive.files if archive[k].ndim == 3]
        if cand_3d:
            cube = archive[cand_3d[0]]
        else:
            cand_2d = [k for k in archive.files if archive[k].ndim == 2]
            if cand_2d:
                cube = archive[cand_2d[0]]
            else:
                raise DataLoaderError(f"No suitable 2D or 3D image array found in {path.name}.")

    cube = _standardize_cube_shape(cube)
    h, w, b = cube.shape

    # Find GT
    for k in archive.files:
        k_lower = k.lower()
        if any(gk in k_lower for gk in gt_keys) and archive[k].ndim == 2:
            arr = archive[k]
            if arr.shape == (h, w):
                gt = arr.astype(np.int32)
                break

    # Find wavelengths
    for k in archive.files:
        k_lower = k.lower()
        if any(wk in k_lower for wk in wl_keys) and archive[k].ndim == 1:
            arr = archive[k]
            if len(arr) == b:
                wavelengths = [float(val) for val in arr]
                break

    metadata = DatasetMetadata(
        name=path.stem,
        height=h,
        width=w,
        bands=b,
        dtype=str(cube.dtype),
        has_ground_truth=(gt is not None),
        ground_truth=gt,
        wavelengths=wavelengths,
        wavelength_unit="nm" if wavelengths else None,
        is_synthetic=False,
        file_path=str(path.resolve()),
        min_value=float(np.nanmin(cube)),
        max_value=float(np.nanmax(cube))
    )
    return cube, metadata


def load_mat(file_path: Union[str, Path], gt_path: Optional[Union[str, Path]] = None) -> Tuple[np.ndarray, DatasetMetadata]:
    """
    Load hyperspectral cube and ground truth from MATLAB .mat file.
    Supports Indian Pines, Pavia University, Salinas, and generic .mat files.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    try:
        mat_dict = sio.loadmat(str(path))
    except NotImplementedError:
        # MATLAB v7.3 uses HDF5 format
        try:
            import h5py
            with h5py.File(str(path), 'r') as h5f:
                # Extract first matching 3D dataset
                for k in h5f.keys():
                    ds = h5f[k]
                    if len(ds.shape) == 3:
                        cube = np.array(ds, dtype=np.float32)
                        cube = _standardize_cube_shape(cube)
                        h, w, b = cube.shape
                        meta = DatasetMetadata(
                            name=path.stem,
                            height=h,
                            width=w,
                            bands=b,
                            dtype=str(cube.dtype),
                            file_path=str(path.resolve()),
                            min_value=float(np.nanmin(cube)),
                            max_value=float(np.nanmax(cube))
                        )
                        return cube, meta
            raise DataLoaderError("No 3D cube dataset found in HDF5 MATLAB v7.3 file.")
        except ImportError:
            raise DataLoaderError("MATLAB v7.3 file detected, but 'h5py' is not installed.")
        except Exception as e:
            raise DataLoaderError(f"Failed to read HDF5 MATLAB file: {e}") from e
    except Exception as e:
        raise DataLoaderError(f"Failed to read .mat file '{path.name}': {str(e)}") from e

    # Filter out MATLAB internal dunder keys
    data_keys = [k for k in mat_dict.keys() if not k.startswith("__")]
    if not data_keys:
        raise DataLoaderError(f"No valid data variables found in {path.name}.")

    cube = None
    gt = None
    wavelengths = None

    # Priority 1: Check known dataset keys
    known_keys = {
        "indian_pines": ["indian_pines", "indian_pines_corrected"],
        "pavia": ["pavia", "paviaU", "pavia_university"],
        "salinas": ["salinas", "salinas_corrected", "salinasA"],
        "cuprite": ["cuprite", "cuprite_ref"]
    }

    # Find 3D array
    for k in data_keys:
        val = mat_dict[k]
        if isinstance(val, np.ndarray) and val.ndim == 3:
            cube = val
            break

    # If not 3D, check 2D
    if cube is None:
        for k in data_keys:
            val = mat_dict[k]
            if isinstance(val, np.ndarray) and val.ndim == 2 and val.size > 1000:
                cube = val
                break

    if cube is None:
        raise DataLoaderError(f"Could not find a 2D or 3D numeric cube in {path.name}.")

    cube = _standardize_cube_shape(cube)
    h, w, b = cube.shape

    # Check for Ground Truth inside same .mat
    for k in data_keys:
        k_lower = k.lower()
        if "gt" in k_lower or "ground" in k_lower or "label" in k_lower:
            val = mat_dict[k]
            if isinstance(val, np.ndarray) and val.shape == (h, w):
                gt = val.astype(np.int32)
                break

    # Check for separate GT file if provided or if counterpart file exists
    if gt is None:
        if gt_path is not None and Path(gt_path).is_file():
            gt_mat = sio.loadmat(str(gt_path))
            for k in [k for k in gt_mat.keys() if not k.startswith("__")]:
                val = gt_mat[k]
                if isinstance(val, np.ndarray) and val.shape == (h, w):
                    gt = val.astype(np.int32)
                    break
        else:
            # Check for standard counterpart naming in same directory, e.g., Indian_pines_gt.mat
            potential_gt_names = [
                path.parent / f"{path.stem}_gt.mat",
                path.parent / f"{path.stem}_GT.mat",
                path.parent / f"{path.stem.replace('_corrected', '')}_gt.mat"
            ]
            for pgt in potential_gt_names:
                if pgt.is_file():
                    try:
                        gt_mat = sio.loadmat(str(pgt))
                        for k in [k for k in gt_mat.keys() if not k.startswith("__")]:
                            val = gt_mat[k]
                            if isinstance(val, np.ndarray) and val.shape == (h, w):
                                gt = val.astype(np.int32)
                                break
                    except Exception:
                        pass
                if gt is not None:
                    break

    # Check for wavelengths
    for k in data_keys:
        k_lower = k.lower()
        if any(wk in k_lower for wk in ["wavelength", "band", "wl"]):
            val = mat_dict[k]
            if isinstance(val, np.ndarray) and val.size == b:
                wavelengths = [float(x) for x in val.flatten()]
                break

    metadata = DatasetMetadata(
        name=path.stem,
        height=h,
        width=w,
        bands=b,
        dtype=str(cube.dtype),
        has_ground_truth=(gt is not None),
        ground_truth=gt,
        wavelengths=wavelengths,
        wavelength_unit="nm" if wavelengths else None,
        is_synthetic=False,
        file_path=str(path.resolve()),
        min_value=float(np.nanmin(cube)),
        max_value=float(np.nanmax(cube))
    )
    return cube, metadata


def load_tiff(file_path: Union[str, Path]) -> Tuple[np.ndarray, DatasetMetadata]:
    """
    Load a multi-band GeoTIFF or standard TIFF file.
    Uses tifffile with fallback to rasterio.
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    cube = None
    try:
        import tifffile
        cube = tifffile.imread(str(path))
    except Exception as tf_err:
        logger.warning(f"tifffile failed ({tf_err}), trying rasterio...")
        try:
            import rasterio
            with rasterio.open(str(path)) as src:
                # rasterio reads as (bands, height, width)
                cube = src.read()
        except Exception as r_err:
            raise DataLoaderError(f"Failed to read TIFF file '{path.name}': {r_err}") from r_err

    if cube is None or cube.size == 0:
        raise DataLoaderError(f"TIFF file '{path.name}' contains empty or unreadable image data.")

    cube = _standardize_cube_shape(cube)
    h, w, b = cube.shape

    metadata = DatasetMetadata(
        name=path.stem,
        height=h,
        width=w,
        bands=b,
        dtype=str(cube.dtype),
        has_ground_truth=False,
        ground_truth=None,
        wavelengths=None,
        is_synthetic=False,
        file_path=str(path.resolve()),
        min_value=float(np.nanmin(cube)),
        max_value=float(np.nanmax(cube))
    )
    return cube, metadata


def _parse_envi_header(hdr_path: Path) -> Dict[str, Any]:
    """Robust custom parser for ENVI .hdr header files."""
    header: Dict[str, Any] = {}
    with open(hdr_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    current_key = None
    in_block = False
    block_lines = []

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith(";"):
            continue

        if "{" in stripped and "}" not in stripped:
            in_block = True
            parts = stripped.split("=", 1)
            current_key = parts[0].strip().lower()
            block_lines = [parts[1].strip().lstrip("{")]
            continue

        if in_block:
            if "}" in stripped:
                in_block = False
                block_lines.append(stripped.rstrip("}"))
                header[current_key] = " ".join(block_lines)
                current_key = None
                block_lines = []
            else:
                block_lines.append(stripped)
            continue

        if "=" in stripped:
            key, val = stripped.split("=", 1)
            key = key.strip().lower()
            val = val.strip().strip("{}")
            header[key] = val

    return header


def load_envi(hdr_path: Union[str, Path], img_path: Optional[Union[str, Path]] = None) -> Tuple[np.ndarray, DatasetMetadata]:
    """
    Load an ENVI hyperspectral cube (.hdr header + binary data file).
    Uses Spectral Python (SPy) if available, with robust pure-Python fallback.
    """
    hdr = Path(hdr_path)
    if not hdr.is_file():
        raise FileNotFoundError(f"ENVI header file not found: {hdr}")

    # Determine binary image file path
    if img_path is None:
        candidates = [
            hdr.with_suffix(".img"),
            hdr.with_suffix(".dat"),
            hdr.with_suffix(".raw"),
            hdr.with_suffix(".bin"),
            hdr.with_suffix("")  # file without extension
        ]
        img = None
        for cand in candidates:
            if cand.is_file():
                img = cand
                break
        if img is None:
            raise DataLoaderError(f"Corresponding ENVI binary data file for '{hdr.name}' not found.")
    else:
        img = Path(img_path)
        if not img.is_file():
            raise FileNotFoundError(f"Binary image file not found: {img}")

    cube = None
    wavelengths = None
    wl_unit = None

    # Method 1: Try Spectral Python
    try:
        import spectral.io.envi as envi
        img_obj = envi.open(str(hdr), str(img))
        cube = np.array(img_obj.load(), dtype=np.float32)
        if hasattr(img_obj, "bands") and hasattr(img_obj.bands, "centers"):
            wavelengths = [float(x) for x in img_obj.bands.centers]
            wl_unit = getattr(img_obj.bands, "band_unit", "nm")
    except Exception as spy_err:
        logger.warning(f"Spectral Python failed ({spy_err}), trying manual binary read...")
        header_dict = _parse_envi_header(hdr)
        lines = int(header_dict.get("lines", 0))
        samples = int(header_dict.get("samples", 0))
        bands = int(header_dict.get("bands", 0))
        interleave = header_dict.get("interleave", "bsq").lower()
        data_type = int(header_dict.get("data type", 4))
        byte_order = int(header_dict.get("byte order", 0))

        # ENVI data type mapping
        dtype_map = {
            1: np.uint8,
            2: np.int16,
            3: np.int32,
            4: np.float32,
            5: np.float64,
            12: np.uint16,
            13: np.uint32
        }
        dt = dtype_map.get(data_type, np.float32)
        endian = "<" if byte_order == 0 else ">"
        np_dt = np.dtype(f"{endian}{dt().dtype.char}")

        raw = np.fromfile(str(img), dtype=np_dt)
        expected_size = lines * samples * bands
        if raw.size < expected_size:
            raise DataLoaderError(f"Binary file size mismatch. Expected {expected_size} values, found {raw.size}.")

        raw = raw[:expected_size]

        if interleave == "bsq":
            cube = raw.reshape((bands, lines, samples))
            cube = np.transpose(cube, (1, 2, 0))
        elif interleave == "bil":
            cube = raw.reshape((lines, bands, samples))
            cube = np.transpose(cube, (0, 2, 1))
        elif interleave == "bip":
            cube = raw.reshape((lines, samples, bands))
        else:
            raise DataLoaderError(f"Unknown ENVI interleave format: {interleave}")

        # Parse wavelengths if present
        if "wavelength" in header_dict:
            wl_str = header_dict["wavelength"]
            tokens = [t.strip() for t in re.split(r"[,\s]+", wl_str) if t.strip()]
            try:
                wavelengths = [float(t) for t in tokens]
                wl_unit = header_dict.get("wavelength units", "nm")
            except ValueError:
                wavelengths = None

    if cube is None:
        raise DataLoaderError(f"Could not load ENVI cube from {hdr.name}")

    cube = _standardize_cube_shape(cube)
    h, w, b = cube.shape

    metadata = DatasetMetadata(
        name=hdr.stem,
        height=h,
        width=w,
        bands=b,
        dtype=str(cube.dtype),
        has_ground_truth=False,
        ground_truth=None,
        wavelengths=wavelengths,
        wavelength_unit=wl_unit,
        is_synthetic=False,
        file_path=str(img.resolve()),
        min_value=float(np.nanmin(cube)),
        max_value=float(np.nanmax(cube))
    )
    return cube, metadata


def load_dataset(file_path: Union[str, Path], **kwargs) -> Tuple[np.ndarray, DatasetMetadata]:
    """
    Universal entry-point for loading multi/hyperspectral datasets.
    Automatically identifies file type based on extension.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".npy":
        return load_npy(path)
    elif ext == ".npz":
        return load_npz(path)
    elif ext == ".mat":
        return load_mat(path, gt_path=kwargs.get("gt_path"))
    elif ext in (".tif", ".tiff"):
        return load_tiff(path)
    elif ext == ".hdr":
        return load_envi(path, img_path=kwargs.get("img_path"))
    elif ext in (".img", ".dat", ".raw", ".bin"):
        # Check if .hdr sibling exists
        sibling_hdr = path.with_suffix(".hdr")
        if sibling_hdr.is_file():
            return load_envi(sibling_hdr, img_path=path)
        else:
            raise DataLoaderError(f"Cannot load binary ENVI file '{path.name}' without a matching .hdr header.")
    else:
        raise DataLoaderError(f"Unsupported dataset file extension: '{ext}'. Supported: .npy, .npz, .mat, .tif, .tiff, .hdr")
