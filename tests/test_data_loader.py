"""
Unit Tests for QASBA Data Loader.
"""

from pathlib import Path
import pytest
import numpy as np

from src.data_loader import (
    load_dataset, load_npy, load_npz, load_mat, load_tiff,
    DataLoaderError, DatasetMetadata
)
from src.synthetic_data import generate_synthetic_cube


SAMPLE_DIR = Path(__file__).resolve().parent.parent / "datasets" / "sample_data"


def test_load_npz_valid():
    npz_file = SAMPLE_DIR / "synthetic_benchmark_60b.npz"
    assert npz_file.exists(), f"Sample file not found at {npz_file}"
    
    cube, meta = load_npz(npz_file)
    assert cube.ndim == 3
    assert cube.shape == (64, 64, 60)
    assert meta.height == 64
    assert meta.width == 64
    assert meta.bands == 60
    assert meta.has_ground_truth is True
    assert meta.ground_truth.shape == (64, 64)
    assert meta.wavelengths is not None
    assert len(meta.wavelengths) == 60


def test_load_mat_valid():
    mat_file = SAMPLE_DIR / "synthetic_indian_pines_mock.mat"
    assert mat_file.exists()
    
    cube, meta = load_mat(mat_file)
    assert cube.ndim == 3
    assert cube.shape == (48, 48, 50)
    assert meta.bands == 50
    assert meta.has_ground_truth is True


def test_load_npy_valid():
    npy_file = SAMPLE_DIR / "compact_cube_30b.npy"
    assert npy_file.exists()
    
    cube, meta = load_npy(npy_file)
    assert cube.ndim == 3
    assert cube.shape == (32, 32, 30)
    assert meta.bands == 30
    assert meta.has_ground_truth is False  # Must not invent missing GT


def test_load_tiff_valid():
    tif_file = SAMPLE_DIR / "multispectral_sample_8b.tif"
    assert tif_file.exists()
    
    cube, meta = load_tiff(tif_file)
    assert cube.ndim == 3
    assert cube.shape == (40, 40, 8)
    assert meta.bands == 8


def test_invalid_file_path():
    with pytest.raises(FileNotFoundError):
        load_dataset("non_existent_cube_xyz.npy")


def test_invalid_extension(tmp_path):
    bad_file = tmp_path / "test.txt"
    bad_file.write_text("not an image")
    with pytest.raises(DataLoaderError):
        load_dataset(bad_file)


def test_dimension_transposition_bhw():
    """Test that (B, H, W) cubes are safely transposed to (H, W, B)."""
    # Create artificial (B, H, W) cube where B=15, H=80, W=80
    from src.data_loader import _standardize_cube_shape
    raw_cube = np.random.rand(15, 80, 80).astype(np.float32)
    standardized = _standardize_cube_shape(raw_cube)
    assert standardized.shape == (80, 80, 15)


def test_empty_input():
    from src.data_loader import _standardize_cube_shape
    empty_cube = np.zeros((0, 0, 0), dtype=np.float32)
    with pytest.raises(DataLoaderError):
        _standardize_cube_shape(np.zeros((0, 0, 0, 0, 0)))
