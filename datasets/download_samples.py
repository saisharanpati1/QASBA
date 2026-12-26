"""
Sample Dataset Generator and Downloader for QASBA.

Generates local sample benchmark files in:
- .npy
- .npz (with ground truth & wavelengths)
- .mat (MATLAB format with ground truth)
- .tif (Multi-band GeoTIFF)

Also supports downloading real public benchmark datasets (Indian Pines, Pavia University, Salinas)
from repository mirrors with automatic fallback to synthetic benchmarks.
"""

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import urllib.request
import logging
import numpy as np
import scipy.io as sio

from src.synthetic_data import generate_synthetic_cube

logger = logging.getLogger("QASBA.DatasetSetup")

DATASET_DIR = Path(__file__).resolve().parent / "sample_data"


def setup_sample_data():
    """
    Generate diverse sample files across all supported file formats:
    - synthetic_benchmark_60b.npz
    - synthetic_indian_pines_mock.mat
    - multispectral_sample_8b.tif
    - compact_cube_30b.npy
    """
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Main 60-band Synthetic Benchmark (.npz)
    npz_path = DATASET_DIR / "synthetic_benchmark_60b.npz"
    if not npz_path.exists():
        cube, gt, meta = generate_synthetic_cube(height=64, width=64, bands=60, seed=42)
        np.savez_compressed(
            str(npz_path),
            cube=cube,
            ground_truth=gt,
            wavelengths=np.array(meta["wavelengths"], dtype=np.float32)
        )
        print(f"[OK] Generated: {npz_path.name}")

    # 2. MATLAB format (.mat) mimicking Indian Pines structure
    mat_path = DATASET_DIR / "synthetic_indian_pines_mock.mat"
    if not mat_path.exists():
        cube_mat, gt_mat, meta_mat = generate_synthetic_cube(height=48, width=48, bands=50, seed=101)
        sio.savemat(str(mat_path), {
            "indian_pines": cube_mat,
            "indian_pines_gt": gt_mat,
            "wavelengths": np.array(meta_mat["wavelengths"], dtype=np.float32)
        })
        print(f"[OK] Generated: {mat_path.name}")

    # 3. Compact .npy cube (30 bands, no ground truth, tests raw format)
    npy_path = DATASET_DIR / "compact_cube_30b.npy"
    if not npy_path.exists():
        cube_npy, _, _ = generate_synthetic_cube(height=32, width=32, bands=30, seed=202)
        np.save(str(npy_path), cube_npy)
        print(f"[OK] Generated: {npy_path.name}")

    # 4. Multi-band TIFF (.tif)
    tif_path = DATASET_DIR / "multispectral_sample_8b.tif"
    if not tif_path.exists():
        import tifffile
        cube_tif, _, _ = generate_synthetic_cube(height=40, width=40, bands=8, seed=303)
        # Store as (H, W, B)
        tifffile.imwrite(str(tif_path), cube_tif.astype(np.float32))
        print(f"[OK] Generated: {tif_path.name}")


PUBLIC_URLS = {
    "indian_pines_corrected": "https://www.ehu.eus/ccwintco/uploads/6/67/Indian_pines_corrected.mat",
    "indian_pines_gt": "https://www.ehu.eus/ccwintco/uploads/c/c4/Indian_pines_gt.mat",
    "pavia_university": "https://www.ehu.eus/ccwintco/uploads/e/ee/PaviaU.mat",
    "pavia_university_gt": "https://www.ehu.eus/ccwintco/uploads/5/50/PaviaU_gt.mat",
    "salinas": "https://www.ehu.eus/ccwintco/uploads/a/a3/Salinas_corrected.mat",
    "salinas_gt": "https://www.ehu.eus/ccwintco/uploads/f/fa/Salinas_gt.mat"
}


def download_public_dataset(dataset_name: str, target_dir: Optional[Path] = None) -> bool:
    """
    Attempt to download a real public hyperspectral benchmark dataset.
    
    Parameters
    ----------
    dataset_name : str
        'indian_pines', 'pavia_university', or 'salinas'
    target_dir : Path, optional
    """
    dest_dir = target_dir or DATASET_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    
    name_key = dataset_name.lower().strip()
    if "indian" in name_key:
        keys = ["indian_pines_corrected", "indian_pines_gt"]
    elif "pavia" in name_key:
        keys = ["pavia_university", "pavia_university_gt"]
    elif "salinas" in name_key:
        keys = ["salinas", "salinas_gt"]
    else:
        logger.error(f"Unknown dataset name: {dataset_name}")
        return False

    success = True
    for k in keys:
        url = PUBLIC_URLS[k]
        fname = url.split("/")[-1]
        out_file = dest_dir / fname
        if not out_file.exists():
            print(f"Downloading {fname} from {url}...")
            try:
                urllib.request.urlretrieve(url, str(out_file))
                print(f"[SUCCESS] Downloaded: {out_file.name}")
            except Exception as e:
                logger.warning(f"Could not download {fname}: {e}")
                success = False
                
    return success


if __name__ == "__main__":
    setup_sample_data()
