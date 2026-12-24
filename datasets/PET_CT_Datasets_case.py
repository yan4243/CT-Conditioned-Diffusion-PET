"""
PET-CT Dataset organized by Case (Patient).

This dataset class organizes data by patient/case rather than individual slices,
enabling per-case evaluation and output organization.

Key differences from PairedImageFolders:
- __len__ returns number of cases, not number of slices
- __getitem__ returns all slices for a single case
- Provides case_id and slice metadata for organized output

Usage:
    dataset = PairedImageFoldersByCase(
        data_path="/path/to/dicom",
        list_path="/path/to/paired_file_key",
        phase="val",
        max_slices_per_case=None  # None = all slices
    )

    case_data = dataset[0]  # Returns dict with all slices for case 0
    # case_data = {
    #     'case_id': 'PETCT_xxx' or file index,
    #     'num_slices': N,
    #     'slices': [
    #         {'pet': tensor, 'pet_affine': array, 'ct': tensor, 'ct_affine': array, 'key': str},
    #         ...
    #     ]
    # }
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
import glob
import pydicom
import re
from collections import defaultdict


class PairedImageFoldersByCase(Dataset):
    """
    PET-CT Dataset organized by Case/Patient.

    Each item returned contains all slices for one case, enabling
    per-case evaluation and output organization.
    """

    def __init__(self, data_path, list_path, phase, df=None,
                 max_slices_per_case=None, mini_data=False, **kwargs):
        """
        Args:
            data_path: Root path for DICOM files
            list_path: Path to paired file lists (paired_file_key directory)
            phase: 'train', 'val', or 'test'
            df: Downsampling factor for PET spacing (optional)
            max_slices_per_case: Max slices per case (None = all, useful for debug)
            mini_data: If True, use only first few cases
        """
        self.phase = phase
        self.root = list_path
        self.data_path = data_path
        self.df = df
        self.max_slices_per_case = max_slices_per_case
        self.mini_data = mini_data

        # Load and organize data by case
        self._load_cases()

        print(f"PET-CT Dataset (by Case) initialized: {len(self.cases)} cases for {phase}")
        total_slices = sum(len(c['slices']) for c in self.cases)
        print(f"  Total slices: {total_slices}")
        if max_slices_per_case:
            print(f"  Max slices per case: {max_slices_per_case}")

    def _extract_case_id(self, pet_path):
        """
        Extract case ID from PET path.

        Path format example:
        FDG-PET-CT-Lesions/PETCT_example/study/series/...

        Returns: 'PETCT_example' or similar identifier
        """
        # Try to extract PETCT_xxx pattern
        match = re.search(r'(PETCT_[a-zA-Z0-9]+)', pet_path)
        if match:
            return match.group(1)

        # Fallback: use parent directory name
        parts = pet_path.split('/')
        for part in parts:
            if part.startswith('PETCT_'):
                return part

        # Last resort: use path hash
        return f"case_{hash(pet_path) % 100000:05d}"

    def _load_cases(self):
        """Load paired files and organize by case."""
        path = os.path.join(self.root, self.phase)
        files = glob.glob(os.path.join(path, '*.txt'))
        files.sort(key=lambda x: int(os.path.basename(x).split('_')[-1][:-4]))

        if len(files) == 0:
            raise ValueError(f"No paired files found in {path}. Please check the directory.")

        self.cases = []

        for file_idx, file in enumerate(files):
            slices_data = []
            case_id = None

            with open(file, 'r') as f:
                for line_idx, line in enumerate(f):
                    parts = line.strip().split(',')
                    if len(parts) < 3:
                        continue

                    pet_path, ct_path, key = parts[0], parts[1], parts[2]

                    # Extract case_id from first slice
                    if case_id is None:
                        case_id = self._extract_case_id(pet_path)

                    # Full paths
                    pet_full_path = os.path.join(self.data_path, pet_path)
                    ct_full_path = os.path.join(self.data_path, ct_path)

                    slices_data.append({
                        'pet_path': pet_full_path,
                        'ct_path': ct_full_path,
                        'key': key,
                        'slice_idx': line_idx
                    })

                    # Limit slices per case if specified
                    if self.max_slices_per_case and len(slices_data) >= self.max_slices_per_case:
                        break

            if slices_data:
                self.cases.append({
                    'case_id': case_id,
                    'file_idx': file_idx,
                    'slices': slices_data
                })

        # Mini data mode: use only first few cases
        if self.mini_data:
            self.cases = self.cases[:max(1, len(self.cases) // 100)]

    def read_dcm(self, file_path, modal):
        """Read DICOM file and return normalized image with affine matrix."""
        ds = pydicom.dcmread(file_path)
        pixel_array = ds.pixel_array.astype(np.float32)

        rescale_slope = float(ds.get('RescaleSlope', 1))
        rescale_intercept = float(ds.get('RescaleIntercept', 0))
        scaled_image = pixel_array * rescale_slope + rescale_intercept

        if modal == 'PET':
            units = ds.get((0x0054, 0x1001), None)
            affine = self.get_dicom_affine(ds, self.df)
            if units:
                units_value = str(units.value).upper()
                if "BQML" in units_value:
                    # Bq/mL → MBq/mL
                    out = scaled_image / 1e6

                    # arcsinh normalization
                    MAX_MBqML = 0.05
                    SCALE_MBqML = 0.01
                    out = np.clip(out, 0, None)
                    out = np.arcsinh(out / SCALE_MBqML) / np.arcsinh(MAX_MBqML / SCALE_MBqML)
                elif "CNTS" in units_value:
                    raise ValueError("DICOM unit is 'CNTS' (counts), cannot convert to MBq/mL.")
                else:
                    raise ValueError(f"Unknown unit type: {units_value}")
            else:
                raise ValueError("DICOM file missing 'Units' tag (0054,1001). Cannot determine unit.")
        elif modal == 'CT':
            out = scaled_image
            out = self.normalize(out, 3096, -1024)
            affine = self.get_dicom_affine(ds)

        out = np.expand_dims(out, axis=0)
        return out, affine

    def normalize(self, x, max_value, min_value):
        """Min-max normalization."""
        x = (x - min_value) / (max_value - min_value)
        x = np.clip(x, 0, 1)
        return x

    def get_dicom_affine(self, ds, df=None):
        """Extract affine transformation matrix from DICOM metadata."""
        if df is not None:
            spacing = [float(x) / df for x in ds.PixelSpacing]
        else:
            spacing = [float(x) for x in ds.PixelSpacing]

        try:
            slice_thickness = float(ds.SliceThickness)
        except AttributeError:
            slice_thickness = 1.0

        orientation = [float(x) for x in ds.ImageOrientationPatient]
        origin = [float(x) for x in ds.ImagePositionPatient]

        row_cosines = np.array(orientation[:3])
        col_cosines = np.array(orientation[3:])
        normal = np.cross(row_cosines, col_cosines)

        affine = np.eye(4, dtype=np.float32)
        affine[:3, 0] = row_cosines * spacing[1]
        affine[:3, 1] = col_cosines * spacing[0]
        affine[:3, 2] = normal * slice_thickness
        affine[:3, 3] = origin

        return affine

    def __len__(self):
        """Return number of cases (not slices)."""
        return len(self.cases)

    def get_case_info(self, idx):
        """Get case metadata without loading images."""
        case = self.cases[idx]
        return {
            'case_id': case['case_id'],
            'file_idx': case['file_idx'],
            'num_slices': len(case['slices'])
        }

    def __getitem__(self, idx):
        """
        Load all slices for a single case.

        Returns:
            dict with:
                - case_id: str, case identifier
                - file_idx: int, original file index
                - num_slices: int, number of slices
                - slices: list of dicts, each containing:
                    - pet: np.ndarray [1, H, W]
                    - pet_affine: np.ndarray [4, 4]
                    - ct: np.ndarray [1, H, W]
                    - ct_affine: np.ndarray [4, 4]
                    - key: str, slice identifier
                    - slice_idx: int, slice index within case
        """
        case = self.cases[idx]

        loaded_slices = []
        for slice_info in case['slices']:
            try:
                pet, pet_affine = self.read_dcm(slice_info['pet_path'], 'PET')
                ct, ct_affine = self.read_dcm(slice_info['ct_path'], 'CT')

                loaded_slices.append({
                    'pet': pet,
                    'pet_affine': pet_affine,
                    'ct': ct,
                    'ct_affine': ct_affine,
                    'key': slice_info['key'],
                    'slice_idx': slice_info['slice_idx']
                })
            except Exception as e:
                print(f"[Warning] Failed to load slice {slice_info['key']} for case {case['case_id']}: {e}")
                continue

        return {
            'case_id': case['case_id'],
            'file_idx': case['file_idx'],
            'num_slices': len(loaded_slices),
            'slices': loaded_slices
        }


def collate_case(batch):
    """
    Custom collate function for case-based dataset.

    Since each case has variable number of slices, we don't stack them.
    Returns a list of case dicts.
    """
    return batch


# For compatibility with DataLoader
def get_case_dataloader(dataset, num_workers=4, **kwargs):
    """
    Create DataLoader for case-based dataset.

    Args:
        dataset: PairedImageFoldersByCase instance
        num_workers: Number of workers for data loading
        **kwargs: Additional DataLoader arguments

    Returns:
        DataLoader with custom collate function
    """
    from torch.utils.data import DataLoader

    return DataLoader(
        dataset,
        batch_size=1,  # Each item is already a full case
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_case,
        **kwargs
    )
