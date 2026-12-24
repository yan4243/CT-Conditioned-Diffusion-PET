

import os
import numpy as np
import torch
from torch.utils.data import Dataset
import glob
import pydicom
class PairedImageFolders(Dataset):


    def __init__(self, data_path, list_path, phase, df=None, **kwargs):
        self.phase = phase
        self.root = list_path
        self.mini_data = kwargs.get('mini_data', False)
        self.data_path = data_path
        self.mid_data = kwargs.get('mid_data', False)  # If mid_data is not provided, default to False
        self.df = df

        self.get_paired_files()
        #self.reg_matrices = torch.load(os.path.join(self.root, f'registration_matrices_{phase}.pt'))

        print(f"PET-CT Dataset initialized: {len(self.paired_files)} pairs for {phase}")

    def get_paired_files(self):
        paired_files = []
        path= os.path.join(self.root, self.phase)
        files = glob.glob(os.path.join(path, '*.txt'))
        files.sort(key=lambda x: int(os.path.basename(x).split('_')[-1][:-4]))
        if len(files) == 0:
            raise ValueError(f"No paired files found in {path}. Please check the directory.")
        for i, file in enumerate(files):
            l_temp = []
            with open(file, 'r') as f:
                for line in f:
                    pet_path, ct_path,key = line.strip().split(',')
                    pet_path = os.path.join(self.data_path, pet_path)
                    ct_path = os.path.join(self.data_path, ct_path)

                    l_temp.append((pet_path, ct_path,key))
                if self.mid_data:
                    l_temp = l_temp[100:110]
            paired_files.extend(l_temp)

        if self.mini_data:
            self.paired_files = paired_files[:len(paired_files)//100]
        else:
            self.paired_files = paired_files

    def read_dcm(self, file_path,modal):

        ds = pydicom.dcmread(file_path)

        pixel_array = ds.pixel_array.astype(np.float32)

        rescale_slope = float(ds.get('RescaleSlope', 1))
        rescale_intercept = float(ds.get('RescaleIntercept', 0))
        #print(rescale_slope, rescale_intercept)
        #print(pixel_array.shape)
        scaled_image = pixel_array * rescale_slope + rescale_intercept

        if modal == 'PET':
            units = ds.get((0x0054, 0x1001), None)
            affine = self.get_dicom_affine(ds, self.df)
            if units:
                units_value = str(units.value).upper()
                if "BQML" in units_value:
                    # Bq/mL → MBq/mL
                    out = scaled_image / 1e6

                    # 使用arcsinh归一化，与LDPET_Dataset.py保持一致
                    MAX_MBqML = 0.05
                    SCALE_MBqML = 0.01

                    # Clip to non-negative values
                    out = np.clip(out, 0, None)

                    # Apply arcsinh normalization (soft-log)
                    out = np.arcsinh(out / SCALE_MBqML) / np.arcsinh(MAX_MBqML / SCALE_MBqML)
                elif "CNTS" in units_value:
                    raise ValueError("DICOM unit is 'CNTS' (counts), cannot convert to MBq/mL.")
                else:
                    raise ValueError(f"Unknown unit type: {units_value}")
            else:
                raise ValueError("DICOM file missing 'Units' tag (0054,1001). Cannot determine unit.")
        elif modal == 'CT':
            out = scaled_image
            out = self.normalize(out,  3096,  -1024)
            affine = self.get_dicom_affine(ds)
        #print( out.max(),  out.min())
        #np.ascontiguousarray(out.transpose(2, 0, 1))

        out = np.expand_dims(out, axis=0)

        return  out, affine

    def normalize(self, x,max_value, min_value):
        x = (x - min_value) / (max_value - min_value)
        x = np.clip(x, 0, 1)
        return x

    def get_dicom_affine(self, ds, df=None):
        #ds = pydicom.dcmread(dicom_path)
        # Extract spacing
        if df is not None:
            spacing = [float(x)/df for x in ds.PixelSpacing]
        else:
            spacing = [float(x) for x in ds.PixelSpacing]  # [row_spacing, col_spacing]
            #print(f"Spacing: {spacing}")
        try:
            slice_thickness = float(ds.SliceThickness)
        except AttributeError:
            slice_thickness = 1.0  # fallback if not present
        # Extract orientation and origin
        orientation = [float(x) for x in ds.ImageOrientationPatient]  # 6 values
        #print(orientation)
        origin = [float(x) for x in ds.ImagePositionPatient]  # 3 values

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
        return len(self.paired_files)


    def __getitem__(self, idx):
        """
        返回原始数据和affine矩阵，不进行spatial transform
        Spatial transform应该在训练循环中批量进行，以提高效率

        Returns:
            pet: numpy array [1, H, W]
            pet_affine: numpy array [4, 4]
            ct: numpy array [1, H, W]
            ct_affine: numpy array [4, 4]
            key: str, 样本标识
        """
        pet_path, ct_path, key = self.paired_files[idx]

        # 读取PET和CT原始数据
        pet, pet_affine = self.read_dcm(pet_path, 'PET')
        ct, ct_affine = self.read_dcm(ct_path, 'CT')

        # 直接返回原始数据和affine矩阵
        # Spatial transform将在训练循环中使用utils.spatial_transform.align_ct_to_pet_with_affine进行
        return pet, pet_affine, ct, ct_affine, key
