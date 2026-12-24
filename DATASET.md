# PET/CT DICOM inputs

The paper uses the
[FDG-PET-CT-Lesions dataset](https://www.cancerimagingarchive.net/collection/fdg-pet-ct-lesions/).
The loaders read paired PET/CT slice manifests. Set `PET_DATA_ROOT` to the root
of the DICOM tree and `PET_LIST_PATH` to the manifest directory (or use
`--data_path` and `--list_path` with `infer.py`). Place one text file per
case in the applicable split, with filenames ending in a numeric index.

```text
paired_manifests/
  train/paired_file_0.txt
  val/paired_file_0.txt
  test/paired_file_0.txt
```

Each line contains three comma-separated fields without a header: PET DICOM
path, matched CT DICOM path, and a unique slice key within the case. Paths
are relative to the DICOM root. For example:

```text
PETCT_example/pet/slice_001.dcm,PETCT_example/ct/slice_001.dcm,001
```

PET slices need activity units of Bq/mL (`BQML`). Both modalities need DICOM
position, orientation, and pixel spacing. The loader reads physical intensity,
normalizes each modality, and supplies geometry for aligning CT to the PET grid.
Files are read in numeric manifest order, and slices in row order.
