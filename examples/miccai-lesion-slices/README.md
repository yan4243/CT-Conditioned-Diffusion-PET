# Two MICCAI paper slices

These two axial PET/CT pairs are the first and second rows of the MICCAI
lesion-level comparison figure. Each example includes the public PET and CT
DICOM inputs and the archived prediction labeled “Ours” on the 400 × 400 PET
grid. The preview uses a common display window of 0–20 kBq/mL.

![Two paper slices showing public high-resolution PET and archived predictions from our method](preview.png)

| Figure row | Axial index in sorted PET series (0-based) | Original inference slice key | Example |
|---|---:|---:|---|
| Lesion 1 | 203 | 2661 | `PETCT_demo01` |
| Lesion 2 | 211 | 212 | `PETCT_demo02` |

Both rows were identified by matching the rendered GT and Ours panels to the
archived figure montage. The public PET pixels were compared after normalization, and the paired public CT was compared after alignment to
the PET grid. Maximum absolute differences from the inference archive were
`1.65e-5` and `1.00e-5` for PET, and `7.59e-6` and `1.94e-5` for aligned CT.
The archived `pred_pet` arrays were exported without changing their values.
See [provenance.json](provenance.json) for the source DICOM links, comparison
details, and SHA-256 checksums.

## Run the two examples

From the repository root, after installing dependencies and
[downloading the weights](../../README.md#pretrained-weights), run:

```bash
python infer.py --config configs/train.yaml \
  --checkpoint checkpoints/ct-conditioned-pet-sr-miccai2026-ema.pth \
  --model_type crossattn --cond ct+lrpet --sampler ddim --ddim_steps 50 \
  --seed 42 --phase test --unit case --gpu 0 \
  --dc_config configs/infer_8mm.yaml \
  --data_path examples/miccai-lesion-slices/dicom \
  --list_path examples/miccai-lesion-slices/manifests \
  --out_dir outputs/miccai-lesion-slices --out_dir_name ""
```

This command runs a two-slice subset. The archived predictions were generated
during the full test run, with a different sequence of noise draws. In the
two-slice GPU check, prediction RMSE relative to the archive was 0.00322 and
0.00247 in normalized PET space. The reference archives in
[reference/](reference/) contain the original predictions.

## Data attribution

Gatidis, S. and Kuestner, T. (2022). A whole-body FDG-PET/CT dataset with manually
annotated tumor lesions (FDG-PET-CT-Lesions), Version 2 [dataset]. The Cancer
Imaging Archive. [DOI 10.7937/gkr0-xv29](https://doi.org/10.7937/gkr0-xv29).

The DICOM inputs come from the
[public defaced collection](https://portal.imaging.datacommons.cancer.gov/collections/fdg_pet_ct_lesions/)
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The example
files preserve the public pixel data and geometry, with reduced metadata and
new identifiers for the examples.
