# CT-Conditioned Diffusion for PET Super-Resolution

Official implementation of CT-conditioned diffusion with physics-constrained
sampling for PET super-resolution (MICCAI 2026). The model learns a
cross-attention PET prior from paired high-quality PET and CT. During
inference, Progressive Physics-Constrained Refinement (PPCR) applies
projection-domain data consistency to DDIM samples.

## Pretrained weights

Download [ct-conditioned-pet-sr-miccai2026-ema.pth](https://github.com/yan4243/CT-Conditioned-Diffusion-PET/releases/download/v1.0.1/ct-conditioned-pet-sr-miccai2026-ema.pth)
and its [SHA-256 checksum](https://github.com/yan4243/CT-Conditioned-Diffusion-PET/releases/download/v1.0.1/ct-conditioned-pet-sr-miccai2026-ema.pth.sha256).
This is the epoch-25 EMA prior used for the standard and OOD MICCAI inference
runs. It contains model tensors and the epoch number.

```bash
mkdir -p checkpoints
gh release download v1.0.1 --repo yan4243/CT-Conditioned-Diffusion-PET --dir checkpoints
(cd checkpoints && shasum -a 256 -c ct-conditioned-pet-sr-miccai2026-ema.pth.sha256)
```

## Installation

```bash
conda create -n ct-conditioned-pet-sr python=3.10
conda activate ct-conditioned-pet-sr
pip install -r requirements.txt
```

Inference with PPCR uses CUDA-enabled PyTorch and ASTRA Toolbox on an NVIDIA
GPU. Check that both libraries see the GPU before running inference. See
[the DICOM data and pairing format](DATASET.md) to prepare input manifests.

[Two verified paper slices](examples/miccai-lesion-slices/) are available with
runnable PET/CT inputs and the archived predictions labeled “Ours” in the paper.

## Inference

From the repository root, set the DICOM root and manifest directory and run
both archived configurations with the released prior.

```bash
export PET_DATA_ROOT=/path/to/dicom
export PET_LIST_PATH=/path/to/paired_manifests
bash scripts/infer_all.sh checkpoints/ct-conditioned-pet-sr-miccai2026-ema.pth outputs 0
```

To check one slice and one setting before processing an entire split:

```bash
python infer.py --config configs/train.yaml \
  --checkpoint checkpoints/ct-conditioned-pet-sr-miccai2026-ema.pth \
  --model_type crossattn --cond ct+lrpet --sampler ddim --ddim_steps 50 \
  --seed 42 --phase test --unit case --num_cases 1 --max_slices_per_case 1 \
  --gpu 0 --dc_config configs/infer_8mm.yaml --out_dir outputs/smoke
```

| Configuration | Simulated PSF FWHM | Angular rebin | Radial rebin | Dose | Background | Target grid |
|---|---:|---:|---:|---:|---:|---:|
| Standard (8 mm) | 6.0 mm | 2 | 2 | 10% | 5% | 8.0 mm |
| OOD (12 mm) | 12.0 mm | 3 | 2 | 5% | 0% | 12.4 mm |

These settings come from the effective configurations in the original
sampling logs. The standard run used a 6.0 mm simulation PSF and an 8.0 mm
reconstruction grid. Both settings use the archived PSF schedule, Nesterov
momentum, warm-start, and ramped DC iterations.

The script generates simulated low-resolution measurements from paired
high-quality PET/CT and saves predictions and per-slice inference metrics.
The MICCAI table uses a separate scoring pass and a specified slice cohort
(3,025 standard and 524 OOD slices). Use the same paired inputs, ordering,
and scoring protocol for a numerical comparison with that table.

## Training

Set `data.data_path` and `data.list_path` in `configs/train.yaml` and run
`bash scripts/train.sh`, or `sbatch scripts/train_slurm.sh` for four GPUs.
The released checkpoint is intended for inference.

## License

The original implementation, documentation, and released EMA checkpoint are
available under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE).

The public TCIA DICOM inputs in the [slice examples](examples/miccai-lesion-slices/)
are provided under their dataset license, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
