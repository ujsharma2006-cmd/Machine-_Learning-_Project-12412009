# Lung Nodule Segmentation in CT Scans using a U-Net

A small deep learning project (Machine Learning course, Project 9) that segments lung nodules in CT slices with a compact 2D U-Net, trained on a ready-made slice version of the LUNA16 dataset.

> **Not a medical tool.** This is a student baseline. It segments nodules only; it does not diagnose cancer, plan radiotherapy, or replace a clinician.

## Results

| Metric | Mean | Std |
|---|---|---|
| Dice | 0.645 | 0.347 |
| IoU | 0.559 | 0.330 |
| Precision | 0.773 | 0.300 |
| Recall | 0.679 | 0.367 |

Computed per slice on the 75 held-out test slices. Best validation Dice: 0.502 (epoch 30).

![Training curves](results/training_curves.png)
![Example predictions](results/predictions.png)

## Dataset

- Hugging Face: [H-Huang/LUNA16_segmentation_data](https://huggingface.co/datasets/H-Huang/LUNA16_segmentation_data) (CC BY 4.0, about 100 MB)
- 500 CT slice and mask pairs from 338 different scans; every slice contains a nodule; nodules cover about 0.10% of all pixels
- Original data: LUNA16 challenge, derived from LIDC-IDRI

![Dataset samples](results/dataset_samples.png)

## Method

- **Preprocessing:** resize to 128 x 128, scale intensities to 0-1, binarise masks, random horizontal flip (training only)
- **Split:** 350 train / 75 validation / 75 test (random, seed 42, split by slice)
- **Model:** U-Net with 4 levels (16, 32, 64, 128 channels), batch norm, skip connections, about 0.48 million parameters
- **Loss:** binary cross-entropy + Dice loss
- **Training:** Adam, learning rate 0.001, batch size 16, 30 epochs, best epoch chosen by validation Dice

## How to run

**On Kaggle (recommended):**
1. Create a new notebook and upload `Lung_Nodule_Segmentation_UNet.ipynb`.
2. Settings: Accelerator = GPU, Internet = On.
3. Click **Run All**. The notebook downloads the dataset itself.

**On your own computer:**
```bash
pip install -r requirements.txt
jupyter notebook Lung_Nodule_Segmentation_UNet.ipynb
```
Without a GPU, set `EPOCHS = 15` in the first code cell. Results may differ slightly between runs.

## Output screenshots

The `results/` folder contains screenshots of the notebook output: dataset download and structure, data split, model size, training log, test results and run summary.

## Limitations

- Small dataset (500 slices) and a single train/test split
- Masks appear to be approximate round shapes, not hand-traced outlines
- The split is by slice, and the slices come from 338 scans, so a scan can appear in both training and test data
- No nodule-free slices, so the false-positive rate on normal slices is not measured
- 128 x 128 resolution and 2D only
- Published LUNA16 results use larger models and different settings, so they cannot be compared directly

## References

- A. A. A. Setio et al., "Validation, comparison, and combination of algorithms for automatic detection of pulmonary nodules in computed tomography images: The LUNA16 challenge," Medical Image Analysis, 2017.
- S. G. Armato III et al., "The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI)," Medical Physics, 2011.
- O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional networks for biomedical image segmentation," MICCAI, 2015.
