# Term Project Proposal: Mob-Res from Lab to Field

Oct 11, 2026 · @Collins Ovuakporaye

Collins Ovuakporaye · MSc Computer Engineering · CMPE545 Introduction to AI, ANN & DL

## Paper

I will reproduce Mob-Res and test whether its lab-level accuracy survives real field photos. Pal, Karmakar, Mukherjee and Chakrabarti, "A lightweight and explainable CNN model for empowering plant disease diagnosis", *Scientific Reports* 15 (2025), [doi:10.1038/s41598-025-94083-1](https://doi.org/10.1038/s41598-025-94083-1). Code and a trained checkpoint: [github.com/Chiranjit369/Mob-Res](https://github.com/Chiranjit369/Mob-Res).

Mob-Res combines a MobileNetV2 backbone with a residual branch, keeping the model small (about 3.5M parameters). It reports 99.47% accuracy on the public PlantVillage dataset (38 classes), plus results on Plant Disease Expert and a small sugarcane field set.

## Reproduction

Pilot tests in Google Colab show the study can be reproduced from public material. I will retrain Mob-Res on PlantVillage only, with the paper's settings, and compare against its reported accuracy.

| Check | Result |
| --- | --- |
| Rebuild the paper's split from public PlantVillage | Exact match with the paper's train/validation split |
| Authors' model code runs | Yes; same model size as the paper, trains normally |
| Released checkpoint on the validation set | 99.9%, slightly above the paper |
| Released checkpoint on PlantDoc field photos | 14% |

The released checkpoint was also trained on Plant Disease Expert, which likely overlaps PlantVillage. That would explain why it beats the paper's own figure, so a clean PlantVillage-only retrain is the honest baseline.

## Extension: from lab to field

The released model falls from 99.9% on lab images to 14% on real field photos, so the extension asks why, and what fixes it. PlantVillage shows single leaves on plain backgrounds, while [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) (public) shows cluttered real scenes, and all its classes map onto PlantVillage. In the pilot, the model could often still tell healthy from diseased leaves, but usually named the wrong crop.

Research questions:

1. How large is the lab-to-field gap for a model trained only on PlantVillage, per crop and per disease?
2. Does the model rely on the background? Measured by Grad-CAM attention and by accuracy on background-removed images.
3. Which fix closes most of the gap: leaf cropping or background removal, stronger augmentation, or fine-tuning on a small part of the PlantDoc training split?
4. Can separate crop and disease output heads keep useful partial answers when the full 38-class label is wrong?

## Methods and evaluation

All models use the authors' architecture code in TensorFlow/Keras, so any gain comes from data and training, not a new network.

- **Baseline:** Mob-Res retrained on PlantVillage only, with the paper's settings and early stopping.
- **Variants:** (a) background removal or leaf cropping at train and test time; (b) heavy augmentation (random crops, colour jitter, blur, synthetic backgrounds); (c) fine-tuning on the PlantDoc training split; (d) two heads, one for crop and one for disease.
- **Test sets:** PlantVillage validation (in-domain) and the PlantDoc test split (field). PlantDoc test images are never used for training or model selection.
- **Metrics:** accuracy and macro-F1, crop and healthy-vs-diseased accuracy, and confusion matrices. Grad-CAM maps on a fixed sample to show where the model looks.
- **Fair comparison:** same seeds, epochs and input size across variants; at least 3 seeds for the main comparison.

## Plan, compute and risks

1. **Week 1:** cached data pipeline; PlantVillage-only baseline retrain.
2. **Week 2:** PlantDoc evaluation of the baseline; Grad-CAM and background-removal analysis.
3. **Weeks 3–4:** the fix variants and the two-head model, 3 seeds each.
4. **Week 5:** results, ablation table, report and presentation.

Compute is free Google Colab (T4 GPU). A full training run will not fit in one session, so training will be split across sessions.

| Risk | Mitigation |
| --- | --- |
| Colab sessions end after a few hours | Cache images in memory, save a checkpoint every epoch, use early stopping |
| Baseline falls short of the paper's accuracy | Report the gap honestly; the extension does not depend on matching it |
| PlantDoc is small and has noisy labels | Report per-class counts and confidence intervals; manually check a sample |
| Background removal fails on cluttered photos | Fall back to crops from the PlantDoc bounding boxes |
