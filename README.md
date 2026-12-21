# Mob-Res from Lab to Field

CMPE545 Introduction to AI, Artificial Neural Networks and Deep Learning, term project.
Collins Ovuakporaye · MSc Computer Engineering · Cyprus International University · December 2026

I reproduce **Mob-Res** (Pal et al., *Scientific Reports* 15:30720, 2025), a lightweight plant-disease classifier that reports 99.5% accuracy on the PlantVillage lab dataset, and then test it on real field photos from PlantDoc. The baseline falls to about 11% in the field, and a background test shows it relies on the lab background. Training with background swapping more than doubles field accuracy with no field data, and fine-tuning on PlantDoc photos on top reaches about 47%.

## Contents

| Folder or file | Contents |
|---|---|
| `notebooks/MobRes_project.ipynb` | The project notebook, code only. Rebuilds every number from public data. |
| `notebooks/MobRes_project_with_outputs.ipynb` | The same notebook with the outputs of the full Colab run. |
| `notebooks/MobRes_tests.ipynb` | Early Colab checks that the authors' code and checkpoint load and run. |
| `docs/` | Project report (Word), slide deck (PDF), study guide, project proposal. |
| `paper/` | The original Mob-Res paper (open access, CC BY 4.0). |
| `results/results.json` | The numbers behind every table and chart. |
| `figures/` | Charts and example images used in the report and slides. |
| `build/` | Scripts that generated the notebook (`make_project_nb.py`), charts, text, study guide and report (`report.js`), plus the slide sources. |

## Re-running

1. Open `notebooks/MobRes_project.ipynb` in Google Colab with a T4 GPU runtime.
2. Run all cells. The notebook downloads PlantVillage, PlantDoc and the authors' Mob-Res code and checkpoint from their public sources.
3. Results are written to `results.json`. A full run takes several hours on a T4 (roughly 11 to 13 minutes per epoch).

Main settings: TensorFlow 2.22 with `tf_keras` (legacy Keras 2), 128 × 128 inputs, Adam at 1e-3 then 1e-4, batch 32, mixed precision, seed 42.

## Models

| Name | Meaning |
|---|---|
| B0 | Baseline: the paper's model and recipe, trained on PlantVillage only |
| V1a | B0 plus plain augmentation |
| V1b | V1a plus background swapping (leaf cut out and pasted on random backgrounds) |
| V2 | V1b plus crop and disease output heads |
| FT | B0 or V1b fine-tuned on 25% or 100% of the PlantDoc training split, 3 seeds |

## Credits and licences

- Mob-Res: C. Pal, S. Karmakar, I. Mukherjee and P. P. Chakrabarti, Scientific Reports 15:30720 (2025), doi:10.1038/s41598-025-94083-1. Code: https://github.com/Chiranjit369/Mob-Res. The paper is distributed under CC BY 4.0.
- PlantVillage: D. P. Hughes and M. Salathé, arXiv:1511.08060 (2015).
- PlantDoc: D. Singh et al., ACM IKDD CoDS and COMAD (2020).

Datasets are not included here; the notebook downloads them from their original sources, and their own licences apply.
