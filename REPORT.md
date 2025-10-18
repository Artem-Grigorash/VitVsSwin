# VitVsSwin — Experimental Report

This report summarizes the outcomes recorded in `res.txt` across four independent launches of the training/evaluation pipeline for three models: `ResNet18`, `ViT_B_16`, and `Swin_T`. Metrics of interest are the final test accuracies reported at the end of each launch, with supplementary notes on training dynamics where available.

## Per‑launch final test accuracies

| Launch | ResNet18 | ViT_B_16 | Swin_T | EPOCHS | PATIENCE |
|-------:|---------:|---------:|-------:|-------:|---------:|
| 1 | 0.891 | 0.501 | 0.903 |      5 |        - |
| 2 | 0.879 | 0.581 | 0.956 |     25 |        3 |
| 3 | 0.907 | 0.608 | 0.957 |     25 |        5 |
| 4 | 0.886 | 0.874 | 0.948 |     25 |        - |

Patience indicates the number of epochs without performance growth to wait before early stopping.

## Aggregate statistics (across 4 launches)

- Mean test accuracy
  - ResNet18: 0.8908
  - ViT_B_16: 0.6410
  - Swin_T: 0.9410

- Best single‑run accuracy
  - ResNet18: 0.907 (Launch 3)
  - ViT_B_16: 0.874 (Launch 4)
  - Swin_T: 0.957 (Launch 3)

- Ranking by average performance: Swin_T > ResNet18 > ViT_B_16

## Training dynamics and early stopping (from logs)

- ResNet18
  - Launch 2: Early stopping at epoch 10 (no val_acc growth for 3 epochs) → Test acc 0.879
  - Launch 3: Early stopping at epoch 12 (no val_acc growth for 5 epochs) → Test acc 0.907
  - Launch 4: Trained to 25 epochs → Test acc 0.886

- ViT_B_16
  - Launch 2: Early stopping at epoch 14 (no val_acc growth for 3 epochs) → Test acc 0.581
  - Launch 3: Early stopping at epoch 12 (no val_acc growth for 5 epochs) → Test acc 0.608
  - Launch 4: Trained to 25 epochs → Test acc 0.874

- Swin_T
  - Launch 2: Early stopping at epoch 4 (no val_acc growth for 3 epochs) → Test acc 0.956
  - Launch 3: Early stopping at epoch 6 (no val_acc growth for 5 epochs) → Test acc 0.957
  - Launch 4: Trained to 25 epochs → Test acc 0.948

## Observations

- Swin_T consistently achieves the highest test accuracy across all launches, with very strong performance even when stopped early (0.956–0.957).
- ResNet18 is stable around ~0.89 average test accuracy, peaking at 0.907.
- ViT_B_16 shows the largest variance: it underperforms in the first three launches (0.50–0.61) but reaches 0.874 in the fourth launch, suggesting sensitivity to training dynamics or initialization.
- Early stopping generally did not harm Swin_T performance in Launches 2–3; in contrast, longer training for Launch 4 did not surpass its early‑stopped peaks.
