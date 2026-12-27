# RQ5: Does the Segmentation of an Organ Depend More on the Image Block That Contains the Organ Than on the Surrounding Blocks?

## What this research question asks

For one organ, such as the kidney, we draw a box around it and cut the box into 8 blocks. We hide blocks by replacing them with noise, and the Shapley value of a block is how much the Dice score drops when that block is hidden. The question is whether the model depends more on the organ block, which is the block holding most of the organ, than on the 7 surrounding blocks. The answer is given as one number per organ, the Shapley value of the organ block minus the mean Shapley value of the surrounding blocks. A positive number means that the model relies more on the organ itself, and a negative number means that it relies more on the surroundings.

## Hypothesis

If the model finds an organ by looking at the organ itself, the Shapley value of the organ block is higher than the mean Shapley value of the 7 surrounding blocks. If the model also relies on the surrounding tissue, the difference is small or negative.

**Measure.** For each organ, the difference between the Shapley value of the organ block and the mean Shapley value of the 7 surrounding blocks, in Dice units, and the share of cases where the organ block has the higher Shapley value.

## Tables

**Table 1. Shapley value of the organ block and of the surrounding blocks for each organ, in Dice units.** Each value is the mean over the scans and over the left and the right organ. The organs are sorted by the difference, and a positive difference means that the organ block matters more than the surrounding blocks.

| Organ | Shapley value of the organ block | Mean Shapley value of the 7 surrounding blocks | Difference, organ block minus surrounding blocks | Cases where the organ block is higher | Sum of the 8 Shapley values |
|---|---|---|---|---|---|
| Iliac artery | 0.394 | 0.061 | +0.333 | 100% | 0.823 |
| Clavicle | 0.367 | 0.065 | +0.301 | 100% | 0.825 |
| Subclavian artery | 0.292 | 0.046 | +0.246 | 100% | 0.614 |
| Common carotid artery | 0.314 | 0.079 | +0.236 | 83% | 0.865 |
| Iliac vein | 0.302 | 0.085 | +0.218 | 94% | 0.896 |
| Scapula | 0.291 | 0.085 | +0.206 | 100% | 0.887 |
| Autochthon | 0.269 | 0.075 | +0.195 | 100% | 0.792 |
| Humerus | 0.307 | 0.116 | +0.191 | 94% | 1.120 |
| Iliopsoas | 0.252 | 0.068 | +0.184 | 88% | 0.725 |
| Gluteus medius | 0.195 | 0.077 | +0.117 | 72% | 0.737 |
| Femur | 0.206 | 0.097 | +0.109 | 78% | 0.885 |
| Hip | 0.182 | 0.093 | +0.090 | 94% | 0.832 |
| Kidney | 0.181 | 0.094 | +0.087 | 67% | 0.838 |
| Gluteus maximus | 0.172 | 0.090 | +0.082 | 83% | 0.803 |
| Lung lower lobe | 0.134 | 0.057 | +0.077 | 85% | 0.535 |
| Brachiocephalic vein | 0.123 | 0.087 | +0.037 | 44% | 0.730 |
| Lung upper lobe | 0.086 | 0.089 | −0.004 | 50% | 0.712 |
| Gluteus minimus | 0.088 | 0.112 | −0.024 | 44% | 0.874 |
| Adrenal gland | 0.066 | 0.103 | −0.037 | 25% | 0.787 |
| **Mean over all cases** | 0.222 | 0.083 | +0.139 | 79% | 0.801 |

**Table 2. Shapley value of a block by the share of the organ inside it.** Each row is a group of blocks with a similar share of the organ.

| Share of the organ inside the block | Mean Shapley value | Median Shapley value | 95% interval of the mean | Blocks with a negative Shapley value |
|---|---|---|---|---|
| No voxel of the organ | 0.020 | 0.002 | 0.013 to 0.026 | 24% |
| Up to 5% | 0.043 | 0.024 | 0.038 to 0.049 | 12% |
| 5% to 15% | 0.087 | 0.076 | 0.082 to 0.091 | 3% |
| 15% to 30% | 0.145 | 0.139 | 0.138 to 0.152 | 3% |
| More than 30% | 0.266 | 0.287 | 0.240 to 0.291 | 0% |

## Figure

**Figure 1. Shapley value of the organ block compared with the surrounding blocks for each organ.**

- **What it shows.** The organ block is higher for 16 of the 19 organs, with a mean of 0.222 against 0.083 for the surrounding blocks.
- **What to notice.** The difference is largest for iliac artery (+0.333) and clavicle (+0.301), and it is slightly negative for lung upper lobe (−0.004), gluteus minimus (−0.024) and adrenal gland (−0.037).
- **Why it matters.** The model relies mostly on the block that holds the organ, but not for every organ.

## Key findings

1. **For most organs the organ block has a higher Shapley value than the surrounding blocks.** Over all cases the organ block has a mean of 0.222 against 0.083 for the surrounding blocks, a difference of +0.139 (95% interval 0.120 to 0.156), and it is higher in 79% of the cases (Table 1).
2. **The difference depends on the organ.** It is positive for 16 of the 19 organs. It is largest for iliac artery (+0.333), clavicle (+0.301), subclavian artery (+0.246) and common carotid artery (+0.236) (Table 1, Figure 1).
3. **Three organs do not depend more on their own block.** The difference is −0.037 for adrenal gland, −0.024 for gluteus minimus and −0.004 for lung upper lobe (Table 1). For these organs the surrounding blocks matter as much as the organ block or slightly more.
4. **A block with more of the organ has a higher Shapley value.** The mean rises from 0.020 for blocks with no voxel of the organ to 0.043, 0.087, 0.145 and 0.266 for blocks with more than 30% of the organ (Table 2). The share of blocks with a negative Shapley value falls from 24% to 0%.
5. **The Shapley values are estimates.** The sum of the 8 values of the humerus is 1.120, above the maximum possible Dice of 1 (Table 1). A single value has noise, and the means over many cases are more reliable.

## Conclusion

The segmentation depends more on the block that contains the organ than on the surrounding blocks (0.222 against 0.083 on average, higher in 79% of the cases), so the hypothesis is supported overall. It is supported most strongly for iliac artery and clavicle, and not supported for adrenal gland, gluteus minimus and lung upper lobe.

## Definitions

- **Dice score.** The overlap between the predicted mask and the true organ, from 0 (no overlap) to 1 (perfect match).
- **Shapley value of a block.** How much the Dice score rises when the block is visible instead of hidden, averaged over the different choices of the other blocks. It is given in Dice units. A large Shapley value means that the model needs the block, and a negative value means that showing the block makes the Dice lower. The values are Monte Carlo estimates from two randomly chosen sets of the other blocks, and not the exact values from all 256 combinations of blocks, so the 8 Shapley values of a case are close to, but do not always add up to, the Dice of the full scan.
- **Organ block.** The block that holds the largest part of the organ.
- **Surrounding blocks.** The other 7 blocks of the box.
- **Share of the organ inside a block.** The number of voxels of the organ in the block divided by the number of voxels of the whole organ.
- **95% interval.** Obtained by resampling the scans 2,000 times, because the organs of one scan are not independent.
- **Case.** One organ in one scan. Not every organ is inside every scan, so the averages are taken over the cases that exist.
