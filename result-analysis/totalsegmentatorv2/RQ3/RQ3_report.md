# RQ3: How Does the KL Divergence Between Left and Right Prompt Attention Change Across the Prompt Decoder Layers?

## What this research question asks

When the model reads a prompt such as "Segment the left kidney in this image.", each of its six decoder layers decides which parts of the image the prompt should look at. We give the model two prompts that differ only in the side word, "left X" and "right X", and compare where each of them looks. The KL divergence is one number per layer that tells how different these two ways of looking are. A value near 0 means the two prompts look at the image in the same way, and a larger value means they look at different parts. This question asks how that number changes from the first layer to the last.

## Hypothesis

The prompt decoder is expected to reduce the difference between the left and the right prompt, so the KL divergence between their attention patterns is expected to be highest in the first layer and to fall in the later layers. A rise near the end would mean that a difference between the prompts returns.

## Tables

**Table 1. Attention KL divergence between the left and right prompts at each layer of the prompt decoder, in both directions (mean ± SD and median over scans and organs).**

| Attention KL divergence | Layer 1 | Layer 2 | Layer 3 | Layer 4 | Layer 5 | Layer 6 |
|---|---|---|---|---|---|---|
| Left from right, mean ± SD | 0.137 ± 0.053 | 0.057 ± 0.033 | 0.028 ± 0.014 | 0.021 ± 0.007 | 0.038 ± 0.021 | 0.015 ± 0.007 |
| Right from left, mean ± SD | 0.147 ± 0.066 | 0.060 ± 0.036 | 0.030 ± 0.016 | 0.022 ± 0.008 | 0.042 ± 0.025 | 0.015 ± 0.007 |
| Left from right, median | 0.138 | 0.047 | 0.025 | 0.021 | 0.032 | 0.015 |
| Right from left, median | 0.141 | 0.044 | 0.027 | 0.023 | 0.036 | 0.015 |

*Note.* Lower values mean the left and right prompts look at the image in a more similar way.

**Table 2. Attention KL divergence for each organ at each layer, as the mean of both directions, sorted by the Layer 1 value.**

| Organ | Layer 1 | Layer 2 | Layer 3 | Layer 4 | Layer 5 | Layer 6 |
|---|---|---|---|---|---|---|
| Hip | 0.293 | 0.125 | 0.041 | 0.030 | 0.032 | 0.022 |
| Gluteus minimus | 0.205 | 0.102 | 0.070 | 0.028 | 0.045 | 0.018 |
| Scapula | 0.196 | 0.077 | 0.039 | 0.031 | 0.068 | 0.021 |
| Gluteus maximus | 0.188 | 0.093 | 0.055 | 0.028 | 0.039 | 0.019 |
| Gluteus medius | 0.185 | 0.122 | 0.057 | 0.027 | 0.044 | 0.014 |
| Clavicle | 0.181 | 0.051 | 0.031 | 0.030 | 0.104 | 0.023 |
| Iliopsoas | 0.177 | 0.069 | 0.030 | 0.019 | 0.026 | 0.013 |
| Kidney | 0.171 | 0.118 | 0.032 | 0.028 | 0.059 | 0.017 |
| Humerus | 0.157 | 0.055 | 0.028 | 0.027 | 0.061 | 0.022 |
| Kidney cyst | 0.149 | 0.090 | 0.058 | 0.039 | 0.059 | 0.023 |
| Femur | 0.140 | 0.040 | 0.025 | 0.024 | 0.044 | 0.014 |
| Lung lower lobe | 0.137 | 0.038 | 0.030 | 0.024 | 0.034 | 0.018 |
| Lung upper lobe | 0.133 | 0.033 | 0.024 | 0.023 | 0.030 | 0.023 |
| Adrenal gland | 0.098 | 0.028 | 0.010 | 0.011 | 0.028 | 0.008 |
| Iliac artery | 0.090 | 0.046 | 0.016 | 0.011 | 0.011 | 0.006 |
| Subclavian artery | 0.085 | 0.033 | 0.021 | 0.018 | 0.040 | 0.009 |
| Autochthon | 0.084 | 0.027 | 0.018 | 0.017 | 0.020 | 0.012 |
| Iliac vein | 0.074 | 0.045 | 0.022 | 0.013 | 0.015 | 0.008 |
| Brachiocephalic vein | 0.069 | 0.024 | 0.014 | 0.014 | 0.027 | 0.007 |
| Common carotid artery | 0.064 | 0.021 | 0.012 | 0.011 | 0.031 | 0.007 |

*Note.* Kidney cyst is very rare in this dataset, so its row is much less certain than the others.

## Figure

**Figure 1. Attention KL divergence between the left and right prompts across the six decoder layers, in both directions.**

- **What it shows.** The KL divergence is 0.137 (left from right) and 0.147 (right from left) at Layer 1, and it falls to about 0.02 at Layer 4.
- **What to notice.** It rises again at Layer 5 (0.038 and 0.042) and reaches its lowest value at Layer 6 (0.015).
- **Why it matters.** The side word changes where the model looks mainly in the first layer, with a smaller second effect at Layer 5.

## Key findings

1. **The KL divergence is highest in the first layer.** At Layer 1 it is 0.137 (left from right) and 0.147 (right from left), more than twice the values at Layer 2 (0.057 and 0.060) (Table 1, Figure 1). Layer 1 is the highest layer for all 20 organs (Table 2).
2. **It falls through the middle layers.** It goes down to 0.028 and 0.030 at Layer 3 and to 0.021 and 0.022 at Layer 4 (Table 1). From there both prompts look at mostly the same parts of the image.
3. **A second, smaller rise appears at Layer 5.** The values go up to 0.038 and 0.042, about twice those of Layer 4 (Table 1). The rise is strongest for the clavicle, which goes from 0.030 to 0.104 (Table 2).
4. **The last layer has the lowest divergence.** At Layer 6 the mean and the median are both 0.015 in both directions (Table 1), so the low value is typical and not the result of a few cases.
5. **The organ matters in the first layer.** Hip has by far the highest Layer 1 value (0.293), followed by gluteus minimus (0.205) and scapula (0.196), while the common carotid artery (0.064) and the brachiocephalic vein (0.069) have the lowest (Table 2). Most large bones and muscles are high and the blood vessels are low, with autochthon (0.084) as the main exception.
6. **The two directions agree.** They differ by 0.010 at Layer 1 and by at most 0.004 from Layer 2 on (Table 1), so the result does not depend on which prompt is the reference.

## Conclusion

The KL divergence between the left and right prompt attention is largest in the first decoder layer (0.137 and 0.147), falls until Layer 4, rises a little at Layer 5 (0.038 and 0.042) and is lowest at Layer 6 (0.015). The difference between "left" and "right" is mainly expressed early in the prompt decoder, and it is stronger for the hip and the gluteus muscles than for the blood vessels.

## Definitions

- **Attention distribution.** In each decoder layer, the prompt gives a weight to every part of the image. The weights add up to 1, so they form a distribution that shows where the prompt is looking. For example, a prompt may give most of its weight to the region around the kidney and little to the rest of the image.
- **Left attention and right attention.** The left attention, written p, is the attention distribution of the "left X" prompt. The right attention, written q, is the attention distribution of the "right X" prompt. Both are taken in the same layer, for the same scan.
- **KL divergence.** A number that compares two distributions. It is 0 when the two are identical and grows as they differ. It is not a share or a percentage, so it is not limited to 1. The layer averages in this study range from 0.015 to 0.147.
- **Left from right.** The KL divergence of the left attention from the right attention, which is the sum over all parts of the image of p × log(p / q). It compares the two patterns and counts mostly the parts of the image where the left prompt gives a large weight.
- **Right from left.** The KL divergence of the right attention from the left attention, which is the sum over all parts of the image of q × log(q / p). It counts mostly the parts of the image where the right prompt gives a large weight.
- **Why both directions are reported.** The two directions are not equal in general. If both prompts look at the same parts, both values are close to 0. If one prompt looks closely at a part where the other gives little weight, the value that counts the first prompt's parts becomes large. Reporting both shows whether the result depends on which prompt is taken as the reference.
- **Layer 1 to Layer 6.** The six layers of the prompt decoder, from first to last. Attention exists only inside these layers, so KL divergence is not defined before Layer 1.
