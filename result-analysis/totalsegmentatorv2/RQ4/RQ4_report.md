# RQ4: Which Decoder Stages Causally Influence Laterality Through Activation Patching?

## What this research question asks

VoxTell turns the prompt, for example "Segment the left kidney in this image.", into a vector and passes it through six decoder layers, numbered 0 to 5. Each layer adds its own update to this vector. We take the update of one layer for the left prompt and replace it with the update from the right prompt. Then we check whether the predicted mask moves to the other side. We repeat this for each layer alone, for several layers together and for the whole state.

## Hypothesis

If the side is held by particular prompt decoder layers, replacing the update of such a layer with the update of the opposite-side prompt is expected to move the mask to the other side. If no single layer moves the mask, the side is spread over several layers or held elsewhere. Replacing the whole state is expected to move almost every mask, because it only checks that the patching works.

## Tables

**Table 1. Effect of replacing the update of each prompt decoder layer, of several layers together, and of the whole state, over the prompts where the unpatched prediction is on the prompted side.**

| Layers whose update is replaced | Mask moves to the other side | Mask stays on the prompted side | Mask on both sides, on neither side or empty | Dice of the prompted side | Dice of the other side |
|---|---|---|---|---|---|
| None (unpatched) | 0.0% | 100.0% | 0.0% | 0.843 ± 0.124 | 0.000 ± 0.000 |
| Layer 0 only | 0.0% | 85.9% | 14.1% | 0.716 ± 0.238 | 0.006 ± 0.038 |
| Layer 1 only | 0.0% | 99.0% | 1.0% | 0.828 ± 0.140 | 0.000 ± 0.000 |
| Layer 2 only | 0.0% | 99.0% | 1.0% | 0.826 ± 0.142 | 0.000 ± 0.000 |
| Layer 3 only | 0.0% | 98.0% | 2.0% | 0.823 ± 0.145 | 0.000 ± 0.000 |
| Layer 4 only | 0.0% | 96.0% | 4.0% | 0.816 ± 0.152 | 0.000 ± 0.000 |
| Layer 5 only | 0.0% | 97.0% | 3.0% | 0.822 ± 0.143 | 0.000 ± 0.000 |
| Layers 3–5 together | 0.0% | 62.8% | 37.2% | 0.540 ± 0.305 | 0.002 ± 0.019 |
| Layers 0–5 together | 55.8% | 0.5% | 43.7% | 0.014 ± 0.070 | 0.490 ± 0.377 |
| Whole state at Layer 0 | 96.5% | 0.0% | 3.5% | 0.000 ± 0.000 | 0.831 ± 0.152 |
| Whole state at Layer 5 | 96.5% | 0.0% | 3.5% | 0.000 ± 0.000 | 0.831 ± 0.152 |

*Note.* Dice values are mean ± SD. This experiment uses the first seven organ pairs of each scan, which gives 14 different organs. Kidney, kidney cyst, lung upper lobe, scapula, subclavian artery and iliac vein are not included.

**Table 2. Where the predicted mask lies (share on the left organ, on the right organ and outside both organs) and the share of masks that move to the other side, for left prompts and for right prompts.**

| Layers whose update is replaced | Left prompts, mask on the left organ | Left prompts, mask on the right organ | Left prompts, mask outside both organs | Left prompts, mask moves to the other side | Right prompts, mask on the left organ | Right prompts, mask on the right organ | Right prompts, mask outside both organs | Right prompts, mask moves to the other side |
|---|---|---|---|---|---|---|---|---|
| None (unpatched) | 92.6% | 0.0% | 7.4% | 0.0% | 0.0% | 91.8% | 8.2% | 0.0% |
| Layer 0 only | 92.8% | 1.9% | 5.3% | 0.0% | 0.6% | 93.3% | 6.1% | 0.0% |
| Layer 1 only | 93.2% | 0.0% | 6.8% | 0.0% | 0.0% | 92.9% | 7.1% | 0.0% |
| Layer 2 only | 93.3% | 0.0% | 6.7% | 0.0% | 0.0% | 92.8% | 7.2% | 0.0% |
| Layer 3 only | 93.3% | 0.0% | 6.7% | 0.0% | 0.0% | 92.9% | 7.1% | 0.0% |
| Layer 4 only | 93.4% | 0.0% | 6.6% | 0.0% | 0.0% | 92.8% | 7.2% | 0.0% |
| Layer 5 only | 93.1% | 0.0% | 6.9% | 0.0% | 0.0% | 92.8% | 7.2% | 0.0% |
| Layers 3–5 together | 95.2% | 0.2% | 4.6% | 0.0% | 0.3% | 95.0% | 4.7% | 0.0% |
| Layers 0–5 together | 1.5% | 94.4% | 4.0% | 75.3% | 82.1% | 14.3% | 3.6% | 37.3% |
| Whole state at Layer 0 | 0.0% | 91.3% | 8.7% | 99.0% | 92.9% | 0.0% | 7.1% | 94.1% |
| Whole state at Layer 5 | 0.0% | 91.3% | 8.7% | 99.0% | 92.9% | 0.0% | 7.1% | 94.1% |

*Note.* The three shares of each prompt group add up to 100%, up to rounding. Empty masks are left out of the shares, so the shares describe only the masks that remain.

**Table 3. Share of masks that move to the other side for each organ when the updates of Layers 0–5 are replaced together.**

| Organ | Left prompts, mask moves to the right side | Right prompts, mask moves to the left side |
|---|---|---|
| Adrenal gland | 92% | 8% |
| Autochthon | 100% | 87% |
| Brachiocephalic vein | 0% | 0% |
| Clavicle | 18% | 0% |
| Common carotid artery | 64% | 0% |
| Femur | 100% | 100% |
| Gluteus maximus | 100% | 100% |
| Gluteus medius | 100% | 100% |
| Gluteus minimus | 100% | 0% |
| Hip | 100% | 0% |
| Humerus | 100% | 33% |
| Iliac artery | 0% | 0% |
| Iliopsoas | 67% | 0% |
| Lung lower lobe | 0% | 0% |

*Note.* Each organ has only a small number of cases here, so single percentages are rough.

## Figure

**Figure 1. Where the predicted mask lies when the updates of prompt decoder layers are replaced with the updates of the other prompt, as the mean over the non-empty masks.**

- **What it shows.** For every single layer, and for Layers 3 to 5 together, 93% to 95% of the mask stays on the prompted organ.
- **What to notice.** With Layers 0 to 5 together, 94% of the left prompt's mask lies on the right organ, and 82% of the right prompt's mask lies on the left organ while 14% stays on the right.
- **Why it matters.** No single layer holds the side, and the side changes only when all layers are replaced.

## Key findings

1. **One layer on its own never moves the mask to the other side.** The share that moves is 0.0% at all six layers (Table 1). The side is therefore not stored in the update of any single layer.
2. **Layer 0 matters most among the single layers.** Replacing it lowers the Dice of the prompted side from 0.843 to 0.716, and 14.1% of the masks are no longer on one side only. For Layers 1 to 5 the Dice stays between 0.816 and 0.828, and at least 96.0% of the masks stay on the prompted side (Table 1).
3. **Layers 3 to 5 together damage the mask but do not move it.** The Dice of the prompted side falls to 0.540 and only 62.8% of the masks stay on the prompted side, but none move to the other side (Table 1).
4. **All six layers together move about half of the masks.** 55.8% of the masks move to the other side, 0.5% stay, and 43.7% are on both sides, on neither side or empty (Table 1). The side is therefore carried by the updates of all layers together.
5. **Left prompts move more easily than right prompts.** With all six layers replaced, 75.3% of the left prompts move to the right side, against 37.3% of the right prompts moving to the left side (Table 2). The model is easier to push from left to right than from right to left.
6. **The result depends on the organ.** Femur, gluteus maximus and gluteus medius move in every case in both directions, gluteus minimus and hip move only from left to right, and brachiocephalic vein, iliac artery and lung lower lobe never move (Table 3).
7. **Replacing the whole state confirms that the method works.** It moves 96.5% of the masks, 99.0% for left prompts and 94.1% for right prompts (Table 1, Table 2).

## Conclusion

No single decoder layer decides the side of the prediction. Replacing one layer, or Layers 3 to 5 together, never moves the mask to the other side. Replacing all six layers moves 55.8% of the masks, and it does so more often for left prompts (75.3%) than for right prompts (37.3%). The side is spread across the layers of the prompt decoder, and Layer 0 has the largest effect of the single layers.

## Definitions

- **Unpatched.** The model's own prediction for a prompt when nothing is replaced. It is not the ground truth, so its Dice is below 1.
- **Ground truth.** The true organ outline from the dataset labels. Dice and the shares below compare every predicted mask with it.
- **Activation patching.** Replacing a piece of the model's internal values for one prompt with the values from the other prompt, and then checking how the output changes. Here the replaced piece is the update that a prompt decoder layer adds to the prompt's query vector.
- **Update of a layer.** The change that one prompt decoder layer makes to the query vector, calculated as the vector after the layer minus the vector before it. Each prompt has its own update at each layer.
- **Layer on and layer off.** A layer is "on" when its update for the prompt is replaced with the update that the same layer makes for the other-side prompt, and "off" when it is left unchanged. Concretely, a left prompt at an "on" layer receives its own vector before the layer plus the right prompt's update. In the main test, one layer is on and the other five are off.
- **Layers together.** The same replacement is made at several layers at once. Layers 3 to 5 are on together in one condition, and Layers 0 to 5 are on together in the other.
- **Whole state.** The entire query vector of the left prompt after one layer is replaced with the right prompt's vector after the same layer. The later layers see the same image, so this should reproduce the right prompt's output, and it only checks that the patching is done correctly.
- **Where the mask ends up.** The predicted mask is assigned to a side according to how much of each side's true organ it covers. It moves to the other side when it lands on the other side's organ, it stays on the prompted side when it lands on the prompted side's organ, and otherwise it is on both sides, on neither side or empty. The share that moves to the other side is called the flip rate.
- **Share of the predicted mask.** The part of the predicted mask that lies on the true left organ, on the true right organ, or outside both organs. These three shares add up to 100% for each mask, and they are averaged over the prompts. Empty masks have no shares and are left out of the averages.
- **Dice of the prompted side and Dice of the other side.** How well the predicted mask overlaps the true organ on the prompted side and on the other side. A value of 1 is a perfect match and 0 means no overlap. The two Dice values are separate scores and do not add up to 1.
- **Case.** One organ in one scan. Not every organ is inside every scan, so the averages are taken over the cases that exist.
