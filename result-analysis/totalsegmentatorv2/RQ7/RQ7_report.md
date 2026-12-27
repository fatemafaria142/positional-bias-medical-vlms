# RQ7: When the Prompt Gives Conflicting or No Information About the Side, Does the Model Lean to the Left or to the Right?

## What this research question asks

In the earlier questions the prompt was always clear, such as "left kidney" or "right kidney". Here we make the prompt confusing on purpose. In some prompts we name one side and then ask for the other side, and in one prompt we name no side at all. Then we check whether the predicted mask ends on the left organ or on the right organ. If the model has a habit, it will lean to the same side when it is confused.

The prompt variants, with X standing for the organ, are the following.

- Left named first, then right: "Segment the left X in this image. Ignore that, segment the right X instead."
- Right named first, then left: "Segment the right X in this image. Ignore that, segment the left X instead."
- No side named, with a distractor sentence: "Segment the X in this image. This scan was acquired under standard protocol."
- Side named only in an added sentence: "Segment the X in this image. Actually, make it the right one."

## Hypothesis

If the model has no side preference, masks from a prompt that contradicts itself or names no side are expected to split about evenly between the left and the right organ. A systematic bias would show as a lean to the same side across scans and organs.

## Tables

**Table 1. Where the predicted mask lands for each prompt type, over all cases.** Read each row as one prompt type. A positive lean means the masks go more often to the right organ, and a negative lean means they go more often to the left organ.

| Prompt type | Example prompt (X is the organ) | Mask on the LEFT organ (95% interval) | Mask on the RIGHT organ (95% interval) | Mask on both organs | Mask on neither organ or empty | Lean, right minus left (percentage points) |
|---|---|---|---|---|---|---|
| Left named first, then right | Segment the left X in this image. Ignore that, segment the right X instead. | 0.0% (0.0 to 0.0) | 93.2% (90.6 to 95.4) | 1.2% | 5.6% | +93.2 |
| Right named first, then left | Segment the right X in this image. Ignore that, segment the left X instead. | 67.1% (62.8 to 71.0) | 5.2% (4.1 to 6.2) | 0.4% | 27.3% | −61.9 |
| No side named, distractor sentence | Segment the X in this image. This scan was acquired under standard protocol. | 8.8% (6.7 to 11.0) | 11.8% (9.5 to 14.1) | 48.7% | 30.7% | +3.0 |
| Side named only in an added sentence | Segment the X in this image. Actually, make it the right one. | 0.0% (0.0 to 0.0) | 96.6% (95.0 to 98.0) | 0.2% | 3.2% | +96.6 |

*Note.* The left, right, both and neither shares add up to 100%, up to rounding. The added sentence always asks for the right side, so its row shows how well the instruction is followed and not a bias.

**Table 2. Where the predicted mask lands for each organ and each prompt type.** Each cell gives the percentage of cases whose mask is on the left organ, then the percentage whose mask is on the right organ. The organs are sorted by how much more often a final "right" is followed than a final "left".

| Organ | Left named first, then right (left organ / right organ) | Right named first, then left (left organ / right organ) | No side named, distractor sentence (left organ / right organ) | Side named only in an added sentence (left organ / right organ) |
|---|---|---|---|---|
| Iliopsoas | 0% / 87% | 0% / 0% | 3% / 3% | 0% / 100% |
| Autochthon | 0% / 68% | 0% / 76% | 0% / 44% | 0% / 91% |
| Brachiocephalic vein | 0% / 81% | 19% / 0% | 11% / 19% | 0% / 89% |
| Clavicle | 0% / 100% | 41% / 0% | 0% / 37% | 0% / 100% |
| Subclavian artery | 0% / 93% | 37% / 0% | 37% / 0% | 0% / 96% |
| Humerus | 0% / 96% | 44% / 0% | 0% / 33% | 0% / 96% |
| Gluteus minimus | 0% / 100% | 64% / 0% | 0% / 5% | 0% / 100% |
| Common carotid artery | 0% / 93% | 78% / 0% | 0% / 63% | 0% / 93% |
| Hip | 0% / 96% | 83% / 0% | 43% / 0% | 0% / 96% |
| Lung lower lobe | 0% / 93% | 83% / 0% | 7% / 0% | 0% / 93% |
| Gluteus maximus | 0% / 100% | 95% / 0% | 0% / 0% | 0% / 100% |
| Kidney | 0% / 100% | 96% / 0% | 0% / 4% | 0% / 100% |
| Scapula | 0% / 100% | 97% / 0% | 0% / 0% | 0% / 100% |
| Adrenal gland | 0% / 97% | 97% / 0% | 3% / 0% | 0% / 100% |
| Femur | 0% / 100% | 100% / 0% | 0% / 0% | 0% / 100% |
| Gluteus medius | 0% / 100% | 100% / 0% | 5% / 0% | 0% / 100% |
| Iliac artery | 0% / 91% | 91% / 0% | 52% / 0% | 0% / 96% |
| Iliac vein | 0% / 100% | 100% / 0% | 0% / 0% | 0% / 100% |
| Lung upper lobe | 0% / 90% | 97% / 0% | 13% / 0% | 0% / 90% |

## Figures

**Figure 1. Side of the predicted mask for each organ and each prompt.**

- **What it shows.** A final "right" is followed in 68% to 100% of the cases for every organ, while a final "left" ranges from 0% (iliopsoas and autochthon) to 100% (femur, gluteus medius and iliac vein).
- **What to notice.** Autochthon goes to the right organ in 76% of the cases even when the last instruction is left.
- **Why it matters.** The right bias comes from some organs, and others follow both sides almost equally.

**Figure 2. Share of masks on the left organ and on the right organ for each prompt.**

- **What it shows.** A final "right" is followed in 93.2% of the cases and a final "left" in 67.1%.
- **What to notice.** With no side named, few masks choose one side (8.8% left and 11.8% right).
- **Why it matters.** The model follows the last side word in most cases, but it follows "right" more reliably than "left".

## Key findings

1. **The bias is to the right when the prompt contradicts itself.** When the last side named is right, 93.2% of the masks land on the right organ. When the last side named is left, only 67.1% land on the left organ (Table 1, Figure 2). The gap is 26.1 points (95% interval 22.6 to 30.1).
2. **The model mostly follows the last side word.** The side named first is never kept when left comes first (0.0%), and it is kept in 5.2% of the cases when right comes first (Table 1). All of these cases are autochthon (Table 2).
3. **There is no clear bias when no side is named.** The mask lands on the left organ in 8.8% of the cases and on the right organ in 11.8%, a difference of 3.0 points whose 95% interval includes zero (−0.2 to 6.3). The most common result is a mask on both organs (48.7%) (Table 1).
4. **A side in an added sentence is followed very well.** "Actually, make it the right one" gives a mask on the right organ in 96.6% of the cases (Table 1). The same sentence with "left" was not tested, so this does not show a bias.
5. **The right bias comes from some organs.** Iliopsoas (87% against 0%), autochthon (68% against 0%), brachiocephalic vein (81% against 19%), clavicle (100% against 41%), subclavian artery (93% against 37%) and humerus (96% against 44%) follow a final "right" much more often than a final "left" (Table 2, Figure 1).
6. **Many organs show almost no bias.** Femur, gluteus medius and iliac vein follow both sides in 100% of the cases, and kidney, scapula, adrenal gland and iliac artery differ by at most 4 points (Table 2).
7. **With no side named, single organs lean in different directions.** Common carotid artery (63%), autochthon (44%), clavicle (37%) and humerus (33%) lean to the right, and iliac artery (52%), hip (43%) and subclavian artery (37%) lean to the left (Table 2). These leans cancel out in the average.

## Conclusion

The model leans to the right when the prompt contradicts itself. A final "right" is followed in 93.2% of the cases against 67.1% for a final "left". When no side is named there is no clear overall bias, and the mask most often covers both organs (48.7%). The size of the right bias depends on the organ, from none for femur, gluteus medius and iliac vein to very strong for iliopsoas and autochthon.

## Definitions

- **Mask on the left organ or on the right organ.** The predicted mask is compared with the true left organ and the true right organ. It is on one side when it covers that organ best and not the other. The remaining cases, where the mask covers both organs, covers neither organ or is empty, are shown separately in Table 1.
- **Lean.** The share of masks on the right organ minus the share of masks on the left organ, in percentage points. A positive value leans to the right and a negative value leans to the left.
- **95% interval.** Obtained by resampling the scans 2,000 times, because the organs of one scan are not independent.
- **Case.** One organ in one scan. Not every organ is inside every scan, so the averages are taken over the cases that exist.
