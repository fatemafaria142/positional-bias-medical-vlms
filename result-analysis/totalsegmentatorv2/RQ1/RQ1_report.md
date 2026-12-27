# RQ1: Do the 32 Text–Image Fusion Channels Distinguish Left and Right Anatomical Structures?

## What this research question asks

VoxTell finds an organ from a text prompt such as "left kidney". We run the same scan twice, once with "left" and once with "right". Then we check whether the model's inside values are different for the two prompts. If they are the same, the model is not using the word "left" or "right" at that point. If they are different, the word is changing what the model does. We check this at every step of the decoder, to see where the difference appears and where it disappears.

## Hypothesis

The left-prompt and right-prompt fusion channels are expected to differ, since the side word is the only change, and the difference is expected to be larger at some decoder stages than at others. Nearly identical channels at a stage would mean weak sensitivity to the side word at that stage, and would not prove that the text has no side information.

## Tables

**Table 1. Left-versus-right similarity of the 32 fusion channels at each U-Net decoder stage, reported as mean ± SD over scans and organ pairs.**

| Metric | Stage 0 | Stage 1 | Stage 2 | Stage 3 | Finest logit |
|---|---|---|---|---|---|
| Cosine similarity, average over the 32 channels of each stage | 0.721 ± 0.040 | 0.824 ± 0.069 | 0.906 ± 0.033 | 0.975 ± 0.005 | 0.955 ± 0.014 |
| Cosine similarity, lowest of the 32 channels of each stage | 0.311 ± 0.144 | 0.415 ± 0.200 | 0.693 ± 0.114 | 0.836 ± 0.058 | 0.955 ± 0.014 |
| Pearson correlation, average over channels | 0.750 ± 0.040 | 0.624 ± 0.101 | 0.640 ± 0.064 | 0.757 ± 0.055 | 0.224 ± 0.151 |
| Normalized L2 difference, average over channels | 0.771 ± 0.073 | 0.562 ± 0.120 | 0.414 ± 0.076 | 0.216 ± 0.043 | 0.311 ± 0.054 |

*Note.* Stage 0–3 each have 32 channels; the Finest logit has 1 channel, so its average and lowest cosine similarity are identical. Cosine similarity of 1.0 means the left and right prompts give identical channels; for normalized L2 difference, 0 means identical.

**Table 2. Left-versus-right cosine similarity of the fusion channels for each organ at each stage, sorted by the Stage 0 value.**

| Organ | Stage 0 | Stage 1 | Stage 2 | Stage 3 | Finest logit |
|---|---|---|---|---|---|
| Clavicle | 0.656 | 0.852 | 0.91 | 0.971 | 0.953 |
| Hip | 0.665 | 0.707 | 0.858 | 0.968 | 0.958 |
| Autochthon | 0.678 | 0.712 | 0.859 | 0.969 | 0.945 |
| Brachiocephalic vein | 0.682 | 0.864 | 0.935 | 0.979 | 0.965 |
| Gluteus minimus | 0.691 | 0.81 | 0.909 | 0.974 | 0.952 |
| Subclavian artery | 0.691 | 0.882 | 0.929 | 0.975 | 0.954 |
| Adrenal gland | 0.698 | 0.916 | 0.951 | 0.979 | 0.966 |
| Gluteus medius | 0.712 | 0.828 | 0.916 | 0.975 | 0.953 |
| Kidney | 0.715 | 0.873 | 0.917 | 0.977 | 0.965 |
| Iliac artery | 0.721 | 0.813 | 0.903 | 0.98 | 0.973 |
| Gluteus maximus | 0.734 | 0.725 | 0.856 | 0.969 | 0.935 |
| Kidney cyst | 0.735 | 0.868 | 0.931 | 0.972 | 0.949 |
| Common carotid artery | 0.736 | 0.932 | 0.953 | 0.983 | 0.976 |
| Lung upper lobe | 0.737 | 0.755 | 0.872 | 0.971 | 0.931 |
| Iliopsoas | 0.739 | 0.792 | 0.878 | 0.968 | 0.953 |
| Femur | 0.739 | 0.847 | 0.926 | 0.98 | 0.966 |
| Iliac vein | 0.762 | 0.87 | 0.921 | 0.983 | 0.976 |
| Humerus | 0.772 | 0.881 | 0.943 | 0.977 | 0.951 |
| Scapula | 0.773 | 0.855 | 0.922 | 0.971 | 0.955 |
| Lung lower lobe | 0.792 | 0.76 | 0.869 | 0.972 | 0.933 |

*Note.* Kidney cyst is very rare in this dataset, so its row is much less certain than the others.

## Figure

**Figure 1. Left-versus-right cosine similarity of the fusion channels for each organ at each U-Net decoder stage.**

- **What it shows.** At Stage 0 the organs range from 0.66 to 0.79, and at Stage 3 all of them are at 0.97 or 0.98.
- **What to notice.** Hip, autochthon, gluteus maximus and the two lung lobes stay the most different at Stages 1 and 2, and every organ falls slightly from Stage 3 to the finest logit.
- **Why it matters.** The left/right difference is large early and small late for all 20 organs, so this is a property of the decoder and not of one organ.

## Key findings

1. **The fusion channels separate left from right mainly at the early stages.** The mean cosine similarity rises from 0.721 at Stage 0 to 0.824 at Stage 1, 0.906 at Stage 2 and 0.975 at Stage 3 (Table 1). The side word therefore changes the channels most in the first fusion stage, and the effect fades at the later stages.
2. **A small part of the difference returns at the final output.** From Stage 3 to the finest logit the cosine similarity falls from 0.975 to 0.955 and the normalized L2 difference rises from 0.216 to 0.311 (Table 1). This happens for all 20 organs (Table 2). The two outputs are still very similar, but less so than the channels just before them.
3. **All organs follow the same overall pattern.** The organs range from 0.656 to 0.792 at Stage 0 and from 0.968 to 0.983 at Stage 3 (Table 2, Figure 1). Gluteus maximus and lung lower lobe dip slightly at Stage 1 before they rise.
4. **Some organs keep their difference longer.** At Stage 2 the lowest values are gluteus maximus (0.856), hip (0.858), autochthon (0.859), lung lower lobe (0.869) and lung upper lobe (0.872), while the common carotid artery is already at 0.953 (Table 2).
5. **A few channels react much more than the average.** The lowest cosine among the 32 channels is 0.311 at Stage 0 and 0.415 at Stage 1, far below the averages of 0.721 and 0.824 (Table 1). The average therefore hides channels in which the side word has a strong effect.
6. **Pearson correlation gives a different picture at the output.** It stays between 0.624 and 0.757 at Stages 0 to 3 and falls to 0.224 at the finest logit (Table 1). Correlation ignores the overall level of the map, so the high cosine similarity at the output comes partly from the level that both maps share.

## Conclusion

The 32 fusion channels carry a left/right difference, and it is largest at the early decoder stages. The mean cosine similarity between the two prompts rises from 0.721 at Stage 0 to 0.975 at Stage 3, and a small part of the difference returns at the finest logit (0.955). The pattern holds for all 20 organs.

## Definition of the decoder stages

VoxTell first encodes the image with a 3D U-Net encoder. The text prompt is embedded separately, so the image features are identical for the left and right prompt. A 6-layer transformer decoder then fuses text and image into a *mask embedding*. Finally, a U-Net convolutional decoder rebuilds the full-resolution mask, and at each of its **5 fusion stages** the mask embedding is projected and injected into the decoder.

- **Stage 0–3:** the first four fusion stages of the U-Net decoder. Each injects a **32-channel map**, which is the quantity compared between the left and right prompt. Stage 0 is the first (coarsest resolution); resolution increases through Stage 3.
- **Finest logit:** the fifth and last stage. It has no 32-channel map; it produces the single full-resolution logit map that is thresholded into the predicted mask.
- These stages belong to the convolutional decoder, not to the 6 layers of the transformer decoder.

### What "32 channels" means

The 32 channels are **inside each stage**, not spread across the stages. Stage 0, Stage 1, Stage 2 and Stage 3 each contain one feature map with 32 channels. The model produces one such map for the "left X" prompt and one for the "right X" prompt. Within a stage, channel *c* of the left map is compared with channel *c* of the right map, which gives 32 values per stage (one per channel). The table reports the average of these 32 values (and, for cosine similarity, also the lowest of them). The Finest logit has a single channel, so its average and its minimum are the same number.

Similarity is computed between the left-prompt and right-prompt maps on the same image. Cosine similarity of 1.0 means identical channels; lower values mean the prompt changed the channels more. (The stage order, with Stage 0 as the coarsest, follows the decoder's processing order and was not separately verified against each stage's tensor size.)
