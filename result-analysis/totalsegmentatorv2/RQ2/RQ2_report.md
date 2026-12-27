# RQ2: Do Text and Image Representations Encode Different Information About Laterality?

## What this research question asks

VoxTell gets its input from two sources, the text prompt and the image. First, we check whether the words "left X" and "right X" are different from each other as text. Then we check whether that difference is still there at the end of the model, where the mask is produced. The image is the same for both prompts, so it cannot tell the model which side to pick.

## Hypothesis

The text embeddings of "left X" and "right X" are expected to differ, while the image features cannot differ, because the image encoder never receives the prompt. If the decoder output of the two prompts is more similar than their raw text, part of the side difference is lost on the way through the decoder.

## Table

**Table 1. Left-versus-right similarity of the prompts as raw text embeddings and as U-Net decoder outputs for each organ, sorted by text cosine similarity.** The last column is the decoder finest-logit cosine similarity minus the raw text cosine similarity, so a positive value means the two prompts are more alike at the decoder output than as raw text.

| Organ | Raw text cosine similarity | Raw text L2 distance | Decoder Stage 0 cosine similarity | Decoder finest logit cosine similarity | Change (finest logit minus raw text) |
|---|---|---|---|---|---|
| Autochthon | 0.763 | 94.8 | 0.678 | 0.945 | +0.183 |
| Adrenal gland | 0.824 | 81.5 | 0.698 | 0.966 | +0.142 |
| Hip | 0.825 | 82.1 | 0.665 | 0.958 | +0.134 |
| Scapula | 0.835 | 78.4 | 0.773 | 0.955 | +0.119 |
| Clavicle | 0.837 | 78.0 | 0.656 | 0.953 | +0.116 |
| Kidney | 0.837 | 78.8 | 0.715 | 0.965 | +0.128 |
| Humerus | 0.843 | 77.1 | 0.772 | 0.951 | +0.108 |
| Femur | 0.844 | 77.6 | 0.739 | 0.966 | +0.123 |
| Lung upper lobe | 0.844 | 76.8 | 0.737 | 0.931 | +0.087 |
| Kidney cyst | 0.849 | 75.4 | 0.735 | 0.949 | +0.100 |
| Subclavian artery | 0.861 | 72.3 | 0.691 | 0.954 | +0.093 |
| Lung lower lobe | 0.866 | 71.5 | 0.792 | 0.933 | +0.067 |
| Iliac artery | 0.870 | 70.5 | 0.721 | 0.973 | +0.103 |
| Iliopsoas | 0.873 | 69.6 | 0.739 | 0.953 | +0.080 |
| Common carotid artery | 0.890 | 63.5 | 0.736 | 0.976 | +0.086 |
| Brachiocephalic vein | 0.900 | 61.3 | 0.682 | 0.965 | +0.064 |
| Iliac vein | 0.902 | 61.4 | 0.762 | 0.976 | +0.074 |
| Gluteus maximus | 0.915 | 56.1 | 0.734 | 0.935 | +0.020 |
| Gluteus medius | 0.924 | 53.2 | 0.712 | 0.953 | +0.029 |
| Gluteus minimus | 0.930 | 51.8 | 0.691 | 0.952 | +0.022 |
| **Mean of 20 organs** | 0.862 | 71.6 | 0.721 | 0.956 | +0.094 |

*Note.* Raw text values depend only on the prompt, so they are the same for every scan. Decoder values are means over scans. The last row gives every organ the same weight. Kidney cyst is very rare in this dataset, so its decoder values are much less certain.

## Figure

**Figure 1. Left-versus-right cosine similarity of the raw text and of the finest logit of the U-Net decoder for each organ.**

- **What it shows.** The red circle is above the green circle in every column, so the finest logit is more similar than the raw text for all 20 organs.
- **What to notice.** Autochthon has the lowest raw text similarity (0.763) and the largest increase (+0.183), and the three gluteus muscles have the highest raw text similarity and the smallest increases (+0.020 to +0.029).
- **Why it matters.** The side difference that exists in the text is partly lost by the decoder output.

## Key findings

1. **The raw text of the left and right prompts is different.** The cosine similarity of the "left X" and "right X" embeddings ranges from 0.763 (autochthon) to 0.930 (gluteus minimus), with a mean of 0.862, and the L2 distance ranges from 51.8 to 94.8 (Table 1). The side information is therefore present in the text before VoxTell uses it.
2. **The image features carry no left/right difference.** The image encoder never receives the prompt, and the check for every scan confirmed that the image features do not change. The side instruction can therefore come only from the text.
3. **The difference becomes smaller by the final decoder output.** The mean cosine similarity rises from 0.862 as raw text to 0.956 at the finest logit, an increase of 0.094, and it rises for all 20 organs (Table 1, Figure 1).
4. **The size of the increase depends on the organ.** It is largest for autochthon (+0.183), adrenal gland (+0.142) and hip (+0.134), and smallest for gluteus maximus (+0.020), gluteus minimus (+0.022) and gluteus medius (+0.029) (Table 1). Organs whose two prompts are already similar as text have less room to become more similar.
5. **The early decoder stage separates the prompts more than the raw text.** The mean cosine similarity at Stage 0 is 0.721, below the raw text value of 0.862, and it is lower for all 20 organs (Table 1). The decoder first increases the left/right difference and then reduces it.

## Conclusion

Text and image representations encode laterality differently. The text embeddings of "left X" and "right X" differ (cosine 0.763 to 0.930), while the image features are the same for both prompts, so the side comes from the text alone. Part of the difference is lost on the way to the output, where the two prompts are more similar than as raw text for every organ (0.956 against 0.862 on average).

## Definitions

- **Raw text embedding.** The prompt as encoded by the frozen Qwen3 text encoder, before any VoxTell-specific processing. The similarity between the "left X" and "right X" embeddings is measured with cosine similarity (1.0 = identical) and L2 distance (0 = identical; larger = more different). Because the embedding depends only on the prompt, each organ has a single value, the same for every scan.
- **Image features.** The 3D U-Net encoder never receives the text prompt, so the image features for a scan are the same whichever prompt is used. This was checked directly: the image features computed twice for the same scan were identical for every scan, so the left-versus-right image-feature similarity is exactly 1.00.
- **Final decoder output.** The cosine similarity between the left-prompt and right-prompt maps at the finest logit of the U-Net decoder, averaged over scans. Fusion cosine at Stage 0 (the first decoder stage) is given for comparison. These are the same quantities as in RQ1.
