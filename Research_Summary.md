# Does the Model Know Left from Right? Probing How Laterality Is Encoded in a Text-Promptable 3D Medical Segmentation Model

This research looks at whether a 3D medical segmentation model guided by text prompts really understands the words "left" and "right." When the model is asked for the left or the right version of the same brain structure on the same scan, only one word in the prompt changes. The study asks whether the model follows that word correctly, where inside the model the side information is carried, and whether the model leans toward one side when it is unsure. The analysis follows the side information step by step: from the raw text, through the layers where text and image are combined, to the decoder and the final mask. It also includes causal tests that swap internal features between the left and right prompts, attribution methods that split the credit among the image, the organ name, the side word and the rest of the sentence, and stress tests with deliberately confusing or contradictory prompts.

The findings show that the model handles left and right well when the prompt is clear and almost never segments the wrong side. The side information comes entirely from the text. It is strongest at the earliest stages and fades deeper in the network, and it is spread across the decoder layers rather than held in any single one. Under pressure a hidden preference for the right side appears, both when internal features are swapped and when prompts contradict themselves. This means the model is less robust to wording than claimed. The organ name drives most of the prediction, while the side word and the image play smaller roles, and the filler words around the organ name can even hurt. The model's most serious practical weakness is not confusing the sides but missing some organs altogether, such as the cerebral cortex, the ventricles, the choroid plexus and small vessels.

## Models Used

Only one model is analysed in the seven research questions. The other models below are in the workspace and are listed for context.

### Model under study (3D, text-promptable)
- **VoxTell** — free-text promptable 3D segmentation model for CT, MRI and PET. This is the model analysed in RQ1 to RQ7.
  - **Image encoder:** ResEncL, with six stages.
  - **Text encoder:** Qwen3-Embedding-4B (frozen).
  - **Prompt decoder:** 6 layers, 8 attention heads, producing 32-channel guidance tensors for each decoder scale.

### 3D models in the workspace
- **VoxTell** — the studied model (see above).
- **Text3DSAM** — text-guided 3D medical segmentation with a SAM-inspired architecture (`Text3DSAM/`).
- **Medical SAM 3, 3D version (MedSAM3)** — SAM3 fine-tuned on 3D annotations (`Medical-SAM3/medical/`).
- **nnU-Net** — not a compared model. It produced the Neurite-OASIS labels, which were then manually corrected.

### 2D models (positional-bias study on other branches)
- **CLIPSeg**
- **Florence-2**
- **Grounding DINO**
- **Kosmos-2**
- **LocateAnything-3B**
- **NorthMicroVision**
- **PaliGemma 2**
- **Moondream2** (the `/point` and `/detect` endpoints)
- **Molmo2-8B**
- **Qwen2.5-VL-7B**
- **OWLv2**

## Top Experiments for Testing Positional (Left/Right) Bias

### 1. RQ7: Contradicting and Confusing Prompts (strongest evidence of bias)
- Four prompt types: left then right, right then left, no side named with a distractor sentence, and a side named only in an added sentence.
- When the prompt contradicts itself, the mask tends to follow the last named side, and it favors the right side more often than the left.
- A correction such as "Actually, make it the right one" is followed most often.
- With no side named, the lean is slightly to the left.
- The bias is strong for some organs (thalamus, cerebral white matter, accumbens) and absent for others (putamen, ventral DC, pallidum).

### 2. RQ4: Swapping Left and Right Features Layer by Layer (causal test)
- The update of each decoder layer is replaced with the update from the opposite-side prompt.
- No single layer moves the mask, and only replacing all six layers together does.
- Left prompts are pushed to the right organ far more easily than right prompts are pushed to the left.

### 3. RQ1: Clean-Prompt Wrong-Side Check (baseline)
- On clean prompts the model almost never segments the wrong side, so there is no side bias.
- Its main failure is empty or tiny masks for four organs: cerebral cortex, lateral ventricle, choroid plexus and vessel.

### 4. RQ6: Credit Given to the Position Word (Shapley decomposition)
- The position word ("left" or "right") gets a small share of the credit.
- The organ word gets most of it, so the side word matters less than the organ name.

### 5. RQ2 and RQ3: Where the Side Signal Lives (supporting tests)
- RQ2: the side information comes from the text alone, since the image features are identical for both prompts.
- RQ3: the attention of the two prompts differs mainly in the first decoder layer and is almost the same afterwards.

> **Overall conclusion on bias:** the model shows no side bias on clean prompts. Under pressure (RQ4 and RQ7) it leans to the right. The two results point the same way, but a shared cause has not been tested.
