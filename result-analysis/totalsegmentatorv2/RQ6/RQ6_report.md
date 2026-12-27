# RQ6: Which Word of the Prompt Carries the Credit, the Organ Word, the Position Word, the Other Words or the Image?

## What this research question asks

A prompt such as "Segment the left kidney in this image." has several parts. The image shows the organ, the organ word says which organ to find, the position word says on which side, and the other words are the rest of the sentence. We take each of these parts away in turn and measure how much the Dice score falls. Then we divide the Dice score of the full prompt fairly between the four parts. This tells us which part the model relies on most, and whether the words around the organ name help or hurt.

## Hypothesis

The organ word is expected to carry most of the credit. The position word is expected to carry a smaller credit that helps only once the organ is named, and the other words are expected to carry almost none.

## Tables

**Table 1. Shapley value of each player in Dice units.**

| Player | Credit, mean ± SD | Credit, median | Share of the total credit | Cases with positive credit | Cases with negative credit |
|---|---|---|---|---|---|
| Image | 0.306 ± 0.146 | 0.359 | 36.9% | 91% | 9% |
| Organ word | 0.441 ± 0.130 | 0.414 | 53.1% | 99% | 0% |
| Position word | 0.117 ± 0.054 | 0.109 | 14.0% | 99% | 0% |
| Other words | −0.033 ± 0.048 | −0.015 | −4.0% | 8% | 88% |
| Total credit | 0.831 ± 0.156 | 0.885 | 100.0% | 99% | not applicable |

**Table 2. Shapley value of each player for each organ in Dice units, mean over the scans and over the left and right organ, sorted by total credit.**

| Organ | Image | Organ word | Position word | Other words | Total credit |
|---|---|---|---|---|---|
| Humerus | 0.416 | 0.422 | 0.122 | −0.003 | 0.957 |
| Femur | 0.413 | 0.443 | 0.105 | −0.006 | 0.955 |
| Kidney | 0.420 | 0.420 | 0.111 | −0.003 | 0.947 |
| Scapula | 0.412 | 0.412 | 0.112 | −0.006 | 0.931 |
| Gluteus maximus | 0.410 | 0.414 | 0.106 | −0.005 | 0.924 |
| Autochthon | 0.349 | 0.481 | 0.130 | −0.036 | 0.923 |
| Gluteus medius | 0.316 | 0.484 | 0.125 | −0.027 | 0.898 |
| Hip | 0.409 | 0.410 | 0.098 | −0.020 | 0.897 |
| Iliopsoas | 0.380 | 0.380 | 0.099 | −0.016 | 0.843 |
| Iliac vein | 0.375 | 0.376 | 0.096 | −0.009 | 0.837 |
| Common carotid artery | 0.358 | 0.362 | 0.120 | −0.017 | 0.823 |
| Lung upper lobe | 0.006 | 0.681 | 0.175 | −0.043 | 0.819 |
| Clavicle | 0.377 | 0.377 | 0.104 | −0.043 | 0.815 |
| Iliac artery | 0.344 | 0.350 | 0.123 | −0.028 | 0.789 |
| Gluteus minimus | 0.171 | 0.557 | 0.120 | −0.114 | 0.733 |
| Adrenal gland | 0.272 | 0.372 | 0.089 | −0.012 | 0.722 |
| Lung lower lobe | −0.036 | 0.676 | 0.180 | −0.104 | 0.716 |
| Brachiocephalic vein | 0.324 | 0.324 | 0.098 | −0.072 | 0.674 |
| Subclavian artery | 0.323 | 0.324 | 0.067 | −0.049 | 0.665 |
| **Mean over all cases** | 0.306 | 0.441 | 0.117 | −0.033 | 0.831 |

**Table 3. Interaction between each pair of players in Dice units.**

| Pair of players | Interaction, mean ± SD | Interaction, median |
|---|---|---|
| Image and organ word | 0.579 ± 0.271 | 0.669 |
| Image and position word | 0.115 ± 0.079 | 0.130 |
| Image and other words | −0.011 ± 0.079 | −0.011 |
| Organ word and position word | 0.196 ± 0.101 | 0.171 |
| Organ word and other words | −0.062 ± 0.100 | −0.024 |
| Position word and other words | 0.000 ± 0.060 | −0.000 |

## Figure

**Figure 1. Shapley value of the image, the organ word, the position word and the other words for each organ.**

- **What it shows.** The organ word has the largest mean value (+0.441), followed by the image (+0.306), the position word (+0.117) and the other words (−0.033).
- **What to notice.** The image and the organ word are almost equal for most organs, but for the two lung lobes the image has almost no value (+0.006 and −0.036) and the organ word has +0.681 and +0.676.
- **Why it matters.** Most organs need the image and the organ name together, while the lung lobes are found from the words and the surroundings even when the organ itself is hidden.

## Key findings

1. **The organ word carries the most credit, and the image comes second.** The organ word gets 0.441 Dice units, which is 53.1% of the total credit of 0.831, against 0.306 (36.9%) for the image, 0.117 (14.0%) for the position word and −0.033 (−4.0%) for the other words (Table 1).
2. **For most organs the image and the organ word are almost equal.** For example, both get 0.420 for the kidney and 0.412 for the scapula (Table 2). The model needs both the real organ in the image and its name.
3. **The lung lobes hardly depend on the organ region of the image.** The image gets 0.006 for lung upper lobe and −0.036 for lung lower lobe, while the organ word gets 0.681 and 0.676 (Table 2). Here the image is switched off only inside the organ, so the model can still find the lobes from the rest of the scan.
4. **The image and the organ word work together.** Their interaction is 0.579, by far the largest of the six pairs (Table 3). One of them without the other gives little.
5. **The position word helps once the organ is named.** Its interaction with the organ word is 0.196, against 0.115 with the image (Table 3), and it has positive credit in 99% of the cases (Table 1).
6. **The other words slightly hurt.** Their credit is negative in 88% of the cases, but it is small (−0.033 on average). It is largest for gluteus minimus (−0.114) and lung lower lobe (−0.104) (Table 1, Table 2).

## Conclusion

The organ word carries the most credit for the Dice score (53.1% of the total), followed by the image (36.9%) and the position word (14.0%), while the other words of the sentence lower the score slightly (−4.0%). The image and the organ word give most of their credit together. The lung lobes are the exception, because they are segmented almost without help from the organ region of the image.

## Definitions

- **Players.** The four parts that are switched on or off are the image, the organ word, the position word and the other words. With four players there are 16 combinations.
- **Image off.** The voxels of the organ itself are replaced with Gaussian noise that has the mean and spread of the scan, and the rest of the scan is unchanged.
- **Organ word off.** The organ name is replaced with the generic word "structure", for example "Segment the left structure in this image."
- **Position word off.** The word "left" or "right" is dropped, for example "Segment the kidney in this image."
- **Other words off.** The sentence is cut down to its content words, for example "Left kidney." instead of "Segment the left kidney in this image."
- **Dice score.** The overlap between the predicted mask and the true organ, from 0 (no overlap) to 1 (perfect match).
- **Shapley value.** The share of the Dice score that belongs to one player, calculated exactly over all 16 combinations. It is the average gain in Dice when that player is switched on, over every order in which the players can be added. It is given in Dice units. A positive value means that the player raises the Dice score, and a negative value means that it lowers the Dice score.
- **Total credit.** The sum of the four Shapley values. It equals the Dice of the full prompt minus the Dice with all four players off, which is 0.000 on average, so the total credit is practically the Dice of the full prompt.
- **Interaction.** The extra Dice that two players give when they are on together, beyond what each gives alone. A positive value means that the two players help each other, and a negative value means that they get in each other's way.
- **Case.** One organ in one scan. Not every organ is inside every scan, so the averages are taken over the cases that exist.
