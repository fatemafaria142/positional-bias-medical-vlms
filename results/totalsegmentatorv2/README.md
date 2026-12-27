# VoxTell on TotalSegmentatorV2: raw results

Outputs of the Kaggle runs of the notebooks in `notebooks/totalsegmentator/`, using 50 staged CT subjects.
Only RQ1 covers the full set. **RQ4, RQ5 and RQ6 are incomplete.**

| Folder | Coverage | Kaggle run status |
|---|---|---|
| `RQ1/` | All 50 subjects, 20 organ pairs | Complete |
| `RQ4/part1/` | 15 subjects, organ pairs 1-7 (part 1 of 3) | Complete for this part; parts 2 and 3 missing |
| `RQ5/part1/` | 3 of 20 planned subjects: s0011, s0058, s0223 | Cancelled |
| `RQ5/part3/` | 5 of 15 planned subjects: s0815, s0859, s0866, s0878, s0885 | Cancelled |
| `RQ6/` | 7 of 50 subjects: s0011, s0058, s0223, s0250, s0310, s0344, s0357 | Cancelled |

No results are included for RQ2, RQ3, RQ7, RQ4 parts 2 and 3, or RQ5 part 2.

## Notes

- Each folder has the notebook that was run. Its GitHub token was replaced with the Kaggle Secret `GITHUB_PAT`; add that secret before running it.
- `manifest_totalsegmentator_50.csv` lists all subjects and organs and is the same for every run.
- `rq1_image_patches.csv.gz` (7.3 GB) from RQ1 is not included because of its size.
- In RQ4, `rq4_activation_patching.csv` has several rows that differ only in `alpha`. Include `alpha` when removing duplicates.
- In RQ5, all 8 block scores are zero for the right lung upper lobe of s0058. Scores use 2 Monte Carlo samples per block (`n_samples=2`).
- Organs without a left/right partner in a scan are not included.
