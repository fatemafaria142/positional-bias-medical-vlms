# VoxTell on TotalSegmentatorV2: raw results

Outputs of the Kaggle runs of the notebooks in `notebooks/totalsegmentator/`, using 50 staged CT subjects.
RQ1, RQ2 and RQ3 cover all 50 subjects. **RQ4, RQ5, RQ6 and RQ7 are incomplete.**

| RQ | Folder | Subjects done | Subjects missing | Rows in main CSV | Status |
|---|---|---|---|---|---|
| RQ1 | `RQ1/` | 50 of 50 | 0 | 3,830 | Complete |
| RQ2 | `RQ2/` | 50 of 50 | 0 | 766 | Complete |
| RQ3 | `RQ3/` | 50 of 50 | 0 | 21,448 | Complete |
| RQ4 | `RQ4/part1/` | 15 of 15 | 0 | 2,835 | Partial: organ pairs 1-7 only; parts 2 and 3 missing |
| RQ5 | `RQ5/` | 12 of 50 | 38 | 2,896 | Partial: runs cancelled at about 12 hours |
| RQ6 | `RQ6/` | 7 of 50 | 43 | 3,880 | Partial: run cancelled at about 12 hours |
| RQ7 | `RQ7/` | 34 of 50 | 16 | 2,004 | Partial: run cancelled at about 12 hours |

Rows are not comparable between RQs, because each one records something different.

RQ5 was run in three parts. `RQ5/rq5_grid_occlusion_shapley.csv` merges them:

| Part | Subjects done | Rows |
|---|---|---|
| `RQ5/part1/` | 3 of 20: s0011, s0058, s0223 | 704 |
| `RQ5/part2/` | 4 of 15: s0573, s0582, s0591, s0629 | 944 |
| `RQ5/part3/` | 5 of 15: s0815, s0859, s0866, s0878, s0885 | 1,248 |

RQ6 subjects: s0011, s0058, s0223, s0250, s0310, s0344, s0357.

## Notes

- The notebook that was run is included for RQ1, RQ4 part 1, RQ5 parts 1 and 3, and RQ6. The GitHub token in each was replaced with the Kaggle Secret `GITHUB_PAT`; add that secret before running them.
- `manifest_totalsegmentator_50.csv` lists all subjects and organs and is the same for every run.
- `rq1_image_patches.csv.gz` (7.3 GB) from RQ1 is not included because of its size.
- In RQ4, `rq4_activation_patching.csv` has several rows that differ only in `alpha`. Include `alpha` when removing duplicates.
- In RQ5, all 8 block scores are zero for the right lung upper lobe of s0058. Scores use 2 Monte Carlo samples per block (`n_samples=2`).
- Organs without a left/right partner in a scan are not included.
