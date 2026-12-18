# Projecting B-Cell Chromatin States onto Spatial Transcriptomes Requires an RNA Baseline

**How much of a lymphoid structure can an RNA ranking find in a kidney tumor section?**

This study uses spatial RNA counts and pathology annotations to compare B-cell neighborhoods in clear cell renal cell carcinoma. Five sections contain both immature tertiary lymphoid structures (TLS) and secondary follicle-like (SFL) regions. Together they provide 16,662 tissue spots for a within-section comparison.

## Five sections at a 10% review budget

The B-lineage ranking uses nine RNA markers. The three-panel ranking adds lymphoid organization and germinal center activity. A ranking reaches a region when the selected fields cover at least half its spots.

| Section | Eligible regions | B lineage | Three panels |
|:--------|-----------------:|----------:|-------------:|
| P-1     | 5  | 2 | 2 |
| P-3     | 9  | 5 | 8 |
| P-8     | 7  | 4 | 4 |
| P-14    | 17 | 6 | 6 |
| P-16    | 3  | 2 | 2 |
| **Total** | **41** | **19** | **22** |

All three additional regions came from P-3. Across the five sections, B lineage covered 379 of 619 eligible spots and the three panels covered 377. Region coverage and spot coverage answer different questions.

[View the tissue map and coverage curves](observations/review.png) | [Explore the section counts](observations/table5.tsv) | [Compare the rankings](observations/table4.tsv)

## From a count matrix to a review field

1. **Join by barcode.** Align each filtered matrix to its tissue coordinates and TLS labels. Keep blank annotations separate from missing rows.
2. **Measure RNA activity.** Normalize each gene count to 10,000 RNA molecules per spot, apply `log1p`, and average the measured genes in each panel. The [panel definitions](code/follicle_review/sections.yaml) also specify the review budgets.
3. **Compare maturity labels.** Calculate within-section AUROC. Match SFL and immature spots without replacement at a maximum distance of 0.2 in standardized B-lineage score and log depth.
4. **Review the tissue.** A field includes a center and its immediate hexagonal neighbors. Overlapping fields consume budget only for newly covered spots. The analysis tracks connected regions of at least three spots at 5%, 10% and 20% review budgets.

## Where each measurement comes from

| GEO series | Contribution |
|:-----------|:-------------|
| GSE273952 | Maturity annotations and spatial RNA counts from 19 renal sections |
| GSE175540 | Binary TLS annotations from 24 renal sections, with 11 overlaps identified across series |
| GSE271675 | Primary prostate tumor nuclei for the donor-level B-cell summary |
| GSE278936 | Barcode and coordinate agreement in 17 untreated prostate sections |

The prostate series provide separate reference measurements. The renal analysis measures RNA activity and tissue coverage. Chromatin projection remains a research question.

## Recreate the tables and figures

Use Python 3.12 or newer in a fresh environment. Run these commands from the project directory. The registered sample files require about 713 MB of storage.

```sh
python -m pip install ./code
follicle-review fetch
follicle-review study --output results/renal --details --figures
```

For existing GEO files or series archives, use `follicle-review fetch --local downloads` in place of the download command. The importer searches subdirectories and checks file sizes and SHA-256 digests. Choose an empty output directory for each analysis.

The [source list](dataset_urls.txt) links to the official records. The [section inventory](observations/renal_matrices.tsv) gives matrix dimensions, read depth and annotation coverage. The [cohort summary](observations/cohorts.json) separates annotation-file totals from counts restricted to tissue coordinates.
