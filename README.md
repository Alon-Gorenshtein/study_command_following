# The Unsteady Return of Bedside Motor Command-Following After Acute Brain Injury

Gorenshtein A, Adiniaev Y, Omar M, Barash Y, Klang E, Daniel O. BRIDGE GenAI Lab, Beth Israel Deaconess Medical Center, Boston, MA, USA.

Background/Objective: Following a verbal command marks the boundary between the unresponsive states and the recovery of consciousness, and the bedside motor examination that records it guides prognostication after acute brain injury. Its timing across phenotypes, its stability once it appears, and its dependence on sedation are uncharacterized at scale.

Conclusions: After acute brain injury, overt bedside command-following returns early but unsteadily, with phenotype-dependent timing, frequent threshold fluctuation, and a strong dependence on sedation depth. A single charted observation of overt command-following is an unreliable index of the underlying state, supporting serial, sedation-aware assessment; it does not capture covert consciousness.

Published in **Neurocritical Care (2026)**: [https://doi.org/10.1007/s12028-026-02624-x](https://doi.org/10.1007/s12028-026-02624-x).

[Alon Gorenshtein’s neurocritical care research](https://alon-gorenshtein.github.io/research/neurocritical-care/) · [Publication record and citations](https://alon-gorenshtein.github.io/publications/#command-following)

## Data

This study uses the **MIMIC-IV v3.1** database, available to credentialed users from PhysioNet:

https://physionet.org/content/mimiciv/3.1/

Raw data are **not** included in this repository and cannot be redistributed under the PhysioNet data use agreement. Obtain credentialed access, download the dataset, and set the local data path in `code/config.py` (replace the `/path/to/mimic-iv-3.1` placeholder). 

## Reproducing the analysis

1. Use Python 3.9 or later. Install the scientific stack: `pandas numpy scipy scikit-learn statsmodels` (and `lifelines`, `torch` where the scripts require them).
2. Point the data-path variable at the top of `code/config.py` to your local copy of MIMIC-IV.
3. Run the scripts in `code/` in numeric order (`00_*`, `01_*`, ...). Intermediate and final outputs are written to `./output/`.

## Repository contents

- `code/` — the full analysis pipeline (cohort construction, extraction, statistics, and figures). Local file-system paths have been replaced with `/path/to/...` placeholders.
- a BibTeX/AMA reference file is included.

## Citation

Gorenshtein A, Adiniaev Y, Omar M, Barash Y, Klang E, Daniel O. The Unsteady Return of Bedside Motor Command-Following After Acute Brain Injury. Neurocritical Care. 2026. doi:10.1007/s12028-026-02624-x.

## License

The code is released under an open-source license on publication.
