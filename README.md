# Adaptive parameterized impurity-based feature selection in classification

PeerJ revision source snapshot (manuscript V0.3.9). Abed Abdullah Al-Sulami, Reda Khalifa, Wajdi Alghamdi.

## Scope and evidence
This replaces the earlier 12-dataset code on main with the four-method, ten-dataset sources recovered and audited for the current revision. It includes 40 standalone experiment scripts, 10 later Top-K scripts and the secondary analysis scripts (the manuscript-specific claim audit stays in the private manuscript package). Neither recovered source family's exact historical execution has been authenticated. This repository is a source snapshot, not a claim of full numerical rerun reproducibility. No new research results were produced by this repository update.

- M1: all eligible features (naive); M2: ordinary Shannon entropy gain; M3: ordinary Gini gain; M6: tuned gain-based PF. M4 is not evaluated.
- PF score: (IG^alpha + GG^beta)^gamma; positive gamma preserves rank, so the recovered implementation evaluates 64 alpha/beta pairs with gamma fixed at 0.01. The nominal 512 triples are not 512 distinct rankings.
- Classifier: MultinomialNB, primary selector budget K=10; declared 100 repeats, 10 outer and 10 inner stratified folds. Five quantile bins, training-fitted preprocessing. Dataset-specific settings are in each script.
- The standalone and Top-K families differ in preprocessing; keep them distinct. The primary archive uses all-feature and K10 results; alternative Top-K budgets are exploratory. Some budgets are infeasible and skipped.
- The separate developmental PFSelector/CategoricalNB engine is NOT the source of these reported results.

## Layout
- experiments/standalone/{naive,entropy,gini,proposed}/: ten independent scripts per method.
- experiments/topk/: ten scripts for the three selectors and the declared budgets.
- analysis/: retrospective result consolidation, statistics, parameter/stability/budget/imbalance/runtime audits, and table/figure rendering. These require the appropriate authorized experimental archives or derived CSVs, not included here.
- data/README.md: data access policy.
- verification/: source integrity and synthetic ranking checks.

## Setup and usage
Python 3.12 recommended. The requirements are pins for the local verification environment, not an authenticated historical environment. The archived signatures matched candidate scikit-learn string 1.9.0; local replay used 1.8.0.

~~~sh
git clone https://github.com/AbedAlsulami/FeatureSelection-Preprocessing.git
cd FeatureSelection-Preprocessing
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python verification/verify_sources.py
~~~

To run a research experiment, place an authorized CSV in data/ with the declared file name; inspect DATASET_CONFIG, target, positive label, excluded features, grouping and settings in the script. From the repository root, for example:
~~~sh
python experiments/standalone/proposed/bank_loan.py
~~~
This runs the declared full experiment and may be expensive. Review provenance and approve the experiment first. For the later Top-K family, inspect METHODS and K_VALUES; e.g. python experiments/topk/bank_loan.py. Outputs are local and should not be publicly committed without permissions.

## Revision analyses
The analysis scripts are preserved from the working LaTeX project. They are not standalone without their inputs; see analysis/README.md. Historical source lineage, exact membership, dependency environment, data permission, duplicate sensitivity and external comparator/classifier scope remain open. No original data, raw workbooks, review comments or manuscript are published here.

## Citation and usage
Please cite the corresponding PeerJ manuscript when available, and the companion Mathematics article (2026), DOI: 10.3390/math14234528, for the original impurity-function context. This code is provided for academic and research purposes, as stated in the prior repository README. A formal redistribution license has not yet been confirmed by the authors; no new license is granted by this snapshot.
