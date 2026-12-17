# Analysis inputs and output boundaries
These scripts are exact copies of the revision analysis source. Run from the repository root. Most accept argparse options; consult individual source or --help. Rendering and numeric-claim checks require the derived tables and LaTeX project directories (not included). Do not overwrite the original archives.

Example consolidation, using authorized copies:
~~~sh
mkdir -p analysis/data
python analysis/consolidate.py --topk /path/to/topk_results.zip --naive /path/to/results_naive.zip --out /path/to/consolidated
python analysis/analyze.py --input /path/to/consolidated/all_outer_folds.csv.gz --out analysis/data
~~~
The historical audit utilities expect the original archive names and structure, as documented in their argument parsers. The public repository does not distribute those archives, derived unpublished outcomes, or raw datasets. These analyses are evidence-consistency checks, not independent authentication of historical execution.
