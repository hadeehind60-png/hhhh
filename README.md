# Research source code

This repository contains source code and installation requirements only. Research datasets, respondent records, numerical results and execution reports are not included. Running the programs writes new outputs to a local directory selected by the operator.

## Source files

- [Survey preparation](analysis/prepare_survey_data.py): validates a locally supplied workbook and computes questionnaire composites.
- [Nested model evaluation](analysis/run_nested_analysis.py): compares regression pipelines and computes corrected comparisons and permutation importance.
- [Dashboard source](dashboard/environmental_dashboard.html): an offline interface for locally supplied operational measurements.
- [Python requirements](analysis/requirements.txt): package versions for the analysis environment.

## Run the analysis

Use Python 3.12 and install the requirements:

```bash
python -m pip install -r analysis/requirements.txt
python analysis/prepare_survey_data.py --help
python analysis/run_nested_analysis.py --help
```

Supply your own compatible input file and choose a local output directory outside this repository:

```bash
python analysis/prepare_survey_data.py --input /path/to/survey.xlsx --output /path/to/private_scored
python analysis/run_nested_analysis.py --data /path/to/private_scored/respondent_composites.csv --output /path/to/private_results
```

The expected input structure and validation rules are defined in the source. For a deliberately different number of input records, set the evaluation script's `--expected-n` option explicitly. No input observations or computed research values are embedded in these examples.

## Open the dashboard

Download `dashboard/environmental_dashboard.html` and open it locally in a desktop browser. It starts without operating measurements and does not connect to a live plant system. Input-field definitions and calculations are included in its source.
