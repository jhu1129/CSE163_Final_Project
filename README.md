# Decoding the Metropolitan Museum

**Simon Hu — CSE 163 Final Project**

This project studies highlighted artworks, predicts curatorial departments
from artwork text, examines artwork size across accession decades, and
compares logistic regression with DeepSeek on the same test artworks.

## Submitted code

| File | Purpose |
| --- | --- |
| `data_collection.py` | Samples 1,500 Met object IDs with seed 42, downloads records sequentially, cleans fields, extracts dimensions and tags, and caches the data in `met_data.csv`. |
| `exploritory_data_analysis.py` | Prints dataset dimensions, missingness, numerical summaries, categorical counts, and highlighted object IDs. Saves department-count, highlight-count, and missingness plots. |
| `artwork_analysis.py` | Plots median bounding-box area by accession decade overall, within Drawings and Prints, and excluding Drawings and Prints. Prints medians, sample sizes, and the highlight count; exports the highlighted-artwork table. |
| `department_classifier.py` | Trains a majority baseline and TF-IDF/logistic regression models, selects regularization using validation macro-F1, evaluates the final models, and saves test rows and predictions. |
| `run_deepseek.py` | Sends the saved test artwork text to DeepSeek, saves responses alongside local predictions, and prints both models' scores. Requires live API access. |
| `deepseek_regression_compare.py` | Reads saved predictions, prints overall scores, and saves overall-performance and department-recall plots without API calls. |
| `test_collection.py` | Uses mock records to test dimension parsing, JSON parsing, data cleaning, and reproducible ID sampling. |
| `test_eda.py` | Uses synthetic data to check summary calculations and that two EDA plotting functions create files. |
| `test_classifier.py` | Tests text preparation and fitting/predicting with the text pipeline using synthetic examples. |
| `test_deepseek.py` | Makes one live API request using synthetic artwork text and checks that the answer is a valid department name. It checks response format, not classification accuracy. |

These are the only Python files needed for the workflow below.

## Installation

Use Python 3.10 or newer.
Put the scripts in one folder, open a terminal there, and run all
commands from that folder. CSV and PNG paths are relative to the terminal's
current working directory.


Install the packages used by the scripts:

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib seaborn requests scikit-learn openai
```

The installed package versions in the development environment are listed
below for reference. 

| Package | Development version |
| --- | --- |
| numpy | 2.3.5 |
| pandas | 2.3.3 |
| matplotlib | 3.10.6 |
| seaborn | 0.13.2 |
| requests | 2.32.5 |
| scikit-learn | 1.7.2 |
| openai | 3.66.0 |


## Data and reproducibility

The data source is the Metropolitan Museum of Art Collection API. The
collection script uses its `/public/collection/v1/objects` listing and
individual object endpoints at `https://collectionapi.metmuseum.org`.

For the same EDA results as the report, use the original `met_data.csv`.
For the same saved model-comparison results, use the original
`deepseek_predictions.csv`. Retain `department_test_set.csv` to preserve
the held-out rows and local predictions used to create that comparison.
You can also generate the new data CSVs using
the steps below; identical numerical results are not guaranteed.

- Data collection uses seed 42, but the API's ID list and records can change.
  Unavailable requests are skipped, so a fresh download may contain fewer
  than 1,500 rows.
- Classification does not include a `random_state`. 
  Therefore, each run creates a new split, so selected C values, scores, and
  predictions can change.
- DeepSeek responses may change across calls or model updates, even with
  temperature set to zero.
- Existing CSVs and plots with the output filenames below are overwritten
  when their generating scripts run. 

## Run the study

### 1. Run the offline tests

```bash
python test_collection.py
python test_eda.py
python test_classifier.py
```

Each script prints a success message when its assertions pass.
`test_eda.py` writes `department_counts.png` and
`highlights_by_department.png` using synthetic data. Run the actual EDA
after these tests to replace those images with the study plots.

### 2. Load or collect the dataset

```bash
python data_collection.py
```

If `met_data.csv` exists, the script reuses it without downloading. Otherwise,
it fetches the ID list, samples 1,500 IDs, and requests each artwork one at
a time. It prints processed, successful, and skipped counts. Retries and
waiting periods for blocked or temporary failures can make collection slow.
The Met API does not require a key.

The output has these 14 columns:

```text
objectID, isHighlight, department, title, medium, culture, country,
objectBeginDate, objectEndDate, accessionYear, tags,
height_cm, width_cm, area_cm2
```

Missing text is saved as missing data, tags are joined into one string,
and `area_cm2` is height multiplied by width. It is a bounding-box measure,
not an artwork's surface area or volume. Dimension formats that the parser cannot
recognize remain missing.

### 3. Generate EDA and artwork-size results

```bash
python exploritory_data_analysis.py
python artwork_analysis.py
```

Read the printed summaries in the terminal and open the following outputs:

| Output | Contents |
| --- | --- |
| `department_counts.png` | Artwork counts by department. |
| `highlights_by_department.png` | Highlighted-artwork counts by department. |
| `missing_by_column.png` | Percentage missing in each column. |
| `area_by_accession_decade.png` | Median area by accession decade for all departments. |
| `area_by_accession_decade_drawings_and_prints.png` | Median area by decade within Drawings and Prints. |
| `area_by_accession_decade_without_drawings_and_prints.png` | Median area by decade excluding Drawings and Prints. |
| `highlighted_artworks.csv` | Highlighted artworks' titles, departments, and media. |

Size plots use positive finite areas and integer accession years from 1870
onward. Each plotted decade must have at least 10 measured artworks; 
the dots show those sample sizes. The area axis
is logarithmic. Missing sizes are excluded.

### 4. Train and evaluate the local classifier

```bash
python department_classifier.py
```

The classifier keeps these departments:

- Drawings and Prints
- European Sculpture and Decorative Arts
- Asian Art
- Photographs
- Greek and Roman Art
- Egyptian Art

It fills missing title, medium, and tags with empty strings, joins them into
`combined_text`, and drops rows whose combined text is blank. Stratified
splits allocate approximately 60% to training, 20% to validation, and 20%
to the final test set.

The script fits a most-frequent-class baseline and compares logistic
regression with C values of 0.01, 0.1, 1, 10, and 100 on the same split.
Each pipeline fits TF-IDF on training text only during selection. The C with
the highest validation macro-F1 wins; an exact tie favors the smaller C.
Both final models are then fitted on training plus validation rows and
evaluated on the held-out test rows.

The terminal shows split sizes, baseline validation scores, training and
validation macro-F1 for each C, the selected C, and test accuracy and macro-F1
for both models. Macro-F1 weights each department equally.

Outputs:

- `department_regularization.png`: training and validation macro-F1 by C.
- `department_test_set.csv`: test object IDs, title, medium, tags,
  `combined_text`, true `department`, and `logistic_regression_prediction`.


### 5. Obtain DeepSeek predictions

This step requires internet access and a valid DeepSeek API key with access
to the configured model and sufficient account credit. API requests may
incur charges. The OpenAI Python package is used as the client, but requests
are sent to DeepSeek.

In `run_deepseek.py`, set the `API_KEY` constant to your valid DeepSeek
key. The current configured model is `deepseek-flash`.

A note to my grader: the code currently uses my own DeepSeek API key. 
You are welcome to use it when reproducing the project. It is very likely  
the key continues to work, but I cannot guarantee that. If the key doesn't work,
you can purchase token at platform.deepseek.com 
Deepseek tokens are very cheap. That's also why I picked this LLM. 



First run the single-request integration test:

```bash
python test_deepseek.py
```

Then classify the saved test rows:

```bash
python run_deepseek.py
```

The script sends the exact saved `combined_text` for every test artwork and
asks for one of the six department names. It uses temperature 0, disables
thinking, and limits responses to 100 tokens. Unrecognized answers become
`INVALID` and remain in scoring as incorrect answers.

It saves progress after each response to `deepseek_predictions.csv`, with
object ID, title, medium, tags, `true_department`,
`logistic_regression_prediction`, and `deepseek_prediction`. It prints a
progress counter, both models' accuracy and macro-F1, and the invalid count.

An API error stops execution, leaving completed rows saved. Rerunning starts
from the beginning and replaces the output; it does not resume. Confirm that
the final processed count equals the test-set size before treating the
comparison as complete. Do not rerun the local classifier between creating
the test CSV and generating its DeepSeek predictions.

### 6. Generate the final comparison plots

```bash
python deepseek_regression_compare.py
```

This step reads both models' predictions from `deepseek_predictions.csv`.
It prints accuracy and macro-F1 and saves:

- `model_accuracy_macro_f1.png`: grouped bars for both models' overall scores.
- `model_recall_by_department.png`: grouped horizontal bars for recall,
  including each department's sample size.

Recall is the percentage of a department's actual artworks classified
correctly. Invalid predictions count as wrong, and macro-F1 uses all six
department labels. The script evaluates every row present in the CSV,
including a partial file from an interrupted API run.

To reproduce the saved comparison without paid requests, skip steps 4 and 5
and run this step using the original `deepseek_predictions.csv`.
