# E.V.A. — Emergency Variant Analyser

> **Official code repository** for the paper *(in preparation, to be submitted to PLOS ONE)*:
> *"A Decision Support System based on Process Mining and Bag-of-Activities for Emergency Department Overcrowding"*
> Simone Paesano, Andrea Burattin, Maria Gabriella Grassia — 2026

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/built%20with-Streamlit-FF4B4B)](https://streamlit.io/)

---

## Overview

E.V.A. is a Streamlit-based clinical decision-support dashboard that integrates **Process Mining** and **Machine Learning** for Emergency Room management.

Given a patient's free-text anamnesis (in Italian) and triage parameters (severity code, gender, age group), the system:

1. Predicts the top-3 most likely **care pathway variants** from the historical event log using a calibrated TF-IDF + LinearSVC text classifier.
2. Filters the historical cohort through a **cascading filter** (severity → gender → age group) that degrades gracefully to avoid empty results.
3. Renders two interactive **Directly-Follows Graphs** (DFG):
   - **Frequency Map** — arc weights are case-based transition probabilities with Wilson 95% confidence intervals.
   - **Performance Map** — arc weights are median throughput times, color-coded green → red.
4. Displays a **lead time reference table** (mean, median, 90th-percentile) for the selected cohort.

---

## Screenshots

*Screenshots use the bundled synthetic dataset (`log_example.csv`).*

**Frequency Map** — arc weights are case-based transition probabilities with Wilson 95% confidence intervals:

![E.V.A. dashboard, Frequency Map](docs/eva_dashboard_frequency.png)

**Performance Map** — arc weights are median throughput times, colour-coded green → red:

![E.V.A. dashboard, Performance Map](docs/eva_dashboard_performance.png)

---

## Repository structure

```
EVA_Emergency_Variant_Analyser/
├── EVA.py               # Streamlit dashboard (presentation layer)
├── back_end_eva.py      # Core algorithms: NLP, ML, process mining, graph rendering
├── log_example.csv      # Synthetic example event log (see "Data" below)
├── docs/                # Screenshots used in this README
├── requirements.txt     # Python dependencies
├── CITATION.cff         # Machine-readable citation metadata
├── LICENSE              # Apache License 2.0
└── README.md
```

---

## Installation

### Prerequisites

- Python **3.10** or higher
- **Graphviz** (system-level): download from [graphviz.org](https://graphviz.org/download/) and ensure `dot` is on your `PATH`.

### Python dependencies

```bash
pip install -r requirements.txt
```

On first run, NLTK stopwords are downloaded automatically. To pre-download manually:

```python
import nltk
nltk.download('stopwords')
```

### Data

The dashboard loads `log_example.csv`, which sits next to `EVA.py`, so it runs out of the box. **`log_example.csv` is a synthetic, simulated dataset created for demonstration purposes: it contains no real patient data.** To use your own event log, replace that file (or edit the path in `load_app_data()` in `EVA.py`) with a CSV that has the columns below.

Required columns:

| Column | Description |
|---|---|
| `Case ID` | Unique patient identifier |
| `Activity` | Clinical activity name |
| `Start Timestamp` | Activity start datetime |
| `triage:diagnosis_text` | Free-text anamnesis (Italian) |
| `triage_entry_severity` | Triage severity code |
| `case:sex` | Patient gender |
| `case:age_group` | Patient age group |
| `variant_boa_index` | Integer process variant identifier |
| `variant_boa` | String sequence representation of the variant |

### Run

```bash
streamlit run EVA.py
```

---

## Methodological notes

### Case-based transition probability

Standard DFG implementations count event occurrences, which inflates probabilities for patients who repeat activities. E.V.A. instead counts **unique patients** per directed transition, making each patient a single Bernoulli trial:

```
P(A → B) = |{patients who did A then B}| / |{patients who did A}|
```

### Wilson Score Interval

The Wald confidence interval is unreliable for small cohorts and extreme probabilities. E.V.A. uses the **Wilson Score Interval**, which inverts the score test and always stays within [0, 1]; where z = 1.96 (α = 0.05). Arcs with half-width > 15% are rendered dashed as a visual uncertainty warning.

### Pareto variant filtering

Only variants covering the **top 85% of cumulative case frequency** are retained, focusing the model on representative care pathways and suppressing near-unique patient trajectories.

---

## License

Released under the **Apache License 2.0**. See [`LICENSE`](./LICENSE) for the full text.

---

## Citation

The associated paper is in preparation and will be submitted to **PLOS ONE**. Until it is published, please cite the software repository using the **"Cite this repository"** button on GitHub (powered by [`CITATION.cff`](./CITATION.cff)). This section will be updated with the full reference and DOI once available.

---

## Authors

| Name | Affiliation | Contact |
|---|---|---|
| Simone Paesano | University of Naples Federico II | simone.paesano@unina.it or simone.paesano20@gmail.com |
| Andrea Burattin | Technical University of Denmark (DTU) | andbur@dtu.dk |
| Maria Gabriella Grassia | University of Naples Federico II | mariagabriella.grassia@unina.it |
