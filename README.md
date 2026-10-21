# E.V.A. — Emergency Variant Analyzer & Forecaster

> **Official code repository** for the paper:
> *"A Decision Support System based on Process Mining and Bag-of-Activities for Emergency Department Overcrowding"*
> Simone Paesano, Andrea Burattin, Maria Gabriella Grassia — 2026

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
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

## Repository structure

```
eva-er-process-mining/
├── clt.py               # Streamlit dashboard (presentation layer)
├── logica.py            # Core algorithms: NLP, ML, process mining, graph rendering
├── requirements.txt     # Python dependencies
├── CITATION.cff         # Machine-readable citation metadata
├── LICENSE              # GNU AGPL v3.0 full text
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

The dashboard expects a CSV event log. Update the path in `clt.py`:

```python
path = r"path/to/your/log.csv"
```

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

## License & Commercial Use

### Open-source license (GNU AGPL v3.0)

This software is released as open-source under the **GNU Affero General Public License v3.0** to ensure full **academic reproducibility**: reviewers and researchers are free to inspect, run, and modify the code.

The AGPL v3.0 requires that any software that incorporates or is derived from E.V.A., including services deployed over a network, must be distributed under the same license with its **full source code made publicly available**.

A copy of the full license text is in the [`LICENSE`](./LICENSE) file and at [gnu.org/licenses/agpl-3.0](https://www.gnu.org/licenses/agpl-3.0).

### Commercial license

If you wish to use E.V.A. in a **proprietary, closed-source, or commercial product** — or deploy it as a networked service — without complying with the AGPL v3.0 copyleft obligations, a separate commercial license is available.

To inquire, contact the copyright holder:

**Simone Paesano**
University of Naples Federico II
- Institutional: simone.paesano@unina.it
- Personal: simone.paesano20@gmail.com

---

## Citation

If you use this software or build upon the methodology, please cite the associated paper:

```bibtex
@article{paesano2026eva,
  title   = {A Decision Support System based on Process Mining and Bag-of-Activities for Emergency Department Overcrowding},
  author  = {Paesano, Simone and Burattin, Andrea and Grassia, Maria Gabriella},
  journal = {[JOURNAL / CONFERENCE NAME]},
  year    = {2026},
  doi     = {[DOI ONCE ASSIGNED]}
}
```

You can also cite the software repository directly via the **"Cite this repository"** button on GitHub (powered by [`CITATION.cff`](./CITATION.cff)).

---

## Authors

| Name | Affiliation | Contact |
|---|---|---|
| Simone Paesano | University of Naples Federico II | simone.paesano@unina.it or simone.paesano20@gmail.com |
| Andrea Burattin | Technical University of Denmark (DTU) | andbur@dtu.dk |
| Maria Gabriella Grassia | University of Naples Federico II | 
mariagabriella.grassia@unina.it |
