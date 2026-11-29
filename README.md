# Email Spam Classification

A machine-learning project that classifies email or message text as **spam** or **ham (not spam)** using natural-language preprocessing and classical ML models.

## Project overview

This repository explores a text-classification workflow, including:
- Text cleaning and normalization
- Tokenization, stop-word removal, and stemming with NLTK
- Exploratory data analysis
- Text feature extraction
- Model training and evaluation
- Classifying user-provided text

The notebook documents experiments with Multinomial Naive Bayes and Decision Tree classification. Check the notebook for the exact preprocessing and evaluation implementation.

## Repository contents

| File | Purpose |
|---|---|
| `email_clf.ipynb` | Data exploration, preprocessing, model experiments, and evaluation |
| `dataset.csv` | Labeled email dataset used by the notebook |

## Getting started

1. Clone the repository:
   ```bash
   git clone https://github.com/JavedKhaan/Email-Spam-Filter.git
   cd Email-Spam-Filter
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   ```
   On Windows:
   ```powershell
   .venv\\Scripts\\Activate.ps1
   ```
   On macOS/Linux:
   ```bash
   source .venv/bin/activate
   ```
3. Install the notebook dependencies:
   ```bash
   pip install jupyter pandas numpy matplotlib seaborn scikit-learn nltk
   ```
4. Start Jupyter:
   ```bash
   jupyter notebook
   ```
5. Open `email_clf.ipynb` and run the cells.

## Evaluation

The project README describes accuracy, precision, and confusion-matrix evaluation. Refer to the notebook outputs for the actual measured results; no performance figures are claimed here.

## Current limitations

- The workflow is notebook-based rather than a packaged application or API.
- Dependency versions are not yet pinned in a requirements file.
- A reproducible train/test split, saved inference pipeline, and automated tests would improve maintainability.

## Next improvements

- Add a pinned `requirements.txt`
- Save preprocessing and model steps in one reusable pipeline
- Report precision, recall, F1-score, and a confusion matrix
- Add a small command-line or API inference interface
- Add tests for preprocessing and prediction

## License

No license file is currently provided. Contact the repository owner before reusing this code.
