# Email Spam Classification

A machine-learning project that explores classification of text messages as **spam** or **ham (not spam)** using text preprocessing and classical machine-learning models.

## Project overview

The notebook covers:
- Text cleaning and normalization
- Tokenization, stop-word removal, and stemming with NLTK
- Exploratory data analysis and class distribution
- Bag-of-Words and TF-IDF feature extraction
- Training and evaluation of Naive Bayes and Decision Tree classifiers

The dataset contains the `Category` and `Message` columns. The notebook removes duplicate records before analysis.

## Repository contents

| File | Purpose |
|---|---|
| `email_clf.ipynb` | Data exploration, preprocessing, model experiments, and evaluation |
| `dataset.csv` | Labeled message dataset |
| `requirements.txt` | Python dependencies |

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/JavedKhaan/Email-Spam-Filter.git
cd Email-Spam-Filter
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the NLTK resources used by the notebook

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords')"
```

### 5. Run the notebook

```bash
jupyter notebook
```

Open `email_clf.ipynb` and run the cells in order.

## Evaluation

The notebook evaluates multiple classifiers and prints classification reports and confusion matrices. Use the notebook's executed outputs for the measured results; this README does not claim unverified performance figures.

## Known technical improvement

For a leakage-free evaluation, text vectorization and any feature scaling should be fitted on the training split only. A production-ready version should place preprocessing and the classifier inside a scikit-learn Pipeline, then evaluate that complete pipeline on a held-out test set.

## Future improvements

- Refactor preprocessing and classification into a reusable scikit-learn Pipeline
- Add a reproducible train/test split with stratification
- Report precision, recall, F1-score, and confusion matrix
- Add a command-line or web interface for new-message prediction
- Add automated tests

## License

No license file is currently provided. Contact the repository owner before reusing this code.
