# Fake News Detection using SGDClassifier

A machine learning project that classifies news articles as **FAKE** or **REAL** using TF-IDF text features and a linear classifier trained with Stochastic Gradient Descent (`SGDClassifier`).

## Overview

News text is converted into numerical features with TF-IDF, and an `SGDClassifier` learns to separate fake articles from real ones. Hyperparameters are tuned with `GridSearchCV` inside a single scikit-learn `Pipeline`, so the vectorizer is fit only on training data in each cross-validation fold (no data leakage).

## Tech Stack

- Python 3
- pandas
- scikit-learn
- Jupyter Notebook

## Dataset

The project uses a labelled news dataset (`news.csv`) with these columns:

| Column  | Description                    |
| ------- | ------------------------------ |
| `title` | Headline of the article        |
| `text`  | Body of the article            |
| `label` | Target class: `FAKE` or `REAL` |

The dataset is not included in this repository. Download it separately and update the file path in the notebook.

## Approach

1. **Load and clean:** drop rows with missing `text` or `label`, then combine `title` and `text` into one input field.
2. **Split:** 80/20 stratified train-test split (`random_state=7`).
3. **Vectorize:** `TfidfVectorizer` with English stop words, `max_df=0.7` and `sublinear_tf=True`.
4. **Classify:** `SGDClassifier` tuned with `GridSearchCV` (3-fold CV) over:
   - n-gram range: unigrams or unigrams + bigrams
   - loss: `hinge` or `modified_huber`
   - regularization strength `alpha`: `1e-5`, `5e-5`, `1e-4`
5. **Evaluate:** accuracy, classification report (precision, recall, F1) and a confusion matrix on the held-out test set.

## Results

| Metric        | Value                         |
| ------------- | ----------------------------- |
| Test accuracy | _add your result here_        |
| Best params   | _add `search.best_params_`_   |

## Getting Started

```bash
git clone https://github.com/iamrahuldey00007/fake-news-detection.git
cd fake-news-detection
pip install pandas scikit-learn jupyter
jupyter notebook FakeNEWSdetection_SGD.ipynb
```

Before running, set the path to `news.csv` in the data loading cell.

## Predicting on New News

After training, you can classify any article:

```python
def check_news(title, text=""):
    content = f"{title} {text}"
    label = search.predict([content])[0]
    score = search.decision_function([content])[0]  # >0 leans REAL, <0 leans FAKE
    return f"{label} (confidence score: {abs(score):.2f})"

check_news("Your headline here", "Your article body here")
```

To reuse the model without retraining, save and load it with joblib:

```python
import joblib
joblib.dump(search.best_estimator_, "fake_news_model.pkl")
model = joblib.load("fake_news_model.pkl")
```

## Limitations

- The model does **not fact-check**. It learns writing patterns from its training data, so it can be wrong on articles from other topics, languages or time periods.
- Very short inputs (for example, a one-line headline) give less reliable predictions than full articles.
- A true article written in a sensational style may be flagged as fake, and a carefully written false article may pass as real.

## Future Improvements

- Train on a larger and more diverse dataset
- Compare against other models (Logistic Regression, Linear SVM, transformer-based models)
- Deploy as a web app (for example, Flask or Streamlit)
- Add a fact-check lookup alongside the text classifier

## Author

**Rahul** — [GitHub](https://github.com/iamrahuldey00007)
