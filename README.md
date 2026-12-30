# Fake News Detection
TF-IDF + Logistic Regression, with a small Flask web app.

## Run
Windows: extract the zip, then double-click run.bat (refresh the browser if the page is not ready).

    pip install -r requirements.txt
    python app.py          # open http://127.0.0.1:5000
    jupyter notebook       # to retrain using notebook.ipynb

## Dataset
fake_or_real_news.csv from github.com/lutzhamel/fake-news (English news).

## Limits
It learns writing patterns of this dataset. It does not verify facts and may
fail on new, Indian or Hindi news.
