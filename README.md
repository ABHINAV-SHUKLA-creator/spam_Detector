# Spam Detector

SMS/email spam classifier: TF-IDF + (Naive Bayes | Logistic Regression | Linear SVM),
best model picked by F1, served through a Flask app and REST API.

## Dataset and Libraries 
The SMS Spam Collection (UCI/Kaggle, about 5,574 labelled messages) is split 80/20 with stratification. The 1,115 test messages hold 149 spam and 966 ham (imbalanced). 
Libraries: pandas, scikit-learn, joblib, Flask, matplotlib, requests, pytest.

## Structure
```
spam-detector/
├── app.py                 # Flask web app + /api/predict
├── requirements.txt
├── data/spam.csv          # created by download_data.py
├── models/                # saved model + confusion matrix
├── src/
│   ├── preprocess.py      # text cleaning
│   ├── download_data.py   # fetch SMS Spam Collection
│   ├── train.py           # train, compare, save best
│   └── predict.py         # inference helper
├── templates/index.html   # simple UI
└── tests/test_basic.py
```

## Run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.download_data
python -m src.train
python -m src.predict "You won a free prize! Click now"
python app.py        # open http://127.0.0.1:5000
pytest
```

## API
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" -d '{"text":"Free entry! Call now"}'
```

## Ideas to extend
- Add email data (Enron / SpamAssassin) and retrain
- Fine-tune DistilBERT for harder cases
- Tune the spam threshold to reduce false positives
- Dockerize and deploy (Render, Railway)
