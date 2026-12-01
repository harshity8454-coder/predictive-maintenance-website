# Predictive Maintenance Website

Flask + Bootstrap 5 web app for the APA project (AI4I 2020 machine failure prediction, Random Forest).

## Pages
- `/` – Prediction dashboard (sliders -> failure probability, threshold 0.40)
- `/performance` – Model comparison, threshold tuning, confusion matrix, feature importance

## Run it
```bash
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000

On the first run the app downloads the AI4I dataset (UCI id 601), trains the models
(about 30 seconds) and saves `model.pkl` and `metrics.json`. Later runs start instantly.
You need internet for that first run. To retrain, delete those two files or run `python train_model.py`.

## Offline?
Download `ai4i2020.csv` and put it next to `app.py`. It is used if the UCI download fails.

## Files
- `app.py` – Flask routes (`/`, `/performance`, `POST /predict`)
- `train_model.py` – training code taken from the notebook
- `templates/` – Bootstrap 5 pages
