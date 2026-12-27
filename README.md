# Flight Delay Prediction System – Deliverable 3: Deployment and Frontend

Course: Data Science (V9)
Submitted by: Hamis Iqbal (F20242661206), Hafiz Muhammad Uneeb Qaiser (F20242661210)

A Streamlit web app that predicts whether a flight departing New York (JFK, LGA, EWR) will
arrive more than 15 minutes late, using the tuned Random Forest model selected in Deliverable 2.

## Files

| File / folder | Purpose |
|---|---|
| app.py | Streamlit web app (frontend) |
| train_final_model.py | Trains the final model and creates the files in model/ and app_data/ |
| model/flight_delay_model.joblib | Trained model (encoding + Random Forest) |
| model/model_info.json | Test-set metrics and model settings |
| app_data/ | Route, airline and delay-rate tables used by the app |
| data/flights_cleaned.csv | Cleaned dataset from Deliverable 1 (only needed for retraining) |
| requirements.txt | Python packages |
| .streamlit/config.toml | App theme and settings |

## Run locally

```
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

To retrain the model (optional, takes about 20 seconds):

```
python train_final_model.py
```

## Deployment (Streamlit Community Cloud)

1. Push this folder to a public GitHub repository.
2. Sign in at https://share.streamlit.io with GitHub and click **Create app**.
3. Select the repository, branch `main`, and main file `app.py`.
4. Under **Advanced settings**, choose Python 3.13.
5. Click **Deploy**. The app gets a public URL like `https://<name>.streamlit.app`.

## App features

- **Predict:** choose airline, origin, destination, date and departure time to get a
  delayed / on-time prediction with a risk score and historical delay rates for that route,
  airline, hour and month.
- **Delay Insights:** interactive charts of delay rates by hour, month, weekday and airline.
- **About the Model:** test-set accuracy, precision, recall, F1-score, inputs and limitations.
