"""
Flight Delay Prediction System
Deliverable 3: Deployment and Frontend - Web App (Streamlit)

Course: Data Science (V9)
Submitted by:
    Hamis Iqbal (F20242661206)
    Hafiz Muhammad Uneeb Qaiser (F20242661210)

Run locally:  streamlit run app.py
"""

import datetime as dt
import json

import altair as alt
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Flight Delay Prediction", page_icon="✈️", layout="centered")

AIRPORTS = {
    "EWR": "Newark Liberty International (EWR)",
    "JFK": "John F. Kennedy International (JFK)",
    "LGA": "LaGuardia (LGA)",
}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SEASONS = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
           6: "Summer", 7: "Summer", 8: "Summer", 9: "Fall", 10: "Fall", 11: "Fall"}


# ----------------------------------------------------------------------
# Load model and lookup data (cached so they load only once)
# ----------------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("model/flight_delay_model.joblib")


@st.cache_data
def load_data():
    with open("model/model_info.json") as f:
        info = json.load(f)
    return {
        "info": info,
        "routes": pd.read_csv("app_data/routes.csv"),
        "airlines": pd.read_csv("app_data/airlines.csv"),
        "carrier_routes": pd.read_csv("app_data/carrier_routes.csv"),
        "hour": pd.read_csv("app_data/stats_hour.csv"),
        "month": pd.read_csv("app_data/stats_month.csv"),
        "weekday": pd.read_csv("app_data/stats_weekday.csv"),
    }


model = load_model()
data = load_data()
info = data["info"]
routes = data["routes"]
airlines = data["airlines"].sort_values("airline_name")
carrier_routes = data["carrier_routes"]


def bar_chart(df, x, y, x_title, order=None):
    chart = (alt.Chart(df)
             .mark_bar(color="#4C72B0")
             .encode(x=alt.X(f"{x}:N", title=x_title, sort=order if order else None,
                             axis=alt.Axis(labelAngle=0)),
                     y=alt.Y(f"{y}:Q", title="Delayed flights (%)"),
                     tooltip=[alt.Tooltip(f"{x}:N", title=x_title),
                              alt.Tooltip(f"{y}:Q", title="Delayed (%)"),
                              alt.Tooltip("flights:Q", title="Flights", format=",")])
             .properties(height=300))
    st.altair_chart(chart, width="stretch")


# ----------------------------------------------------------------------
# Page header
# ----------------------------------------------------------------------
st.title("✈️ Flight Delay Prediction System")
st.write("Enter the details of a flight departing from New York (JFK, LGA or EWR) to estimate "
         "whether it is likely to arrive **more than 15 minutes late**.")

tab_predict, tab_insights, tab_about = st.tabs(["Predict", "Delay Insights", "About the Model"])

# ----------------------------------------------------------------------
# Tab 1: Prediction form
# ----------------------------------------------------------------------
with tab_predict:
    airline_name = st.selectbox("Airline", airlines["airline_name"].tolist(),
                                index=airlines["airline_name"].tolist().index("JetBlue Airways"))
    carrier = airlines.loc[airlines["airline_name"] == airline_name, "carrier"].iloc[0]

    col1, col2 = st.columns(2)
    with col1:
        origins = sorted(carrier_routes.loc[carrier_routes["carrier"] == carrier, "origin"].unique())
        origin = st.selectbox("Origin airport", origins, format_func=lambda a: AIRPORTS[a])
    with col2:
        dests = sorted(carrier_routes.loc[(carrier_routes["carrier"] == carrier) &
                                          (carrier_routes["origin"] == origin), "dest"].unique())
        dest = st.selectbox("Destination airport", dests,
                            help="Only destinations this airline flies to from the chosen origin are listed.")

    col3, col4 = st.columns(2)
    with col3:
        flight_date = st.date_input("Flight date", value=dt.date.today())
    with col4:
        dep_time = st.time_input("Scheduled departure time", value=dt.time(17, 0),
                                 step=dt.timedelta(minutes=15))

    route = routes[(routes["origin"] == origin) & (routes["dest"] == dest)].iloc[0]
    distance = int(route["distance"])
    st.caption(f"Route distance: **{distance:,} miles**")

    if st.button("Predict delay", type="primary", width="stretch"):
        month = flight_date.month
        weekday = flight_date.weekday()
        hour = dep_time.hour

        row = pd.DataFrame([{
            "season": SEASONS[month],
            "carrier": carrier,
            "origin": origin,
            "dest": dest,
            "month": month,
            "day_of_week_num": weekday,
            "dep_hour": hour,
            "is_weekend": int(weekday >= 5),
            "distance": distance,
        }])[info["features"]]

        score = model.predict_proba(row)[0, 1]
        delayed = score >= 0.5

        st.divider()
        if delayed:
            st.error(f"### Likely DELAYED (more than 15 minutes)\nDelay risk score: **{score:.0%}**")
        else:
            st.success(f"### Likely ON TIME\nDelay risk score: **{score:.0%}**")
        st.progress(float(score))
        st.caption("The model predicts **Delayed** when the risk score is 50% or higher. "
                   "The model was trained to give extra weight to delayed flights, so the score "
                   "is a risk level, not the exact chance of a delay.")

        if hour < 5:
            st.warning("The training data has almost no departures before 5 AM, "
                       "so predictions for this time are less reliable.")

        st.subheader("Historical delay rates for this flight")
        air_rate = airlines.loc[airlines["carrier"] == carrier, "delay_rate"].iloc[0]
        hour_stats = data["hour"].set_index("hour")["delay_rate"]
        hour_rate = hour_stats.get(hour)
        month_rate = data["month"].set_index("month").loc[month, "delay_rate"]

        m1, m2 = st.columns(2)
        m1.metric("This route", f"{route['delay_rate']:.1f}%", help=f"{int(route['flights']):,} flights in 2013")
        m2.metric("This airline", f"{air_rate:.1f}%")
        m3, m4 = st.columns(2)
        m3.metric(f"{dep_time.strftime('%I %p').lstrip('0')} departures",
                  f"{hour_rate:.1f}%" if hour_rate is not None else "n/a")
        m4.metric(f"{MONTHS[month - 1]} flights", f"{month_rate:.1f}%")
        st.caption(f"Average for all flights: {info['base_delay_rate']:.1%} delayed. "
                   "Rates are from 2013 New York departures.")

# ----------------------------------------------------------------------
# Tab 2: Insights from the data
# ----------------------------------------------------------------------
with tab_insights:
    st.write("Share of flights that arrived more than 15 minutes late, from "
             f"{routes['flights'].sum():,} flights departing New York in 2013.")

    st.subheader("By scheduled departure hour")
    bar_chart(data["hour"], "hour", "delay_rate", "Departure hour",
              order=data["hour"]["hour"].astype(str).tolist())
    st.caption("Delays build up through the day: evening flights are delayed about three times "
               "as often as early-morning flights.")

    st.subheader("By month")
    m = data["month"].copy()
    m["month"] = m["month"].map(lambda i: MONTHS[i - 1])
    bar_chart(m, "month", "delay_rate", "Month", order=MONTHS)

    st.subheader("By day of the week")
    w = data["weekday"].copy()
    w["weekday"] = w["weekday"].map(lambda i: WEEKDAYS[i][:3])
    bar_chart(w, "weekday", "delay_rate", "Day", order=[d[:3] for d in WEEKDAYS])

    st.subheader("By airline")
    a = airlines.sort_values("delay_rate", ascending=False)
    chart = (alt.Chart(a)
             .mark_bar(color="#8172B3")
             .encode(y=alt.Y("airline_name:N", sort="-x", title=None),
                     x=alt.X("delay_rate:Q", title="Delayed flights (%)"),
                     tooltip=[alt.Tooltip("airline_name:N", title="Airline"),
                              alt.Tooltip("delay_rate:Q", title="Delayed (%)"),
                              alt.Tooltip("flights:Q", title="Flights", format=",")])
             .properties(height=420))
    st.altair_chart(chart, width="stretch")

# ----------------------------------------------------------------------
# Tab 3: Model details
# ----------------------------------------------------------------------
with tab_about:
    st.subheader("Model")
    st.write(f"**{info['model']}**, selected in Deliverable 2 because it had the highest "
             "F1-score of the three models tested (Logistic Regression, Decision Tree, Random Forest).")

    st.subheader("Test set performance")
    tm = info["test_metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{tm['accuracy']:.1%}")
    c2.metric("Precision", f"{tm['precision']:.1%}")
    c3.metric("Recall", f"{tm['recall']:.1%}")
    c4.metric("F1-score", f"{tm['f1']:.3f}")
    st.caption(f"Trained on {info['train_rows']:,} flights and tested on {info['test_rows']:,} "
               "unseen flights (80/20 split). Precision, recall and F1 are for the Delayed class.")

    st.subheader("Inputs used")
    st.write("Airline, origin airport, destination airport, route distance, month, season, "
             "day of week, weekend or weekday, and scheduled departure hour. Only information "
             "known before departure is used.")

    st.subheader("Settings")
    p = info["parameters"]
    st.table(pd.DataFrame({
        "Setting": ["Number of trees", "Maximum tree depth", "Minimum samples per leaf",
                    "Features tried at each split", "Class weight"],
        "Value": [str(p["n_estimators"]), "No limit" if p["max_depth"] is None else str(p["max_depth"]),
                  str(p["min_samples_leaf"]), f"{p['max_features']:.0%} of features",
                  "Balanced (extra weight on delayed flights)"],
    }).set_index("Setting"))

    st.subheader("Limitations")
    st.write("- Trained on 2013 flights from the three New York airports only.\n"
             "- No weather or air-traffic data, so delays caused by storms, congestion or "
             "technical faults cannot be predicted.\n"
             "- Predicts delayed or not delayed, not the number of minutes.")
