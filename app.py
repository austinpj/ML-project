import datetime as dt

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

st.set_page_config(page_title="Hotel Arrival Forecast", page_icon="🏨", layout="wide")

MODEL_DIR = "models"
DATA_PATH = "data/hotel_bookings.csv"

# Test-set results from the notebook (time-based split, test period Mar-Aug 2017)
RESULTS = pd.DataFrame(
    {
        "Model": [
            "Linear Regression (baseline)",
            "Decision Tree",
            "Random Forest",
            "XGBoost",
            "Random Forest (tuned)",
            "XGBoost (tuned)",
            "Voting (RF + XGB)",
        ],
        "MAE": [4.77, 8.15, 4.81, 5.01, 4.64, 4.85, 4.60],
        "RMSE": [6.14, 11.07, 6.18, 6.57, 6.00, 6.19, 5.94],
        "Test R²": [0.925, 0.754, 0.924, 0.914, 0.928, 0.923, 0.929],
        "Train R²": [0.863, 1.000, 0.979, 0.998, 0.915, 0.904, 0.914],
    }
)

FRIENDLY = {
    "hotel": "Hotel type",
    "bookings_on_hand_14": "Bookings on hand (14 days before)",
    "week_of_year": "Week of year",
    "arrivals_14_days_ago": "Arrivals 14 days ago",
    "average_daily_arrivals_week": "Recent weekly average",
    "arrivals_last_year": "Arrivals same day last year",
    "has_last_year": "Last-year data available",
    "month": "Month",
    "weekday": "Day of week",
}


# ---------- loading ----------
@st.cache_resource
def load_artifacts():
    model = joblib.load(f"{MODEL_DIR}/hotel_rf_model.pkl")
    scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    columns = joblib.load(f"{MODEL_DIR}/feature_columns.pkl")
    scale_features = joblib.load(f"{MODEL_DIR}/scale_features.pkl")
    explainer = shap.TreeExplainer(model)
    return model, scaler, columns, scale_features, explainer


@st.cache_data
def load_daily_arrivals():
    df = pd.read_csv(DATA_PATH)
    df["arrival_date"] = pd.to_datetime(
        df["arrival_date_year"].astype(str) + "-" + df["arrival_date_month"] + "-"
        + df["arrival_date_day_of_month"].astype(str),
        format="%Y-%B-%d",
    )
    df["arrivals"] = 1 - df["is_canceled"]
    daily = df.groupby(["hotel", "arrival_date"])["arrivals"].sum().reset_index()
    daily["month"] = daily["arrival_date"].dt.month
    daily["weekday"] = daily["arrival_date"].dt.day_name()
    return daily


# ---------- prediction helpers ----------
def build_row(hotel, arrival_date, bookings_on_hand, arrivals_14, weekly_avg, last_year, has_last_year,
              columns, scaler, scale_features):
    """Turn the form inputs into one row in exactly the shape the model was trained on."""
    if not has_last_year:
        last_year = weekly_avg  # same gap-filling rule as in the notebook

    raw = {
        "hotel": 1 if hotel == "City Hotel" else 0,
        "bookings_on_hand_14": bookings_on_hand,
        "week_of_year": int(pd.Timestamp(arrival_date).isocalendar().week),
        "arrivals_14_days_ago": arrivals_14,
        "average_daily_arrivals_week": weekly_avg,
        "arrivals_last_year": last_year,
        "has_last_year": int(has_last_year),
    }
    row = pd.DataFrame([raw])

    # one-hot month and weekday the same way as get_dummies(drop_first=True)
    month = pd.Timestamp(arrival_date).month
    weekday = pd.Timestamp(arrival_date).dayofweek
    for col in columns:
        if col.startswith("month_"):
            row[col] = int(int(col.split("_")[1]) == month)
        elif col.startswith("weekday_"):
            row[col] = int(int(col.split("_")[1]) == weekday)

    row = row.reindex(columns=columns, fill_value=0)
    row[scale_features] = scaler.transform(row[scale_features])
    return row


def prediction_range(model, row):
    """Spread of the individual trees gives a rough 80% range."""
    tree_preds = np.array([t.predict(row.values)[0] for t in model.estimators_])
    return np.percentile(tree_preds, 10), np.percentile(tree_preds, 90)


def readable_contributions(shap_row, columns):
    """Group one-hot columns back into 'Month' and 'Day of week' and use friendly names."""
    totals = {}
    for value, col in zip(shap_row, columns):
        base = "month" if col.startswith("month_") else "weekday" if col.startswith("weekday_") else col
        name = FRIENDLY.get(base, base)
        totals[name] = totals.get(name, 0) + value
    return pd.Series(totals).sort_values(key=abs, ascending=True)


# ---------- page ----------
st.title("🏨 Hotel Arrival Forecast")
st.caption("Predict how many guests will arrive on a date, 14 days in advance, so the hotel can plan staff.")

try:
    model, scaler, columns, scale_features, explainer = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run the notebook's 'Save the model' cell first, so the models folder has the four .pkl files.")
    st.stop()

tab_predict, tab_insights, tab_perf, tab_about = st.tabs(
    ["🔮 Predict", "📊 Data Insights", "📈 Model Performance", "ℹ️ About"]
)

# ---------- Predict ----------
with tab_predict:
    st.subheader("Forecast arrivals for a date")
    st.write("Fill in what the hotel knows **14 days before** the arrival date.")

    with st.form("predict_form"):
        c1, c2 = st.columns(2)
        with c1:
            hotel = st.selectbox("Hotel", ["City Hotel", "Resort Hotel"])
            arrival_date = st.date_input("Arrival date", value=dt.date(2017, 7, 15))
            bookings_on_hand = st.number_input(
                "Bookings on hand (active bookings 14 days before arrival)",
                min_value=0, max_value=500, value=60, step=1,
            )
        with c2:
            arrivals_14 = st.number_input("Guests who arrived 14 days ago", min_value=0, max_value=500, value=50, step=1)
            weekly_avg = st.number_input(
                "Average daily arrivals, the week ending 14 days ago",
                min_value=0.0, max_value=500.0, value=50.0, step=0.5,
            )
            has_last_year = st.checkbox("I know arrivals on the same weekday last year", value=True)
            last_year = st.number_input(
                "Arrivals on the same weekday last year",
                min_value=0, max_value=500, value=50, step=1, disabled=not has_last_year,
            )
        submitted = st.form_submit_button("Predict arrivals", type="primary")

    if submitted:
        try:
            row = build_row(hotel, arrival_date, bookings_on_hand, arrivals_14, weekly_avg, last_year,
                            has_last_year, columns, scaler, scale_features)
            pred = float(model.predict(row)[0])
            low, high = prediction_range(model, row)

            m1, m2, m3 = st.columns(3)
            m1.metric("Expected arrivals", f"{pred:.0f} guests")
            m2.metric("Likely range", f"{low:.0f} – {high:.0f}")
            m3.metric("Typical error", "± 5 guests")

            if pred >= 80:
                st.warning("Busy day expected. Consider extra front-desk and housekeeping staff.")
            elif pred <= 25:
                st.info("Quiet day expected. A lighter roster should be enough.")
            else:
                st.success("Normal day expected.")

            st.markdown("#### Why this prediction?")
            contrib = readable_contributions(explainer.shap_values(row)[0], columns)
            fig, ax = plt.subplots(figsize=(7, 4))
            colors = ["#d9534f" if v > 0 else "#2b7bba" for v in contrib.values]
            ax.barh(contrib.index, contrib.values, color=colors)
            ax.axvline(0, color="grey", linewidth=0.8)
            ax.set_xlabel("Effect on forecast (guests)")
            ax.spines[["top", "right"]].set_visible(False)
            st.pyplot(fig)
            st.caption(
                f"Starts from the average day ({float(np.ravel(explainer.expected_value)[0]):.0f} guests). "
                "Red bars push the forecast up, blue bars pull it down."
            )
        except Exception as e:
            st.error(f"Something went wrong with these inputs. Please check them and try again. ({e})")

# ---------- Data Insights ----------
with tab_insights:
    st.subheader("What the data shows")
    try:
        daily = load_daily_arrivals()
        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

        by_month = daily.groupby(["month", "hotel"])["arrivals"].mean().unstack()
        by_month.index = [month_names[m - 1] for m in by_month.index]
        st.markdown("**Average daily arrivals by month**")
        st.bar_chart(by_month)
        st.caption("City Hotel gets more guests every month. Both hotels are quietest in December and January, "
                   "and City Hotel is busiest in spring (April to June) and early autumn (September to October).")

        order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        by_day = daily.groupby(["weekday", "hotel"])["arrivals"].mean().unstack().reindex(order)
        st.markdown("**Average daily arrivals by day of week**")
        st.bar_chart(by_day)
        st.caption("Arrivals change by day of the week, so weekday is part of the model.")

        st.markdown("**Bookings on hand vs actual arrivals**")
        st.write(
            "The strongest signal by far is how many bookings are still active 14 days before arrival. "
            "On its own it explains about 91% of the variation in daily arrivals."
        )
    except FileNotFoundError:
        st.warning("Dataset not found at data/hotel_bookings.csv, so insights can't be shown.")

# ---------- Model Performance ----------
with tab_perf:
    st.subheader("How the models compare")
    st.dataframe(RESULTS, hide_index=True, width="stretch")
    st.markdown(
        """
- **Final model: tuned Random Forest.** Test R² 0.928, off by about **4.6 guests a day** on average
  (test days average about 53 arrivals).
- Tuning closed the overfitting gap: train R² went from 0.98 to 0.92 while test R² improved.
- Voting scores the same within 0.001, so the simpler single model was kept.
- Data was split **by date**, so the model is always tested on future days it has never seen.
"""
    )
    st.markdown("**Where the model struggles (error analysis)**")
    st.write(
        "Errors are larger on busy days and at City Hotel. On its worst days it usually predicts too low, "
        "most likely because of last-minute bookings made inside the 14-day window."
    )

# ---------- About ----------
with tab_about:
    st.subheader("About this project")
    st.markdown(
        """
**Problem.** Hotels need to know how many guests will arrive so they can plan front-desk and housekeeping staff.
This app forecasts daily arrivals **14 days ahead**, using only information the hotel actually has on that day.

**Data.** Hotel Booking Demand dataset (Kaggle): about 119,000 bookings from a City Hotel and a Resort Hotel
in Portugal, July 2015 to August 2017, turned into one row per hotel per day.

**Key features.**
- Bookings on hand 14 days before arrival (booked by then and not yet cancelled)
- Arrivals 14 days ago, and the recent weekly average
- Arrivals on the same weekday last year
- Month, day of week, week of year, hotel type

**How to use.** Open *Predict*, enter what the hotel knows 14 days before the date, and press *Predict arrivals*.

**Built with** Python, pandas, scikit-learn, SHAP and Streamlit.

**Author:** Austin P Jose
"""
    )