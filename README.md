# 🏨 Hotel Arrival Forecast

**Forecast how many guests will arrive at a hotel on any date, 14 days in advance, so managers can plan front-desk and housekeeping staff.**

![App screenshot](images/app_predict.png)

---

## Problem statement and impact

Hotels roster staff days or weeks ahead. Too few staff on a busy day means long check-in queues; too many on a quiet day wastes money.

- **User:** the hotel manager planning staff
- **Prediction:** number of guests arriving on a date (regression)
- **When:** 14 days before the arrival date, using only information the hotel has on that day
- **Success measure:** MAE (guests off per day), RMSE and R² on future dates the model has never seen

## Dataset

- **Source:** [Hotel Booking Demand, Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- **Size:** 119,390 bookings, 32 columns, July 2015 to August 2017
- **Hotels:** a City Hotel and a Resort Hotel in Portugal
- **Target built from it:** arrivals per hotel per day (bookings for that date that were not cancelled)

## Approach

1. **Cleaning:** removed 826 impossible rows (zero nights, zero guests, negative price). Kept duplicate rows, since without a booking ID they can be real group bookings. Dropped `company` (94% empty) and `reservation_status` (only known after the stay, so it would leak the answer).
2. **Daily table:** one row per hotel per day (1,586 rows, 1,546 after the first three weeks that have no history).
3. **Features (all known 14 days ahead):**
   - `bookings_on_hand_14`: bookings made by the cutoff and not cancelled by then
   - `arrivals_14_days_ago` and `average_daily_arrivals_week` (week ending 14 days ago)
   - `arrivals_last_year` (same weekday), with first-year gaps filled by the weekly average and a `has_last_year` flag
   - `month`, `weekday`, `week_of_year`, `hotel`
4. **Split by date:** first 80% of days for training (Jul 2015 to Mar 2017), last 20% for testing (Mar 30 to Aug 31, 2017). No shuffling.
5. **Preprocessing after the split:** one-hot encoding and `StandardScaler`, fitted on training data only.
6. **Models:** Linear Regression (baseline), Decision Tree, Random Forest, XGBoost, Voting.
7. **Tuning:** `GridSearchCV` with `TimeSeriesSplit(5)`, so every fold trains on earlier dates.
8. **Explainability:** SHAP on the final model.
9. **Deployment:** model, scaler and column lists saved with `joblib` and loaded by a Streamlit app.

## Results

| Model | MAE | RMSE | Test R² | Train R² |
|---|---|---|---|---|
| Linear Regression (baseline) | 4.77 | 6.14 | 0.925 | 0.863 |
| Decision Tree | 8.15 | 11.07 | 0.754 | 1.000 |
| Random Forest | 4.81 | 6.18 | 0.924 | 0.979 |
| XGBoost | 5.01 | 6.57 | 0.914 | 0.998 |
| **Random Forest (tuned) — final** | **4.64** | **6.00** | **0.928** | **0.915** |
| XGBoost (tuned) | 4.85 | 6.19 | 0.923 | 0.904 |
| Voting (RF + XGB) | 4.60 | 5.94 | 0.929 | 0.914 |

The tuned Random Forest is off by about **4.6 guests a day**, when a test day averages about 53 guests. Voting is within 0.001 R², so the simpler single model was kept.

## Key insights

- **Bookings on hand drives the forecast.** On its own it explains about 91% of the variation in daily arrivals. SHAP shows it pushing forecasts from about −20 to +75 guests.
- **Season and recent trend only fine-tune** (week of year, weekly average, last year).
- **Score journey:** basic calendar features ≈ 0.63 → past arrivals ≈ 0.66 → last year and tuning ≈ 0.70 → bookings on hand ≈ 0.93.
- **Tuning fixed overfitting:** Random Forest train R² dropped from 0.98 to 0.92 while test R² rose to 0.928.

![SHAP summary](images/shap_summary.png)

## Error analysis

- Average error is about 5.2 guests at the City Hotel and 4.1 at the Resort Hotel.
- Busy days (above-median arrivals) are harder: 5.2 vs 4.0 guests.
- 7 of the 10 worst days were **under-predicted**, most likely because of last-minute bookings made inside the 14-day window.

## Challenges faced

- **Leakage:** `reservation_status` reveals the outcome, so it was dropped; only its date is used, and only to check whether a booking was already cancelled at the cutoff.
- **Overfitting:** the untuned Decision Tree scored 1.00 on train and 0.75 on test. Grid search with depth and leaf limits fixed it for the tree ensembles.
- **Losing data:** a "last year" feature first deleted a whole year and gave an inflated score on a shorter test. Gaps were filled instead, keeping all the data.
- **Plateau:** standard time-series features stalled near 0.70 until bookings on hand was built from how a manager actually forecasts.

## How to run locally

```bash
git clone <your-repo-url>
cd <repo-folder>
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

The notebook `Hotel_Arrival_Forecast.ipynb` rebuilds everything and saves the model files to `models/`.

## Project structure

```
├── Hotel_Arrival_Forecast.ipynb   # EDA, preprocessing, modelling, SHAP, error analysis
├── app.py                         # Streamlit app
├── requirements.txt
├── data/hotel_bookings.csv
├── models/                        # saved model, scaler, column lists (joblib)
└── images/                        # screenshots used in this README
```

## Limitations and future work

- Cannot see bookings made inside the last 14 days; a second, 7-day-ahead forecast could catch them.
- Only two hotels in one country, 2015–2017.
- Try separate models per hotel, and deploy on Streamlit Community Cloud.

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · SHAP · joblib · Streamlit · Git/GitHub

## Contact

**Austin P Jose** · [LinkedIn](https://www.linkedin.com/in/austin-p-jose-a69b03353) · [Portfolio](https://personal-site-psi-six-19.vercel.app/)
