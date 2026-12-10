# Wind Velocity Forecasting with LSTM

An **LSTM neural network** that forecasts next-day wind speed in Atlanta from 10 years of daily weather data, tuned through a series of controlled experiments.

*Michelle Adamson · MSA 8600 Deep Learning & Generative AI, Georgia State University (Spring 2026)*

## Goal

Predict tomorrow's average wind velocity in Atlanta from past daily observations. Wind forecasts feed into renewable energy planning and general weather forecasting.

**Data:** 3,652 daily observations (2001–2011) with average, maximum, and minimum wind velocity and wind direction. The dataset has no missing values. Daily averages range from about 2 to 45 mph.

**Setup**
- Chronological 70/30 train/validation split (2,556 / 1,096 days), so the model is always evaluated on later dates than it trained on
- Min-Max scaling fit on the training data only
- Each input is a window of past days; the target is the next day's average velocity

**Architecture:** 4 stacked LSTM layers (50 units each, tanh), dropout after each layer, and a dense output layer. Trained with Adam (learning rate 0.001), MSE loss, batch size 32, for 50 epochs. 71,051 parameters.

## Experiments

Starting from a baseline (50-day window, 0.2 dropout, validation MSE 32.0), one setting was changed at a time:

| Experiment | Tested | Result |
|---|---|---|
| Extra predictors | Added wind direction, max, and min | **Worse.** These features added noise. |
| Model capacity | 100 units per layer instead of 50 | No improvement |
| Lookback window | 30, 50, 70, 90, 180, and 365 days | **90 days was best** |
| Dropout | 0.0, 0.1, and 0.2 | **0.1 was best.** 0.0 overfit, and 0.2 held the model back. |

## Results

| | Validation MSE | RMSE |
|---|---|---|
| Baseline (50-day window, 0.2 dropout) | 32.0 | ~5.7 mph |
| **Tuned (90-day window, 0.1 dropout)** | **28.5** | **~5.3 mph** |

The tuned model cut error by about **11%**. LSTM training isn't seeded, so results vary slightly from run to run. The run saved in this notebook reached a validation MSE of 29.6.

![Validation predictions vs. actual](images/wind_validation_predictions.png)

**What the model gets right and wrong**
- It tracks normal conditions (5–20 mph) and the shift between calm and windy periods well.
- It **consistently underestimates extreme wind events above 30 mph.** Storms usually have no warning sign in past wind data alone, and MSE loss pulls predictions toward the average.
- Performance holds steady between the training and validation periods, so the model generalizes rather than memorizing.

<img src="images/wind_training_loss.png" width="45%">

**Next steps:** add other weather data (pressure, temperature, storm indicators) to catch extreme events, hold out a separate test set, and seed training so runs are reproducible.

## Files

| File | Contents |
|---|---|
| `notebooks/wind_lstm_forecasting.ipynb` | Data prep, LSTM model, training, and evaluation, with outputs |
| `reports/Wind_Forecasting_Report.pdf` | Written report |
| `reports/Wind_Forecasting_Presentation.pdf` | Presentation slides |
| `images/` | Charts from the notebook |

## Data

The Atlanta wind dataset was provided through Georgia State University coursework and isn't included. To re-run the notebook, place it at `data/Atlanta_Wind.csv`. Portions of the code were adapted from course notebooks, as noted in the code comments.

## Tools

Python · TensorFlow / Keras · scikit-learn · pandas · NumPy · matplotlib
