# ADS-B Flight Phase Classification

Classify descent, level flight and climb from ADS-B observations with calibrated thresholds and Gaussian naive Bayes. Evaluation holds out one aircraft address at a time.

## Quick start

Use Python 3.12 in a virtual environment. From the repository root, run:

```bash
python -m pip install -r requirements.txt
python experiment.py
python core.py
python charts.py
python audit.py
```

- **experiment.py** downloads and verifies the [public sample](https://github.com/junzis/flight-data-processor/blob/master/data/sample_adsb_decoded.csv) from Junzi Sun’s flight-data-processor repository. It writes out-of-fold predictions and metrics to local CSV files.
- **core.py** independently checks the labels, rolling features, threshold selection and predictions for all 20 held-out addresses.
- **charts.py** plots the flight profile, transition errors and an example of timing differences.
- **audit.py** checks duplicate sensitivity, compares training thresholds and performs 10,000 paired bootstrap resamples by aircraft address using fixed out-of-fold predictions.

The plots use Chinese labels. Install a CJK font such as Noto Sans CJK SC if needed. To run offline, place the unmodified sample in the project root as `data.csv`. The scripts overwrite generated files on subsequent runs.

## Method and scope

Split each address at gaps longer than 15 seconds and aggregate observations in 10-second bins. For the main comparison, use the last three bins of vertical rate. The threshold search evaluates 25 values from 50 to 650 ft/min using only training addresses.

The reference labels use altitude changes from 60 seconds before to 60 seconds after each bin. Absolute rates up to 300 ft/min count as level flight. This is a retrospective proxy, not independently annotated operational ground truth. Level flight can include temporary level-offs. Scores measure agreement with this proxy.

The input and generated data stay local. See the [upstream project](https://github.com/junzis/flight-data-processor) for the dataset context and terms.
