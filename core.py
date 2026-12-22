import numpy as np
import pandas as pd


def build_features(bins):
    groups = bins.groupby("seg", sort=False)
    span = groups["bin"].shift(-6) - groups["bin"].shift(6)
    rate = (groups["alt"].shift(-6) - groups["alt"].shift(6)) / 2
    mean = groups["roc"].transform(lambda s: s.rolling(3).mean())
    labels = np.select([rate < -300, rate > 300], [0, 2], default=1)
    return bins.assign(r30=mean, y=labels).loc[span.eq(12)]


def predict_nb(train, test):
    x = test["r30"].to_numpy()
    scores = []
    for k in range(3):
        values = train.loc[train["y"] == k, "r30"]
        var = values.var(ddof=0) + 1e-6
        penalty = np.log(var) + (x - values.mean()) ** 2 / var
        scores.append(np.log(len(values) / len(train)) - penalty / 2)
    return np.argmax(scores, axis=0)


def calibrate(train):
    v = train["r30"].to_numpy()
    y = train["y"].to_numpy()

    def macro_f1(q):
        pred = np.select([v < -q, v > q], [0, 2], default=1)
        c = np.bincount(3 * y + pred, minlength=9).reshape(3, 3)
        return np.mean(2 * c.diagonal() / (c.sum(0) + c.sum(1)))

    return max(range(50, 651, 25), key=macro_f1)


if __name__ == "__main__":
    raw = pd.read_csv("data.csv").sort_values(["icao", "ts"])
    split = raw["icao"].ne(raw["icao"].shift()) | raw["ts"].diff().gt(15)
    raw = raw.assign(seg=split.cumsum(), bin=raw["ts"] // 10)
    bins = raw.groupby(["icao", "seg", "bin"], as_index=False)[["alt", "roc"]].median()
    data = build_features(bins).reset_index(drop=True)
    ref = pd.read_csv("predictions.csv")
    assert len(data) == len(ref) == 15313
    np.testing.assert_array_equal(data["y"], ref["y"])
    np.testing.assert_allclose(data["r30"], ref["r30"])
    for address in data["icao"].unique():
        mask = data["icao"].eq(address)
        train, test = data[~mask], data[mask]
        q = calibrate(train)
        assert q == 125
        np.testing.assert_array_equal(predict_nb(train, test), ref.loc[mask, "Pr30"])
        v = test["r30"]
        pred = np.select([v < -q, v > q], [0, 2], default=1)
        np.testing.assert_array_equal(pred, ref.loc[mask, "Ptuned"])
    print("Verified", len(data), data.icao.nunique())

