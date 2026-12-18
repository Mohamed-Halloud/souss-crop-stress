"""Shared helpers for the baseline scripts."""
import pandas as pd

K = 3  # horizon in weekly steps (y = stress in any of the next 3 weeks)
NON_FEATURES = ("parcel_id", "date", "y", "y_now", "split", "onset_row", "year", "ndvi_z")


def add_persistence(df):
    """y_now = label of the row K steps earlier, i.e. stress observed up to time t."""
    df = df.sort_values(["parcel_id", "date"]).copy()
    df["y_now"] = df.groupby("parcel_id")["y"].shift(K)
    return df.dropna(subset=["y_now"])  # same rows for every model


def add_ndvi_anomaly(df, fit_mask):
    """ndvi_z = NDVI anomaly vs the parcel / week-of-year normal, fitted on rows in fit_mask only.

    Used by the simple NDVI threshold baseline: low ndvi_z = stress.
    """
    df = df.copy()
    woy = df["date"].dt.isocalendar().week.astype(int).clip(upper=52)
    fit = df[fit_mask].assign(woy=woy[fit_mask])
    clim = fit.groupby(["parcel_id", "woy"])["ndvi"].mean()
    normal = pd.Series(list(zip(df["parcel_id"], woy))).map(clim).to_numpy()
    anom = df["ndvi"] - normal
    sigma = anom[fit_mask].groupby(df.loc[fit_mask, "parcel_id"]).std()
    df["ndvi_z"] = anom / df["parcel_id"].map(sigma)
    # weeks of year with no training value (rare): fall back to the parcel mean
    fallback = (df["ndvi"] - df["parcel_id"].map(fit.groupby("parcel_id")["ndvi"].mean())) \
        / df["parcel_id"].map(sigma)
    df["ndvi_z"] = df["ndvi_z"].fillna(fallback)
    return df


def purge_end(d, k_weeks=K):
    """Drop the last k weeks of a period: their targets fall in the next period."""
    return d[d["date"] <= d["date"].max() - pd.Timedelta(weeks=k_weeks)]
