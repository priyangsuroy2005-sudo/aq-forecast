"""Turn forecasts into health-risk categories and plain-language advice.

The bands below are the US EPA PM2.5 AQI breakpoints, 2024 revision. Source: US EPA fact sheet "Final Updates
to the Air Quality Index (AQI) for Particulate Matter", February 2024, effective 6 May 2024.

Caveat: the AQI is normally computed from 24-hour average concentrations. Here the bands are applied to forecast
values: the expected category uses the mean of the 24 hourly median forecasts, but the worst-case category uses
the single highest hourly 90th percentile, so that category is indicative only.
General guidance only, not medical advice.
"""
import numpy as np

BANDS = [
    (9.0,   "Good",                           "Air quality is good. Normal outdoor activity is fine."),
    (35.4,  "Moderate",                       "Acceptable. Unusually sensitive people may want to reduce long outdoor exertion."),
    (55.4,  "Unhealthy for sensitive groups", "Children, older adults and people with asthma or heart/lung conditions should limit prolonged outdoor exertion."),
    (125.4, "Unhealthy",                      "Everyone should reduce prolonged outdoor exertion; sensitive groups should stay indoors where possible."),
    (225.4, "Very unhealthy",                 "Avoid outdoor exertion. Sensitive groups should stay indoors with clean air."),
    (np.inf, "Hazardous",                     "Stay indoors, keep activity light, and follow local health authority advice."),
]


def categorize(pm25):
    """Return the (category, advice) of the AQI band that a PM2.5 value in ug/m3 falls into."""
    for limit, category, advice in BANDS:
        if pm25 <= limit:
            return category, advice
    return BANDS[-1][1], BANDS[-1][2]


def make_alert(median, upper, threshold=55.5):
    """median/upper: arrays of hourly forecasts (e.g. 24 values of 50th and 90th percentile) IN ug/m3.
    Always pass the output of evaluate.predict(), which decodes every model type (scaled, residual,
    window-scaled, future-weather) back to ug/m3 - never raw network outputs.

    Returns a dict with the category for the expected day, the worst plausible hour, and a message.
    """
    median, upper = np.asarray(median), np.asarray(upper)
    expected_cat, advice = categorize(float(median.mean()))
    worst_cat, _ = categorize(float(upper.max()))
    peak_hour = int(upper.argmax()) + 1
    risk_note = ""
    if upper.max() >= threshold:
        risk_note = f" Possible high pollution around hour +{peak_hour} (up to about {upper.max():.0f} ug/m3)."
    return {
        "expected_category": expected_cat,
        "worst_case_category": worst_cat,
        "message": f"Next 24 h: {expected_cat}. {advice}{risk_note}",
    }


def onset_warnings(last_pm, upper, thresholds, median=None):
    """Onset warning with the CAUTIOUS rule (same definition as src/event_metrics.py): PM2.5 is still below
    the threshold now and the 90th-percentile forecast `upper` reaches it within the forecast horizon.
    `median` is optional and only adds whether the median forecast also reaches it.
    Returns one dict per threshold: threshold, now, q90_max, warning (bool), status (text)."""
    upper = np.asarray(upper, dtype=float)
    out = []
    for thr in thresholds:
        if last_pm >= thr:
            warn, status = False, "already above now (not an onset)"
        elif upper.max() >= thr:
            warn = True
            hour = int(np.argmax(upper >= thr)) + 1
            also = median is not None and float(np.max(median)) >= thr
            status = (f"WARNING: 90th percentile reaches it from hour +{hour}"
                      + (" (median too)" if also else " (median stays below)"))
        else:
            warn, status = False, "no onset expected"
        out.append({"threshold": float(thr), "now": round(float(last_pm), 1),
                    "q90_max": round(float(upper.max()), 1), "warning": warn, "status": status})
    return out
