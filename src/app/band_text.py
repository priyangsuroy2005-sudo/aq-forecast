"""Plain-language text for each US EPA PM2.5 AQI band, shown by the dashboard (presentation only).

Every sentence below is quoted EXACTLY from US EPA / AirNow; nothing medical is added here. Do not reword them
(tests/test_live.py checks every string against the quoted originals).

- "meaning": AirNow, "AQI Basics"            https://www.airnow.gov/aqi/aqi-basics/
- "advice":  EPA, "Air Quality Guide for Particle Pollution", February 2023 (EPA-452/F-23-002)
             https://www.airnow.gov/sites/default/files/2023-03/air-quality-guide-for-particle-pollution_0.pdf
- "sensitive_groups": the same guide.
The ug/m3 limits of the bands are NOT defined here: they stay in src/alerts.py (US EPA fact sheet, February 2024,
effective 6 May 2024). The 2023 guide gives AQI ranges only; the ug/m3 limits come from the 2024 fact sheet.

Keys are the EPA band names. src/alerts.py spells two of them in lower case ("Unhealthy for sensitive groups",
"Very unhealthy"); band_key() maps an alerts.py category to its key here.
"""

SENSITIVE_GROUPS = "Sensitive groups include people with heart or lung disease, older adults, children and teenagers"

# advice: list of (who, [quoted sentences]); who=None means the guide gives the sentence without a group.
BAND_TEXT = {
    "Good": {
        "meaning": "Air quality is satisfactory, and air pollution poses little or no risk.",
        "advice": [(None, ["It's a great day to be active outside."])],
        "sensitive_groups": SENSITIVE_GROUPS,
    },
    "Moderate": {
        "meaning": "...there may be a risk for some people, particularly those who are unusually sensitive to air "
                   "pollution.",
        "advice": [("Unusually sensitive people", ["Consider making outdoor activities shorter and less intense."]),
                   ("Everyone else", ["It's a good day to be active outside."])],
        "sensitive_groups": SENSITIVE_GROUPS,
    },
    "Unhealthy for Sensitive Groups": {
        "meaning": "Members of sensitive groups may experience health effects. The general public is less likely to "
                   "be affected.",
        "advice": [("Sensitive groups", ["Make outdoor activities shorter and less intense.",
                                         "It's OK to be active outdoors, but take more breaks."]),
                   ("People with asthma", ["Follow your asthma action plan and keep quick relief medicine handy."]),
                   ("People with heart disease", ["Symptoms such as palpitations, shortness of breath, or unusual "
                                                  "fatigue may indicate a serious problem."])],
        "sensitive_groups": SENSITIVE_GROUPS,
    },
    "Unhealthy": {
        "meaning": "...members of sensitive groups may experience more serious health effects.",
        "advice": [("Sensitive groups", ["Avoid long or intense outdoor activities.",
                                         "Consider rescheduling or moving activities indoors."]),
                   ("Everyone else", ["Reduce long or intense activities.",
                                      "Take more breaks during outdoor activities."])],
        "sensitive_groups": SENSITIVE_GROUPS,
    },
    "Very Unhealthy": {
        "meaning": "Health alert: The risk of health effects is increased for everyone.",
        "advice": [("Sensitive groups", ["Avoid all physical activity outdoors.",
                                         "Reschedule to a time when air quality is better or move activities "
                                         "indoors."]),
                   ("Everyone else", ["Avoid long or intense activities.",
                                      "Consider rescheduling or moving activities indoors."])],
        "sensitive_groups": SENSITIVE_GROUPS,
    },
    "Hazardous": {
        "meaning": "Health warning of emergency conditions: everyone is more likely to be affected.",
        "advice": [("Everyone", ["Avoid all physical activity outdoors."]),
                   ("Sensitive groups", ["Remain indoors and keep activity levels low.",
                                         "Follow tips for keeping particle levels low indoors."])],
        "sensitive_groups": SENSITIVE_GROUPS,
    },
}

# Standard AQI colours (EPA/AirNow) and a short label, so a cell is never identified by colour alone.
BAND_STYLE = {
    "Good": {"color": "#00E400", "text": "#000000", "short": "G"},
    "Moderate": {"color": "#FFFF00", "text": "#000000", "short": "M"},
    "Unhealthy for Sensitive Groups": {"color": "#FF7E00", "text": "#000000", "short": "USG"},
    "Unhealthy": {"color": "#FF0000", "text": "#FFFFFF", "short": "U"},
    "Very Unhealthy": {"color": "#8F3F97", "text": "#FFFFFF", "short": "VU"},
    "Hazardous": {"color": "#7E0023", "text": "#FFFFFF", "short": "H"},
}

SOURCES = [
    ("AirNow: AQI Basics", "https://www.airnow.gov/aqi/aqi-basics/"),
    ("EPA: Air Quality Guide for Particle Pollution (Feb 2023)",
     "https://www.airnow.gov/sites/default/files/2023-03/air-quality-guide-for-particle-pollution_0.pdf"),
    ("EPA: PM NAAQS and AQI fact sheet (Feb 2024, effective 6 May 2024)",
     "https://www.epa.gov/system/files/documents/2024-02/pm-naaqs-air-quality-index-fact-sheet.pdf"),
]
SOURCES_NOTE = "The 2023 guide gives AQI ranges only; the µg/m³ limits come from the 2024 fact sheet."


def band_key(category):
    """alerts.py category name (any capitalisation) -> the BAND_TEXT key."""
    for k in BAND_TEXT:
        if k.lower() == str(category).lower():
            return k
    raise KeyError(f"no BAND_TEXT entry for band {category!r}")


def band_of(pm25):
    """BAND_TEXT key of the EPA band a PM2.5 value (ug/m3) falls into, using the limits in src/alerts.py."""
    from src.alerts import categorize
    return band_key(categorize(float(pm25))[0])
