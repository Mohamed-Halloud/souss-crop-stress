"""Alert rules: levels, plain-language messages, and the limit on how often an alert is sent."""
import pandas as pd

# Risk = calibrated chance of stress in the next 3 weeks (see StressService._calibrate).
ORANGE_FROM = 0.30
RED_FROM = 0.60
LEVELS = ("green", "orange", "red")
RANK = {level: i for i, level in enumerate(LEVELS)}
LEVEL_TEXT = {"green": "Low risk", "orange": "Watch", "red": "High risk"}

REMINDER_WEEKS = 8     # a parcel that stays at the same level is mentioned again after 8 weeks
CALM_WEEKS = 3         # after 3 green weeks in a row, the next warning counts as a new one


def level_of(risk):
    return "red" if risk >= RED_FROM else "orange" if risk >= ORANGE_FROM else "green"


def in_ten(risk):
    """0.62 -> 'about 6 in 10'."""
    if risk >= 0.95:
        return "more than 9 in 10"
    if risk < 0.05:
        return "fewer than 1 in 10"
    return f"about {max(1, round(risk * 10))} in 10"


def describe(risk, stressed_now):
    """Headline and explanation shown to a farmer for one parcel and week."""
    level = level_of(risk)
    if stressed_now:
        head = {"red": "Already dry, and likely to stay dry",
                "orange": "Dry now, may recover",
                "green": "Dry now, recovery expected"}[level]
        text = f"In {in_ten(risk)} similar cases, the parcel was still under stress within the next 3 weeks."
    else:
        head = {"red": "Stress is likely within 3 weeks",
                "orange": "Stress is possible within 3 weeks",
                "green": "No stress expected"}[level]
        text = f"In {in_ten(risk)} similar cases, stress appeared within the next 3 weeks."
    return {"level": level, "level_text": LEVEL_TEXT[level], "headline": head, "explanation": text}


def confidence(level, model_risks):
    """How far the models agree on the level of the chosen model. model_risks: {name: risk}."""
    total = len(model_risks)
    same = sum(level_of(r) == level for r in model_risks.values())
    if total < 2:
        return {"confidence": "unknown", "confidence_text": "Only one model is available, so it cannot be cross-checked."}
    share = same / total
    if share >= 0.8:
        name, advice = "high", "The models agree."
    elif share >= 0.6:
        name, advice = "medium", "Check the parcel before you act."
    else:
        name, advice = "low", "The models disagree. Go and look at the parcel."
    return {"confidence": name, "confidence_text": f"{same} of {total} models give this level. {advice}"}


def limit_alerts(history):
    """Decide which weekly warnings are really sent for ONE parcel.

    history: rows sorted by date with columns date and level. Returns it with two more columns:
      sent    True when a message goes out
      reason  'new', 'worse' or 'reminder' for the messages sent, '' otherwise

    Rules: a message goes out when the level rises above the last one sent. The same or a lower level
    is only repeated after REMINDER_WEEKS. CALM_WEEKS green weeks in a row close the episode.
    """
    last_rank, last_date, calm = 0, None, 0
    sent, reason = [], []
    for date, level in zip(history["date"], history["level"]):
        rank, why = RANK[level], ""
        if rank == 0:
            calm += 1
            if calm >= CALM_WEEKS:
                last_rank, last_date = 0, None
        else:
            calm = 0
            if rank > last_rank:
                why = "new" if last_rank == 0 else "worse"
            elif date - last_date >= pd.Timedelta(weeks=REMINDER_WEEKS):
                why = "reminder"
            if why:
                last_rank, last_date = rank, date
        sent.append(bool(why))
        reason.append(why)
    return history.assign(sent=sent, reason=reason)
