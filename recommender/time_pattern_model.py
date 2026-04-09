import pandas as pd
import datetime
import os

LOG_PATH = os.path.join("..", "logs", "listening_history.csv")


def get_time_period():

    hour = datetime.datetime.now().hour

    if 5 <= hour < 11:
        return "morning"
    elif 11 <= hour < 16:
        return "afternoon"
    elif 16 <= hour < 21:
        return "evening"
    else:
        return "night"


def get_time_cluster():

    if not os.path.exists(LOG_PATH) or os.path.getsize(LOG_PATH) == 0:
        return None

    data = pd.read_csv(LOG_PATH)

    if len(data) == 0:
        return None

    data["timestamp"] = pd.to_datetime(data["timestamp"])
    data["hour"] = data["timestamp"].dt.hour

    def map_period(h):
        if 5 <= h < 11:
            return "morning"
        elif 11 <= h < 16:
            return "afternoon"
        elif 16 <= h < 21:
            return "evening"
        else:
            return "night"

    data["time_period"] = data["hour"].apply(map_period)

    current = get_time_period()

    period_data = data[data["time_period"] == current]

    if len(period_data) == 0:
        return None

    return period_data["cluster"].mode()[0]