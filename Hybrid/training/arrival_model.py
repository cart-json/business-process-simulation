import pandas as pd
from prophet import Prophet


def train_arrival_model(df_logs):
    case_start = df_logs.groupby('case:concept:name')['start_timestamp'].min()

    arrivals = case_start.dt.floor('h').value_counts().sort_index()
    #filling spots with no arrivals
    arrivals = arrivals.reindex(
        pd.date_range(arrivals.index.min(), arrivals.index.max(), freq='h'), fill_value=0
    )

    arrivals_df = pd.DataFrame({
        'ds': arrivals.index.tz_localize(None),
        'y': arrivals.values,
    })

    model = Prophet(
        growth= 'flat',
        daily_seasonality=True,
        weekly_seasonality=True,
        yearly_seasonality=False,
    )
    model.fit(arrivals_df)

    return model
