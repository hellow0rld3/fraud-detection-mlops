"""Send a few production transactions to the lambda running locally in Docker."""

import base64
import json
import urllib.request

import pandas as pd

from fraud_detection.data import SPLITS, filter_period, load_raw
from fraud_detection.features import TARGET

URL = "http://127.0.0.1:9000/2015-03-31/functions/function/invocations"

production = filter_period(load_raw(), *SPLITS["production"])
sample = pd.concat([production[production[TARGET] == 1].head(3), production[production[TARGET] == 0].head(3)])
transactions = json.loads(sample.drop(columns=TARGET).to_json(orient="records", date_format="iso"))

event = {"Records": [{"kinesis": {"data": base64.b64encode(json.dumps(t).encode()).decode()}} for t in transactions]}
request = urllib.request.Request(URL, data=json.dumps(event).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(request) as response:
    result = json.load(response)

for prediction, actual in zip(result["predictions"], sample[TARGET]):
    print(f"{prediction['trans_num']}  score {prediction['fraud_score']:.3f}  "
          f"{'FLAGGED' if prediction['flagged'] else 'ok':<7}  actual: {'fraud' if actual else 'legit'}")