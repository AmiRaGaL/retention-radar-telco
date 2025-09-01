
import pandera.pandas as pa
from pandera import Column, Check
import pandas as pd

# Required columns in Kaggle Telco
REQUIRED = [
    "customerID","gender","SeniorCitizen","Partner","Dependents","tenure",
    "PhoneService","MultipleLines","InternetService","OnlineSecurity",
    "OnlineBackup","DeviceProtection","TechSupport","StreamingTV",
    "StreamingMovies","Contract","PaperlessBilling","PaymentMethod",
    "MonthlyCharges","TotalCharges","Churn"
]

def validate_contract(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    schema = pa.DataFrameSchema({
        "customerID": Column(str),
        "SeniorCitizen": Column(int, Check.isin([0,1])),
        "tenure": Column(int, Check.ge(0)),
        "MonthlyCharges": Column(float, Check.ge(0)),
        "TotalCharges": Column(float, Check.ge(0), nullable=True),
        "Churn": Column(str, Check.isin(["Yes","No"]))
    }, coerce=True, strict=False)
    return schema.validate(df)
