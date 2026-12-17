from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "service_count"]
SERVICES = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def add_features(X):
    if {"customerID", "Churn"}.intersection(X.columns):
        raise ValueError("Remove identifiers and labels before training")
    return X.assign(
        service_count=X[SERVICES].eq("Yes").sum(axis=1) + X.InternetService.ne("No"),
        new_customer=X.tenure.le(12).astype(int),
    )


def make_pipeline(classifier):
    numbers = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categories = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                           ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    transform = ColumnTransformer([("numeric", numbers, NUMERIC)], remainder=categories)
    return Pipeline([("features", FunctionTransformer(add_features, validate=False)),
                     ("preprocessor", transform), ("classifier", classifier)])
