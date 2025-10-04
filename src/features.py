import pandas as pd
from typing import Tuple, List, Optional
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

def build_preprocessor(df: pd.DataFrame,
                       target: str,
                       numeric: Optional[List[str]] = None,
                       categorical: Optional[List[str]] = None,
                       drop: Optional[List[str]] = None) -> Tuple[Pipeline, List[str], List[str]]:
    drop = drop or []
    feat_cols = [c for c in df.columns if c not in drop + [target]]
    if not numeric:
        numeric = [c for c in feat_cols if pd.api.types.is_numeric_dtype(df[c])]
    if not categorical:
        categorical = [c for c in feat_cols if c not in numeric]
    num_pipe = Pipeline([('scaler', StandardScaler(with_mean=False))])
    cat_pipe = Pipeline([('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    pre = ColumnTransformer([('num', num_pipe, numeric),
                             ('cat', cat_pipe, categorical)])
    return pre, numeric, categorical
