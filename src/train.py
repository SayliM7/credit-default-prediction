import argparse, json, os, yaml, joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from .features import build_preprocessor

def load_config(p):
    with open(p,'r') as f: return yaml.safe_load(f)

def load_data(cfg):
    df = pd.read_csv(cfg['data']['raw_path'])
    tgt = cfg['data']['target']
    # map common label strings to {0,1}
    if df[tgt].dtype == 'object':
        lab = df[tgt].astype(str).str.lower()
        df[tgt] = lab.isin(['1','bad','yes','default']).astype(int)
    return df

def main(args):
    cfg = load_config(args.config)
    os.makedirs(cfg['paths']['artifacts_dir'], exist_ok=True)
    os.makedirs('reports', exist_ok=True)

    df = load_data(cfg)
    y_raw = df[cfg['data']['target']].values
    pos = cfg['data']['positive_label']  # for UCI Statlog: positive_label should be 2 = bad/default
    y = (y_raw == pos).astype(int)       # 1 = bad/default, 0 = good
    X = df.drop(columns=[cfg['data']['target']])

    pre, _, _ = build_preprocessor(df, cfg['data']['target'],
                                   cfg['features'].get('numeric', []),
                                   cfg['features'].get('categorical', []),
                                   cfg['features'].get('drop', []))

    if cfg['training']['model_type'] == 'logistic':
        model = LogisticRegression(
            class_weight=cfg['training'].get('class_weight', None),
            C=cfg['training']['logistic']['C'],
            max_iter=cfg['training']['logistic']['max_iter']
        )
    else:
        # Lazy import so logistic runs even if xgboost isn't set up yet
        try:
            from xgboost import XGBClassifier
        except Exception as e:
            raise RuntimeError(
                "XGBoost isn't available. Either switch training.model_type to 'logistic' "
                "in configs/params.yaml or install XGBoost properly."
            ) from e

        xgb = cfg['training']['xgboost']
        model = XGBClassifier(
            n_estimators=xgb['n_estimators'],
            learning_rate=xgb['learning_rate'],
            max_depth=xgb['max_depth'],
            subsample=xgb['subsample'],
            colsample_bytree=xgb['colsample_bytree'],
            reg_lambda=xgb['reg_lambda'],
            random_state=cfg['seed'],
            eval_metric='auc'
        )


    pipe = Pipeline([('prep', pre), ('model', model)])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=cfg['training']['test_size'],
                                              stratify=y, random_state=cfg['seed'])
    pipe.fit(X_tr, y_tr)

    proba = pipe.predict_proba(X_te)[:,1]
    metrics = {
        'roc_auc': float(roc_auc_score(y_te, proba)),
        'pr_auc': float(average_precision_score(y_te, proba))
    }

    joblib.dump(pipe, cfg['paths']['model_path'])
    joblib.dump(pre, cfg['paths']['preprocessor_path'])
    with open(cfg['paths']['metrics_path'], 'w') as f: json.dump(metrics, f, indent=2)

    print('Saved:', cfg['paths']['model_path'], cfg['paths']['metrics_path'])
    print('Metrics:', metrics)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=str, default='configs/params.yaml')
    main(ap.parse_args())
