import argparse, json, os, yaml, joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve, auc

def load_config(p):
    with open(p,'r') as f: return yaml.safe_load(f)

def load_data(cfg):
    df = pd.read_csv(cfg['data']['raw_path'])
    tgt = cfg['data']['target']
    if df[tgt].dtype == 'object':
        lab = df[tgt].astype(str).str.lower()
        df[tgt] = lab.isin(['1','bad','yes','default']).astype(int)
    return df

def recall_at_precision(y_true, y_proba, precision_target=0.90):
    p, r, thr = precision_recall_curve(y_true, y_proba)
    idx = np.where(p >= precision_target)[0]
    if len(idx)==0:
        return 0.0, 1.0
    i = idx[-1]
    return float(r[i]), float(thr[i-1]) if i>0 else float(thr[i])

def main(args):
    cfg = load_config(args.config)
    df = load_data(cfg)
    y_raw = df[cfg['data']['target']].values
    pos = cfg['data']['positive_label']
    y = (y_raw == pos).astype(int)  # 1 for positive (default/bad), 0 otherwise
    X = df.drop(columns=[cfg['data']['target']])


    pipe = joblib.load(cfg['paths']['model_path'])
    proba = pipe.predict_proba(X)[:,1]

    fpr, tpr, _ = roc_curve(y, proba)
    roc_auc = auc(fpr, tpr)
    prec, rec, thr = precision_recall_curve(y, proba)
    pr_auc = auc(rec, prec)

    target_p = cfg['evaluation']['precision_threshold']
    r_at_p, thr_at_p = recall_at_precision(y, proba, target_p)

    metrics = {
        'roc_auc': float(roc_auc),
        'pr_auc': float(pr_auc),
        f'recall_at_precision_{int(target_p*100)}': float(r_at_p),
        'threshold_at_target_precision': float(thr_at_p)
    }
    os.makedirs('reports', exist_ok=True)
    with open(cfg['paths']['metrics_path'], 'w') as f: json.dump(metrics, f, indent=2)

    if cfg['evaluation']['plots']:
        import matplotlib
        matplotlib.use("Agg")  # render plots without opening a window
        plt.figure()
        plt.plot(fpr, tpr, label=f'ROC AUC={roc_auc:.3f}')
        plt.plot([0,1],[0,1],'--')
        plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title('ROC Curve'); plt.legend()
        plt.savefig('reports/roc_curve.png', dpi=160); plt.close()

        plt.figure()
        plt.plot(rec, prec, label=f'PR AUC={pr_auc:.3f}')
        plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title('PR Curve'); plt.legend()
        plt.savefig('reports/pr_curve.png', dpi=160); plt.close()

    print('Wrote reports/metrics.json and plots.')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', type=str, default='configs/params.yaml')
    main(ap.parse_args())
