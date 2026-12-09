import argparse,json
from pathlib import Path
import joblib,pandas as pd
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,roc_auc_score

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data-dir",default="data"); p.add_argument("--model",default="models/best_model.joblib"); a=p.parse_args()
    d=pd.read_csv(Path(a.data_dir)/"test.csv"); m=joblib.load(a.model); x=d.text.astype(str).tolist(); y=d.label.astype(int).to_numpy()
    pred=m.predict(x); prob=m.predict_proba(x)[:,1] if hasattr(m,"predict_proba") else None
    r={"accuracy":float(accuracy_score(y,pred)),"classification_report":classification_report(y,pred,target_names=["fake","real"],output_dict=True,zero_division=0),
       "confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist(),
       "roc_auc":float(roc_auc_score(y,prob)) if prob is not None and len(set(y))==2 else None}
    print(json.dumps(r,indent=2)); Path("reports").mkdir(exist_ok=True); Path("reports/test_metrics.json").write_text(json.dumps(r,indent=2))
if __name__=="__main__": main()
