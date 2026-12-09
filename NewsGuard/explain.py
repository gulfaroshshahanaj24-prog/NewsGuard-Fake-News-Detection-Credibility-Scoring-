import argparse,json,joblib
from newsguard.explain import explain_text
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--text",required=True); p.add_argument("--model",default="models/best_model.joblib"); a=p.parse_args()
    print(json.dumps(explain_text(joblib.load(a.model),a.text),indent=2))
