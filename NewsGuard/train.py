import argparse,json
from pathlib import Path
import joblib,pandas as pd
from sklearn.model_selection import StratifiedKFold,cross_validate,GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from newsguard.pipeline import make_pipeline

def models():
    d={"logistic_regression":LogisticRegression(max_iter=1200,class_weight="balanced"),
       "linear_svm":LinearSVC(class_weight="balanced"),
       "multinomial_nb":MultinomialNB(),
       "random_forest":RandomForestClassifier(n_estimators=120,class_weight="balanced",n_jobs=-1,random_state=42)}
    try:
        from xgboost import XGBClassifier
        d["xgboost"]=XGBClassifier(n_estimators=120,max_depth=5,learning_rate=.08,eval_metric="logloss",n_jobs=4,random_state=42)
    except Exception as e: print("XGBoost skipped:",e)
    return d

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data-dir",default="data"); p.add_argument("--cv",type=int,default=5); p.add_argument("--jobs",type=int,default=1); a=p.parse_args()
    d=Path(a.data_dir); tr=pd.read_csv(d/"train.csv"); va=pd.read_csv(d/"val.csv")
    X=tr.text.astype(str).tolist(); y=tr.label.astype(int).to_numpy()
    Xv=va.text.astype(str).tolist(); yv=va.label.astype(int).to_numpy()
    cv=StratifiedKFold(n_splits=a.cv,shuffle=True,random_state=42)
    scoring={"precision":"precision","recall":"recall","f1":"f1","roc_auc":"roc_auc"}; results=[]
    for name,clf in models().items():
        print("CV:",name)
        try:
            s=cross_validate(make_pipeline(clf),X,y,cv=cv,scoring=scoring,n_jobs=a.jobs,error_score="raise")
            results.append({"model":name,**{k+"_mean":float(s["test_"+k].mean()) for k in scoring}})
        except Exception as e: print("Model skipped after fit error:",name,e)
    if not results: raise RuntimeError("No model completed successfully.")
    results.sort(key=lambda r:r["f1_mean"],reverse=True)
    Path("reports").mkdir(exist_ok=True); pd.DataFrame(results).to_csv("reports/model_comparison.csv",index=False)
    name=results[0]["model"]; clf=models()[name]; grid={}
    if name in ("logistic_regression","linear_svm"): grid={"classifier__C":[.1,1,3]}
    elif name=="multinomial_nb": grid={"classifier__alpha":[.1,.5,1.]}
    elif name=="random_forest": grid={"classifier__max_depth":[None,20],"classifier__min_samples_leaf":[1,2]}
    else: grid={"classifier__max_depth":[3,5],"classifier__learning_rate":[.05,.1]}
    search=GridSearchCV(make_pipeline(clf),grid,cv=cv,scoring="f1",n_jobs=a.jobs,refit=True).fit(X,y)
    val_acc=float(search.best_estimator_.score(Xv,yv))
    Path("models").mkdir(exist_ok=True); joblib.dump(search.best_estimator_,"models/best_model.joblib")
    summary={"best_model":name,"best_params":search.best_params_,"cv_best_f1":float(search.best_score_),"validation_accuracy":val_acc}
    Path("reports/training_summary.json").write_text(json.dumps(summary,indent=2))
    try:
        import mlflow
        with mlflow.start_run():
            mlflow.log_param("best_model",name); mlflow.log_metric("cv_best_f1",float(search.best_score_))
            mlflow.log_metric("validation_accuracy",val_acc); mlflow.log_artifact("reports/model_comparison.csv")
    except Exception as e: print("MLflow logging skipped:",e)
    print(summary)
if __name__=="__main__": main()
