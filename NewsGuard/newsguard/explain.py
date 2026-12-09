def explain_text(model,text,top_n=10):
    import shap
    clf=model.named_steps["classifier"]
    if clf.__class__.__name__ not in {"RandomForestClassifier","XGBClassifier"}:
        raise ValueError("TreeExplainer is configured for Random Forest/XGBoost models.")
    transformed=model.named_steps["features"].transform([text])
    vals=shap.TreeExplainer(clf).shap_values(transformed)
    if isinstance(vals,list): row=vals[-1][0]
    else:
        row=vals[0]
        if getattr(row,"ndim",1)==2: row=row[:,-1] if row.shape[-1]>1 else row[:,0]
    names=model.named_steps["features"].get_feature_names_out()
    ids=sorted(range(min(len(names),len(row))),key=lambda i:abs(float(row[i])),reverse=True)[:top_n]
    return [{"feature":str(names[i]),"impact":float(row[i])} for i in ids]
