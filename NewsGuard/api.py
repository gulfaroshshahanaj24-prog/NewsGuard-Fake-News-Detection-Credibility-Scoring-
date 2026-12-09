import os,joblib
from flask import Flask,jsonify,request
from flask_cors import CORS
from newsguard.explain import explain_text
app=Flask(__name__); CORS(app); PATH=os.getenv("NEWSGUARD_MODEL","models/best_model.joblib"); model=None
def get_model():
    global model
    if model is None:
        if not os.path.exists(PATH): raise FileNotFoundError("Train model first; checkpoint is missing.")
        model=joblib.load(PATH)
    return model
@app.get("/health")
def health(): return jsonify(status="ok",model_loaded=model is not None)
@app.post("/predict")
def predict():
    if not request.is_json: return jsonify(error="Content-Type must be application/json"),400
    body=request.get_json(silent=True)
    if not isinstance(body,dict) or not isinstance(body.get("text"),str) or not body["text"].strip():
        return jsonify(error="Provide a non-empty string field named text"),400
    try:
        m=get_model(); text=body["text"].strip(); label=int(m.predict([text])[0])
        if hasattr(m,"predict_proba"): score=float(m.predict_proba([text])[0][1])
        else:
            import math
            z=float(m.decision_function([text])[0]); score=1/(1+math.exp(-max(-30,min(30,z))))
        try: top=explain_text(m,text,8)
        except Exception as e: top=[{"feature":"SHAP unavailable","impact":0.0,"note":str(e)[:120]}]
        return jsonify(label="real" if label else "fake",credibility_score=round(score*100,2),
                       model_score=round(score,4),top_features=top,
                       notice="Model estimate only; not factual verification.")
    except FileNotFoundError as e: return jsonify(error=str(e)),503
    except Exception as e: return jsonify(error="Prediction failed",detail=str(e)[:180]),500
if __name__=="__main__": app.run(host="127.0.0.1",port=5000,debug=False)
