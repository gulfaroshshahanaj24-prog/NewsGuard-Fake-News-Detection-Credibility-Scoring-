import joblib,gradio as gr
from newsguard.explain import explain_text
def predict(text):
    if not text or not text.strip(): return "Enter article text",""
    m=joblib.load("models/best_model.joblib"); y=int(m.predict([text])[0])
    if hasattr(m,"predict_proba"): score=float(m.predict_proba([text])[0][1])
    else:
        import math
        z=float(m.decision_function([text])[0]); score=1/(1+math.exp(-max(-30,min(30,z))))
    try: features="\\n".join(f"{x['feature']}: {x['impact']:+.4f}" for x in explain_text(m,text))
    except Exception: features="SHAP explanation unavailable for this model."
    return f"Model label: {'REAL' if y else 'FAKE'} | real-class score: {score*100:.1f}/100",features
demo=gr.Interface(predict,gr.Textbox(lines=12,label="News article"),[gr.Textbox(label="Prediction"),gr.Textbox(label="SHAP features")],
    title="NewsGuard",description="Educational estimate only. Verify claims independently.")
if __name__=="__main__": demo.launch()
