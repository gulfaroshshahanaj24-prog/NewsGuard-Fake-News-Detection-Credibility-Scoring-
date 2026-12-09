import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

def label(v):
    s=str(v).strip().lower()
    if s in {"real","true","1","1.0"}: return 1
    if s in {"fake","false","0","0.0"}: return 0
    raise ValueError(f"Map label {v!r} to real/fake or 1/0 before training.")

def main():
    p=argparse.ArgumentParser(); p.add_argument("--input",default="data/news.csv")
    p.add_argument("--text-column",default="text"); p.add_argument("--label-column",default="label"); a=p.parse_args()
    df=pd.read_csv(a.input)[[a.text_column,a.label_column]].dropna(); df.columns=["text","label"]
    df.text=df.text.astype(str).str.strip(); df=df[df.text.str.len()>0].drop_duplicates("text")
    df.label=df.label.map(label)
    train,tmp=train_test_split(df,test_size=.2,random_state=42,stratify=df.label)
    val,test=train_test_split(tmp,test_size=.5,random_state=42,stratify=tmp.label)
    Path("data").mkdir(exist_ok=True)
    for n,x in [("train",train),("val",val),("test",test)]:
        x.to_csv(f"data/{n}.csv",index=False); print(n,len(x),x.label.value_counts().to_dict())
if __name__=="__main__": main()
