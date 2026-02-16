import pandas as pd
from sklearn import model_selection
if __name__=="__main__":
    df = pd.read_csv("../input/mnist.csv")
    df = df.sample(frac=0.1).reset_index(drop = True)
    df["kfold"] = -1
    sk = model_selection.StratifiedKFold(n_splits=5)
    for fold, (v_,k_) in enumerate(sk.split(X=df,y = df["class"].values)):
        df.loc[k_,"kfold"] = fold
    print(df)
    df.to_csv("../input/mnist_train_folds.csv",index = False)