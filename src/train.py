import config
import pandas as pd
from sklearn import linear_model
from sklearn import metrics
import model_selection
import mygrad.nn as mg
def run(fold):
    non_train = ["Unnamed: 0","class","kfold"]
    df = pd.read_csv(config.DATA_PATH)
    df_train = df[df["kfold"].astype(int)!=fold].reset_index(drop = True)
    df_valid = df[df["kfold"].astype(int)==fold].reset_index(drop = True)

    x_train = df_train.drop(non_train,axis = 1).values
    y_train = df_train["class"].values
    x_valid = df_valid.drop(non_train,axis = 1).values
    y_valid = df_valid["class"].values

    model = mg.Input(x_train.shape[1])
    model = mg.Dense(model,10)
    model = mg.Tanh(mg.Dense(model,100))
    model = mg.Logistic(mg.Dense(model,1))
    model = mg.Dense(model,1)
    model.fit(x_train,y_train,learning_rate=0.05,max_iter=10000)

    train_preds = model.predict(x_train)
    valid_preds = model.predict(x_valid)
    train_accuracy = metrics.accuracy_score(y_train,train_preds)
    valid_accuracy = metrics.accuracy_score(y_valid,valid_preds)
    print(f"Fold={fold}, Train Accuracy={train_accuracy}, Valid Accuracy={valid_accuracy}")

if __name__=="__main__":
    for i in range(1):
        run(i)