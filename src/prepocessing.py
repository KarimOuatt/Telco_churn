import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def load_and_clean_data(filepath:str):
    df = pd.read_csv(filepath)
    df.drop(columns='customerID', inplace=True)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)
    return df

def encode_data(df:pd.DataFrame):
    y = df['Churn']
    y = y.map({'Yes':1, 'No':0})
    x = df.drop(columns='Churn')
    x = pd.get_dummies(x, drop_first=True)
    return x,y

if __name__ == '__main__':
    data = load_and_clean_data(r'data/raw/telco_churn.csv')
    x,y = encode_data(data)
    x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,stratify=y)
    x_train.to_csv("data/processed/x_train.csv",index=False)
    x_test.to_csv("data/processed/x_test.csv", index=False)
    y_train.to_csv("data/processed/y_train.csv", index=False)
    y_test.to_csv("data/processed/y_test.csv", index=False)
