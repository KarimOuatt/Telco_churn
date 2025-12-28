import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def load_data():
    files = ['x_train', 'x_test', 'y_train', 'y_test']
    files_list = []
    for filename in files:
        df_filename = pd.read_csv(f'data/processed/{filename}.csv')
        files_list.append(df_filename)
    return tuple(files_list)


def train_model(x_train, y_train):
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train.values.ravel())
    return model


def evaluate_model(model, x_test, y_test):
    y_pred = model.predict(x_test)
    print("---RÉSULTATS---\n",f"Accuracy: {accuracy_score(y_test,y_pred): .4f}\n")
    print("RAPPORT DE CLASSIFICATION:\n", classification_report(y_test, y_pred))


def save_model(model):
    joblib.dump(model, 'models/churn_model.pkl')
    print("Modèle sauvegardé dans : models/churn_model.pkl")


if __name__ == "__main__":
    print("Chargement des données ...")
    x_train, x_test, y_train, y_test = load_data()

    print("Entraînement du modèle ...")
    randForClassModel = train_model(x_train=x_train, y_train=y_train)

    print("Evaluation du modèle ...")
    evaluate_model(randForClassModel, x_test=x_test, y_test=y_test)

    print("Sauvegarde du modèle ...")
    save_model(randForClassModel)