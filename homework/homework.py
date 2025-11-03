# flake8: noqa: E501
"""
Modelo de clasificación para predicción de default de clientes.
"""

import gzip
import json
import os
import pickle
import zipfile

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder


def load_data():
    """Carga los datasets de entrenamiento y prueba."""
    
    train_zip = "files/input/train_data.csv.zip"
    test_zip = "files/input/test_data.csv.zip"
    
    # Extraer y leer train_data
    with zipfile.ZipFile(train_zip, "r") as zip_ref:
        # Obtener el nombre del archivo dentro del zip
        csv_filename = zip_ref.namelist()[0]
        # Extraer a files/input/
        zip_ref.extract(csv_filename, "files/input/")
        train_data = pd.read_csv(f"files/input/{csv_filename}")
    
    # Extraer y leer test_data
    with zipfile.ZipFile(test_zip, "r") as zip_ref:
        # Obtener el nombre del archivo dentro del zip
        csv_filename = zip_ref.namelist()[0]
        # Extraer a files/input/
        zip_ref.extract(csv_filename, "files/input/")
        test_data = pd.read_csv(f"files/input/{csv_filename}")
    
    return train_data, test_data


def clean_data(df):
    """
    Paso 1: Limpieza de datos.
    - Renombra la columna "default payment next month" a "default"
    - Remueve la columna "ID"
    - Elimina registros con información no disponible
    - Agrupa valores de EDUCATION > 4 en "others" (4)
    - Maneja valores atípicos en las variables PAY_X
    """
    
    # Renombrar columna
    df = df.rename(columns={"default payment next month": "default"})
    
    # Remover columna ID
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])
    
    # Eliminar registros con valores N/A (0 en EDUCATION y MARRIAGE)
    df = df[df["EDUCATION"] != 0]
    df = df[df["MARRIAGE"] != 0]
    
    # Agrupar valores de EDUCATION > 4 en categoría "others" (4)
    df["EDUCATION"] = df["EDUCATION"].apply(lambda x: 4 if x > 4 else x)
    
    # Manejar valores atípicos en variables PAY_X (-2, -1, 0 pueden considerarse pagos al día)
    pay_columns = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    for col in pay_columns:
        # Convertir valores negativos a 0 (indicando pago al día)
        df[col] = df[col].apply(lambda x: 0 if x <= 0 else x)
    
    return df


def split_features_target(df):
    """
    Paso 2: Divide el dataset en X (features) y y (target).
    """
    X = df.drop(columns=["default"])
    y = df["default"]
    
    return X, y


def create_pipeline():
    """
    Paso 3: Crea el pipeline de clasificación.
    - OneHotEncoder para variables categóricas
    - MinMaxScaler para escalar variables al intervalo [0, 1]
    - SelectKBest para seleccionar las K mejores características
    - LogisticRegression como modelo
    """
    
    # Identificar columnas categóricas y numéricas (SOLO LAS ORIGINALES)
    categorical_features = ["SEX", "EDUCATION", "MARRIAGE"]
    numeric_features = [
        "LIMIT_BAL", "AGE",
        "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
    ]
    
    # Crear transformadores
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown='ignore'), categorical_features),
            ("num", MinMaxScaler(), numeric_features)
        ]
    )
    
    # Crear pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("feature_selection", SelectKBest(score_func=f_classif)),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42))
    ])
    
    return pipeline


def train_model(X_train, y_train):
    """
    Paso 4: Optimiza hiperparámetros usando GridSearchCV con validación cruzada.
    Primero optimizamos para precision, luego verificamos que se cumplan todas las métricas.
    """
    
    pipeline = create_pipeline()
    
    # Grid search enfocado en precision
    param_grid = {
        "feature_selection__k": [10, 12, 14, 16, 18],
        "classifier__C": [0.5, 1, 2, 3, 4, 5],
        "classifier__penalty": ["l2"],
        "classifier__solver": ["liblinear", "lbfgs"],
        "classifier__class_weight": [None, 'balanced', {0: 1, 1: 2}]
    }
    
    # Usar StratifiedKFold para mantener la distribución de clases
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # Primero: GridSearchCV con precision como métrica principal
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring="precision",  # Enfocado en mejorar precision
        n_jobs=-1,
        verbose=1,
        refit=True,
        return_train_score=True
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"Mejores parámetros (precision): {grid_search.best_params_}")
    print(f"Mejor precision (CV): {grid_search.best_score_:.4f}")
    
    # Verificar si cumple con todas las métricas
    y_pred_train = grid_search.predict(X_train)
    train_balanced_acc = balanced_accuracy_score(y_train, y_pred_train)
    train_precision = precision_score(y_train, y_pred_train, zero_division=0)
    train_recall = recall_score(y_train, y_pred_train, zero_division=0)
    train_f1 = f1_score(y_train, y_pred_train, zero_division=0)
    
    print(f"Balanced accuracy en train: {train_balanced_acc:.4f}")
    print(f"Precision en train: {train_precision:.4f}")
    print(f"Recall en train: {train_recall:.4f}")
    print(f"F1-Score en train: {train_f1:.4f}")
    
    # Si no cumple con balanced_accuracy, intentar con balanced_accuracy
    if train_balanced_acc < 0.639 or train_precision < 0.693:
        print("=== No se cumplen los umbrales, intentando con balanced_accuracy ===")
        
        grid_search_balanced = GridSearchCV(
            pipeline,
            param_grid,
            cv=cv,
            scoring="balanced_accuracy",
            n_jobs=-1,
            verbose=1,
            refit=True,
            return_train_score=True
        )
        
        grid_search_balanced.fit(X_train, y_train)
        
        print(f"Mejores parámetros (balanced_accuracy): {grid_search_balanced.best_params_}")
        print(f"Mejor balanced_accuracy (CV): {grid_search_balanced.best_score_:.4f}")
        
        # Verificar métricas del segundo modelo
        y_pred_train_balanced = grid_search_balanced.predict(X_train)
        train_balanced_acc_balanced = balanced_accuracy_score(y_train, y_pred_train_balanced)
        train_precision_balanced = precision_score(y_train, y_pred_train_balanced, zero_division=0)
        
        # Elegir el mejor modelo basado en qué tan cerca está de cumplir todos los requisitos
        score_current = min(train_precision - 0.693, 0) + min(train_balanced_acc - 0.639, 0)
        score_balanced = min(train_precision_balanced - 0.693, 0) + min(train_balanced_acc_balanced - 0.639, 0)
        
        if score_balanced > score_current:
            print("=== Usando modelo optimizado para balanced_accuracy ===")
            return grid_search_balanced
        else:
            print("=== Usando modelo optimizado para precision ===")
            return grid_search
    
    return grid_search


def save_model(model, filename):
    """
    Paso 5: Guarda el modelo comprimido con gzip.
    """
    
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    with gzip.open(filename, "wb") as file:
        pickle.dump(model, file)
    
    print(f"Modelo guardado en: {filename}")


def calculate_metrics(model, X, y, dataset_name):
    """
    Paso 6: Calcula métricas de precisión.
    """
    
    y_pred = model.predict(X)
    
    metrics = {
        "type": "metrics",
        "dataset": dataset_name,
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, y_pred)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y, y_pred, zero_division=0))
    }
    
    return metrics


def calculate_confusion_matrix(model, X, y, dataset_name):
    """
    Paso 7: Calcula la matriz de confusión.
    """
    
    y_pred = model.predict(X)
    cm = confusion_matrix(y, y_pred)
    
    cm_dict = {
        "type": "cm_matrix",
        "dataset": dataset_name,
        "true_0": {
            "predicted_0": int(cm[0, 0]),
            "predicted_1": int(cm[0, 1])
        },
        "true_1": {
            "predicted_0": int(cm[1, 0]),
            "predicted_1": int(cm[1, 1])
        }
    }
    
    return cm_dict


def save_metrics(metrics_list, filename):
    """
    Guarda las métricas en formato JSON (una por línea).
    """
    
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    with open(filename, "w", encoding="utf-8") as file:
        for metrics in metrics_list:
            file.write(json.dumps(metrics) + "\n")
    
    print(f"Métricas guardadas en: {filename}")


def main():
    """Función principal que ejecuta todo el proceso."""
    
    print("=== Cargando datos ===")
    train_data, test_data = load_data()
    
    print("=== Limpiando datos ===")
    train_clean = clean_data(train_data)
    test_clean = clean_data(test_data)
    
    print(f"Train shape: {train_clean.shape}")
    print(f"Test shape: {test_clean.shape}")
    
    print("=== Dividiendo features y target ===")
    X_train, y_train = split_features_target(train_clean)
    X_test, y_test = split_features_target(test_clean)
    
    print("=== Entrenando modelo ===")
    model = train_model(X_train, y_train)
    
    print("=== Guardando modelo ===")
    save_model(model, "files/models/model.pkl.gz")
    
    print("=== Calculando métricas ===")
    train_metrics = calculate_metrics(model, X_train, y_train, "train")
    test_metrics = calculate_metrics(model, X_test, y_test, "test")
    
    train_cm = calculate_confusion_matrix(model, X_train, y_train, "train")
    test_cm = calculate_confusion_matrix(model, X_test, y_test, "test")
    
    print("\nMétricas Train:")
    print(f"  Precision: {train_metrics['precision']:.3f}")
    print(f"  Balanced Accuracy: {train_metrics['balanced_accuracy']:.3f}")
    print(f"  Recall: {train_metrics['recall']:.3f}")
    print(f"  F1-Score: {train_metrics['f1_score']:.3f}")
    
    print("\nMétricas Test:")
    print(f"  Precision: {test_metrics['precision']:.3f}")
    print(f"  Balanced Accuracy: {test_metrics['balanced_accuracy']:.3f}")
    print(f"  Recall: {test_metrics['recall']:.3f}")
    print(f"  F1-Score: {test_metrics['f1_score']:.3f}")
    
    print("=== Guardando métricas ===")
    all_metrics = [train_metrics, test_metrics, train_cm, test_cm]
    save_metrics(all_metrics, "files/output/metrics.json")
    
    print("\n=== Proceso completado ===")


if __name__ == "__main__":
    main()