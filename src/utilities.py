'''from sqlalchemy import create_engine'''
import pandas as pd
'''import yaml'''
import sys
import os
from src.exception import CustomException
from src.logger import logging
import pickle
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, classification_report
import numpy as np

'''def create_engine_function():
    try:
        logging.info("Creating database engine...")
        yaml_path = '.\\Confidantial\\database_config.yaml'
        logging.info(f"Loading database configuration from yaml file")
        with open(yaml_path,'r') as file_object:
            yaml_configuration = yaml.safe_load(file_object)
        configuration_database = yaml_configuration['database']
        logging.info(f"Database configuration loaded successfully")
        db_url = f"mysql+mysqlconnector://{configuration_database['username']}:{configuration_database['password']}@{configuration_database['host']}:{configuration_database['port']}/{configuration_database['connection_name']}"
        engine = create_engine(db_url)
        logging.info("Database engine created successfully.")
        return engine
    except Exception as e:
        logging.error(f"Error creating database engine: {str(e)}")
        raise CustomException(e, sys)
    '''


def save_object(file_path: str, obj) -> None:
    dir_path = os.path.dirname(file_path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)
        
    with open(file_path, "wb") as file_obj:
        pickle.dump(obj, file_obj)

def load_object(file_path: str):
    with open(file_path, "rb") as file_obj:
        return pickle.load(file_obj)
    
    

def evaluate_model_metrics(model, X_train, y_train, X_test, y_test, stage_name: str = "MODEL"):
    """Computes comprehensive evaluation metrics for train and test partitions."""
    
    # Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Probabilities if available
    has_proba = hasattr(model, "predict_proba")
    y_train_proba = model.predict_proba(X_train) if has_proba else None
    y_test_proba = model.predict_proba(X_test) if has_proba else None
    
    # Accuracy
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    
    # Precision, Recall, F1 (Weighted & Macro)
    train_prec, train_rec, train_f1, _ = precision_recall_fscore_support(y_train, y_train_pred, average='weighted', zero_division=0)
    test_prec, test_rec, test_f1, _ = precision_recall_fscore_support(y_test, y_test_pred, average='weighted', zero_division=0)
    
    # ROC-AUC handling
    train_auc, test_auc = None, None
    if has_proba:
        try:
            if y_train_proba.shape[1] == 2:
                train_auc = roc_auc_score(y_train, y_train_proba[:, 1])
                test_auc = roc_auc_score(y_test, y_test_proba[:, 1])
            else:
                train_auc = roc_auc_score(y_train, y_train_proba, multi_class='ovr', average='weighted')
                test_auc = roc_auc_score(y_test, y_test_proba, multi_class='ovr', average='weighted')
        except Exception:
            pass

    print("=" * 65)
    print(f"METRICS EVALUATION: {stage_name}")
    print("=" * 65)
    print(f"Train Accuracy      : {train_acc * 100:.2f}% | Test Accuracy      : {test_acc * 100:.2f}%")
    print(f"Train Precision     : {train_prec:.4f}    | Test Precision     : {test_prec:.4f}")
    print(f"Train Recall        : {train_rec:.4f}     | Test Recall        : {test_rec:.4f}")
    print(f"Train F1-Score      : {train_f1:.4f}      | Test F1-Score      : {test_f1:.4f}")
    if train_auc is not None:
        print(f"Train ROC-AUC       : {train_auc:.4f}     | Test ROC-AUC       : {test_auc:.4f}")
    print("-" * 65)
    print("Classification Report (Test Partition):")
    print(classification_report(y_test, y_test_pred, digits=4, zero_division=0))
    print("=" * 65)

    metrics_dict = {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "train_precision": train_prec,
        "test_precision": test_prec,
        "train_recall": train_rec,
        "test_recall": test_rec,
        "train_f1": train_f1,
        "test_f1": test_f1,
        "train_roc_auc": train_auc,
        "test_roc_auc": test_auc
    }
    return metrics_dict