from sqlalchemy import create_engine
import pandas as pd
import yaml
import sys
import os
from src.exception import CustomException
from src.logger import logging


def create_engine_function():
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