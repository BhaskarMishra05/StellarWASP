import pandas as pd
import os
import sys
from src.utilities import create_engine_function
from src.logger import logging
from src.exception import CustomException

logging.info("Starting data loading process...")
def dataset_loader_to_database(df, engine, table_name):
    try: 
        df.to_sql(name=table_name, con=engine, if_exists='replace', index=False, chunksize=5000)
        logging.info(f"Data loaded to database table: {table_name}")
    except Exception as e:
        logging.error(f"Error loading data to database table: {table_name}. Error: {str(e)}")
        raise CustomException(e, sys)
if __name__ == '__main__':
    logging.info("Starting data loading process...")
    engine = create_engine_function()
    for file in os.listdir('.\\Artifacts'):
        if file.endswith('.csv'):
            logging.info(f"Processing file: {file}")
            df = pd.read_csv(os.path.join('.\\Artifacts', file))
            df = df[~df.isin([float('inf'), float('-inf')]).any(axis=1)]
            dataset_loader_to_database(df, engine, table_name = 'stellerwasp_dataset')
    logging.info("Data loading process completed.")