import pandas as pd
from pandas import DataFrame
from sklearn.model_selection import train_test_split
import os
import sys
import numpy as np
pd.set_option('display.max_colwidth', None)
from dataclasses import dataclass

@dataclass
class Data_Inhibition_Config:
    # ORIGINAL DATASET PATH:
    original_dataset_path: str = os.path.join('archive/super_wasp_data_archive/merged_2021_to_2025', 'final_archive.csv')

    # FILTERED FILE PATH:
    raw_file_path: str = os.path.join('archive/data', 'raw_final.csv')

    # UNSEEN VALIDATION HOLDOUT PATH:
    unseen_validation_path: str = os.path.join('archive/data', 'unseen_validation_50k.csv')

    # METADATA FILES PATHS:
    metadata_file_path: str = os.path.join('archive/data/metadata', 'metadata.csv')
    metadata_train_file_path: str = os.path.join('archive/data/metadata', 'metadata_train.csv')
    metadata_test_file_path: str = os.path.join('archive/data/metadata', 'metadata_test.csv')

    # ECLIPSING FILES PATH: 
    eclipsing_file_path: str = os.path.join('archive/data/eclipsing', 'eclipsing.csv')
    eclipsing_train_file_path: str = os.path.join('archive/data/eclipsing', 'eclipsing_train.csv')
    eclipsing_test_file_path: str = os.path.join('archive/data/eclipsing', 'eclipsing_test.csv')

    # INTRINSIC FILES PATH:
    intrinsic_file_path: str = os.path.join('archive/data/intrinsic', 'intrinsic.csv')
    intrinsic_train_file_path: str = os.path.join('archive/data/intrinsic', 'intrinsic_train.csv')
    intrinsic_test_file_path: str = os.path.join('archive/data/intrinsic', 'intrinsic_test.csv')

class Data_Inhibition:
    def __init__(self):
        self.data_inhibition_config = Data_Inhibition_Config()

    def extract_unseen_validation_set(self, df: DataFrame, sample_size: int = 50000) -> DataFrame:
        remaining_df, val_df = train_test_split(df, test_size=sample_size, random_state=42)
        
        remaining_df = remaining_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)

        os.makedirs(os.path.dirname(self.data_inhibition_config.unseen_validation_path), exist_ok=True)
        val_df.to_csv(self.data_inhibition_config.unseen_validation_path, index=False)
        
        print("=" * 57)
        print(f"UNSEEN VALIDATION SET SAVED: {len(val_df)} rows")
        print(f"PATH: {self.data_inhibition_config.unseen_validation_path}")
        print("=" * 57)

        return remaining_df

    def fixing_dataset(self, df: DataFrame) -> tuple:
        if (
            os.path.exists(self.data_inhibition_config.raw_file_path) and
            os.path.exists(self.data_inhibition_config.metadata_file_path) and
            os.path.exists(self.data_inhibition_config.metadata_train_file_path) and
            os.path.exists(self.data_inhibition_config.metadata_test_file_path) and
            os.path.exists(self.data_inhibition_config.eclipsing_file_path) and
            os.path.exists(self.data_inhibition_config.eclipsing_train_file_path) and
            os.path.exists(self.data_inhibition_config.eclipsing_test_file_path) and
            os.path.exists(self.data_inhibition_config.intrinsic_file_path) and
            os.path.exists(self.data_inhibition_config.intrinsic_train_file_path) and
            os.path.exists(self.data_inhibition_config.intrinsic_test_file_path)
        ):
            return (
                self.data_inhibition_config.raw_file_path,
                self.data_inhibition_config.metadata_file_path,
                self.data_inhibition_config.metadata_train_file_path,
                self.data_inhibition_config.metadata_test_file_path,
                self.data_inhibition_config.eclipsing_file_path,
                self.data_inhibition_config.eclipsing_train_file_path,
                self.data_inhibition_config.eclipsing_test_file_path,
                self.data_inhibition_config.intrinsic_file_path,
                self.data_inhibition_config.intrinsic_train_file_path,
                self.data_inhibition_config.intrinsic_test_file_path
            )
            
        rename_columns = ({
            'SuperWASP ID': 'wasp_id',
            'Period Length': 'period_length',
            'RA':'ra', 
            'Dec':'dec',
            'Maximum magnitude': 'max_magnitude',
            'Amplitude':'amplitude', 
            'Classification': 'classification',
            'Minimum magnitude': 'mini_magnitude', 
            'Mean magnitude': 'mean_magnitude',
            'Classification count': 'classification_count', 
            'Folding flag': 'folding_flag', 
            'Sigma': 'sigma',
            'Chi squared': 'chi_square',
            'FITS URL':'fits_url', 
            'JSON URL':'json_url', 
            'Unfolded plot URL':'unfolded_plot_url', 
            'Folded plot URL':'folded_plot_url'})
        drop_columns = ['fits_url', 'json_url', 'unfolded_plot_url', 'folded_plot_url','source_year_folder']
        
        df = df.rename(columns=rename_columns)
        df['classification'] = df['classification'].replace({'EA/EB': 'EA_EB'})
        df = df.replace([np.nan, -np.nan], np.nan)
        df = df.dropna().reset_index(drop=True)
        df['classification'] = df.pop('classification')
        
        df['classification_count'] = pd.to_numeric(df['classification_count'], errors='coerce').fillna(1)
        df = df[(df['classification_count'] >= 3) & (df['classification'] != 'Unknown')].reset_index(drop=True)

        # RAW FILE
        raw_file = df.copy()
        raw_file.insert(0, 'id', range(len(raw_file)))
        print('=' * 57)
        print(f'RAW FILE LENGTH: {len(raw_file)}')
        print('=' * 57)
        
        # METADATA FILE
        raw_file_dropped = raw_file.drop(columns=drop_columns)
        metadata_file = raw_file_dropped.copy()
        print(f'METADATA FILE LENGTH: {len(metadata_file)}')
        
        # METADATA TRAIN / TEST SPLIT
        metadata_train, metadata_test = train_test_split(metadata_file, test_size=0.25, random_state=42)
        metadata_train = metadata_train.reset_index(drop=True)
        metadata_test = metadata_test.reset_index(drop=True)
        print(f'METADATA TRAINING LENGTH: {len(metadata_train)}')
        print(f'METADATA TESTING LENGTH: {len(metadata_test)}')
        print('=' * 57)

        # ECLIPSING FILE
        eclipsing_file = metadata_file[metadata_file['classification'].isin(['EA_EB', 'EW'])].reset_index(drop=True)
        print(f'ECLIPSING FILE LENGTH: {len(eclipsing_file)}')
        
        eclipsing_train, eclipsing_test = train_test_split(eclipsing_file, test_size=0.25, random_state=42)
        eclipsing_train = eclipsing_train.reset_index(drop=True)
        eclipsing_test = eclipsing_test.reset_index(drop=True)
        print(f'ECLIPSING TRAINING LENGTH: {len(eclipsing_train)}')
        print(f'ECLIPSING TESTING LENGTH: {len(eclipsing_test)}')
        print('=' * 57)

        # INTRINSIC FILE
        intrinsic_file = metadata_file[metadata_file['classification'].isin(['Rotator', 'Pulsator'])].reset_index(drop=True)
        print(f'INTRINSIC FILE LENGTH: {len(intrinsic_file)}')
        
        intrinsic_train, intrinsic_test = train_test_split(intrinsic_file, test_size=0.25, random_state=42)
        intrinsic_train = intrinsic_train.reset_index(drop=True)
        intrinsic_test = intrinsic_test.reset_index(drop=True)
        print(f'INTRINSIC TRAINING LENGTH: {len(intrinsic_train)}')
        print(f'INTRINSIC TESTING LENGTH: {len(intrinsic_test)}')
        print('=' * 57)

        # SAVING FILES
        os.makedirs(os.path.dirname(self.data_inhibition_config.raw_file_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.data_inhibition_config.metadata_file_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.data_inhibition_config.eclipsing_file_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.data_inhibition_config.intrinsic_file_path), exist_ok=True)

        raw_file.to_csv(self.data_inhibition_config.raw_file_path, index=False)
        metadata_file.to_csv(self.data_inhibition_config.metadata_file_path, index=False)
        metadata_train.to_csv(self.data_inhibition_config.metadata_train_file_path, index=False)
        metadata_test.to_csv(self.data_inhibition_config.metadata_test_file_path, index=False)
        eclipsing_file.to_csv(self.data_inhibition_config.eclipsing_file_path, index=False)
        eclipsing_train.to_csv(self.data_inhibition_config.eclipsing_train_file_path, index=False)
        eclipsing_test.to_csv(self.data_inhibition_config.eclipsing_test_file_path, index=False)
        intrinsic_file.to_csv(self.data_inhibition_config.intrinsic_file_path, index=False)
        intrinsic_train.to_csv(self.data_inhibition_config.intrinsic_train_file_path, index=False)
        intrinsic_test.to_csv(self.data_inhibition_config.intrinsic_test_file_path, index=False)

        return (            
            self.data_inhibition_config.raw_file_path,
            self.data_inhibition_config.metadata_file_path,
            self.data_inhibition_config.metadata_train_file_path,
            self.data_inhibition_config.metadata_test_file_path,
            self.data_inhibition_config.eclipsing_file_path,
            self.data_inhibition_config.eclipsing_train_file_path,
            self.data_inhibition_config.eclipsing_test_file_path,
            self.data_inhibition_config.intrinsic_file_path,
            self.data_inhibition_config.intrinsic_train_file_path,
            self.data_inhibition_config.intrinsic_test_file_path
        )
        
if __name__ == "__main__":
    config = Data_Inhibition_Config()
    df = pd.read_csv(config.original_dataset_path)
    data_inhibitor = Data_Inhibition()
    remaining_df = data_inhibitor.extract_unseen_validation_set(df)
    data_inhibitor.fixing_dataset(remaining_df)
    print("\nPipeline execution complete!")