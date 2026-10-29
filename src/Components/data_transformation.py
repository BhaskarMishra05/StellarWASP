import os
import sys
import re
import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from imblearn.under_sampling import RandomUnderSampler

from src.exception import CustomException
from src.logger import logging
from src.utilities import save_object


@dataclass
class Data_Transformation_Config:
    metadata_prep_path: str = os.path.join('archive', 'model', 'metadata', 'metadata_preprocessor.pkl')
    eclipsing_prep_path: str = os.path.join('archive', 'model', 'eclipsing', 'eclipsing_preprocessor.pkl')
    intrinsic_prep_path: str = os.path.join('archive', 'model', 'intrinsic', 'intrinsic_preprocessor.pkl')


class Data_Transformation:
    def __init__(self):
        self.config = Data_Transformation_Config()
        self.column_rename_map = {
            'SuperWASP ID': 'wasp_id',
            'Period Length': 'period_length',
            'Period': 'period_length',
            'RA': 'ra',
            'Dec': 'dec',
            'Maximum magnitude': 'max_magnitude',
            'Max magnitude': 'max_magnitude',
            'Amplitude': 'amplitude',
            'Classification': 'classification',
            'Minimum magnitude': 'mini_magnitude',
            'Min magnitude': 'mini_magnitude',
            'Mean magnitude': 'mean_magnitude',
            'Classification count': 'classification_count',
            'Folding flag': 'folding_flag',
            'Sigma': 'sigma',
            'Chi squared': 'chi_square',
            'Chi square': 'chi_square'
        }

    def parse_ra(self, value) -> float:
        if pd.isna(value):
            return np.nan
        try:
            match = re.match(r'(\d+)h(\d+)m([\d\.]+)s', str(value).strip())
            if match:
                h, m, s = map(float, match.groups())
                return 15.0 * (h + (m / 60.0) + (s / 3600.0))
            return float(value)
        except Exception:
            return np.nan

    def parse_dec(self, value) -> float:
        if pd.isna(value):
            return np.nan
        try:
            val_str = str(value).strip()
            sign = -1.0 if val_str.startswith('-') else 1.0
            match = re.search(r'(\d+)d(\d+)m([\d\.]+)s', val_str)
            if match:
                d, m, s = map(float, match.groups())
                return sign * (d + (m / 60.0) + (s / 3600.0))
            return float(value)
        except Exception:
            return np.nan

    def run_feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        data = df.rename(columns=self.column_rename_map).copy()

        drop_cols = ['id', 'wasp_id', 'folding_flag', 'ra', 'dec', 'Period_days', 'period_length', 'source_year_folder']
        data = data.drop(columns=[c for c in drop_cols if c in data.columns])

        data['RA_deg'] = data['ra'].apply(self.parse_ra) if 'ra' in data.columns else 0.0
        data['Dec_deg'] = data['dec'].apply(self.parse_dec) if 'dec' in data.columns else 0.0

        numeric_convert_cols = [
            'period_length', 'chi_square', 'amplitude', 'sigma',
            'classification_count', 'mini_magnitude', 'max_magnitude', 'mean_magnitude'
        ]
        for col in numeric_convert_cols:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors='coerce')

        data['mean_magnitude'] = data['mean_magnitude'].fillna((data['mini_magnitude'] + data['max_magnitude']) / 2.0)
        data['sigma'] = data['sigma'].fillna(0.01)
        data['chi_square'] = data['chi_square'].fillna(1.0)
        data['classification_count'] = data['classification_count'].fillna(1.0)

        data['Period_days'] = data.get('period_length', 1.0) / 86400.0
        data['log10_Period'] = np.log10(np.clip(data['Period_days'], 1e-5, 1e5))
        data['log10_Amplitude'] = np.log10(np.clip(data.get('amplitude', 1.0), 1e-5, 1e5))
        data['log10_Chi2'] = np.log10(np.clip(data.get('chi_square', 1.0), 1e-5, 1e6))
        data['log10_Sigma'] = np.log10(np.clip(data.get('sigma', 0.01), 1e-5, 1e5))

        return data.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def get_data_transformer_object(self, feature_columns: list) -> ColumnTransformer:
        num_pipeline = Pipeline(
            steps=[
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', RobustScaler())
            ]
        )
        preprocessor = ColumnTransformer(
            transformers=[
                ('num_pipeline', num_pipeline, feature_columns)
            ]
        )
        return preprocessor

    def _execute_transformation(self, train_path: str, test_path: str, prep_save_path: str, target_map: dict, sampling_strategy='auto'):
        try:
            logging.info(f"Loading data from {train_path} and {test_path}")
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            train_df = self.run_feature_engineering(train_df)
            test_df = self.run_feature_engineering(test_df)

            target_column = 'classification'
            train_df[target_column] = train_df[target_column].replace({'EA/EB': 'EA_EB'})
            test_df[target_column] = test_df[target_column].replace({'EA/EB': 'EA_EB'})

            train_df['target'] = train_df[target_column].map(target_map)
            test_df['target'] = test_df[target_column].map(target_map)

            train_df = train_df.dropna(subset=['target']).reset_index(drop=True)
            test_df = test_df.dropna(subset=['target']).reset_index(drop=True)

            X_train_df = train_df.drop(columns=[target_column, 'target'])
            y_train = train_df['target'].astype(int).values

            X_test_df = test_df.drop(columns=[target_column, 'target'])
            y_test = test_df['target'].astype(int).values

            feature_cols = list(X_train_df.columns)
            preprocessor = self.get_data_transformer_object(feature_cols)

            X_train_transformed = preprocessor.fit_transform(X_train_df)
            X_test_transformed = preprocessor.transform(X_test_df)

            rus = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=42)
            X_train_resampled, y_train_resampled = rus.fit_resample(X_train_transformed, y_train)

            os.makedirs(os.path.dirname(prep_save_path), exist_ok=True)
            save_object(file_path=prep_save_path, obj=preprocessor)

            train_arr = np.c_[X_train_resampled, y_train_resampled]
            test_arr = np.c_[X_test_transformed, y_test]

            # Returns 3 items: (preprocessor_path, train_array, test_array)
            return prep_save_path, train_arr, test_arr

        except Exception as e:
            raise CustomException(e, sys)

    def tranformation_initiator_metadata(self, training_data: str, testing_data: str, sampling_strategy='auto'):
        target_map = {'EA_EB': 0, 'EW': 0, 'Pulsator': 1, 'Rotator': 1}
        return self._execute_transformation(
            train_path=training_data,
            test_path=testing_data,
            prep_save_path=self.config.metadata_prep_path,
            target_map=target_map,
            sampling_strategy=sampling_strategy
        )

    def tranformation_initiator_eclipsing(self, training_data: str, testing_data: str, sampling_strategy='auto'):
        target_map = {'EA_EB': 0, 'EW': 1}
        return self._execute_transformation(
            train_path=training_data,
            test_path=testing_data,
            prep_save_path=self.config.eclipsing_prep_path,
            target_map=target_map,
            sampling_strategy=sampling_strategy
        )

    def tranformation_initiator_intrinsic(self, training_data: str, testing_data: str, sampling_strategy='auto'):
        target_map = {'Pulsator': 0, 'Rotator': 1}
        return self._execute_transformation(
            train_path=training_data,
            test_path=testing_data,
            prep_save_path=self.config.intrinsic_prep_path,
            target_map=target_map,
            sampling_strategy=sampling_strategy
        )