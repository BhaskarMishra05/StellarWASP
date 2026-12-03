
import pandas as pd
import numpy as np
import os
import joblib
import sys
import re

from src.exception import CustomException
from src.logger import logging
from src.utilities import save_object, load_object
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, TargetEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from dataclasses import dataclass


@dataclass
class Data_Transformation_Config:
    metadata_preprocessing_file_path: str = os.path.join(
        "archive", "model", "metadata", "metadata_preprocessed.pkl"
    )
    eclipsing_preprocessing_file_path: str = os.path.join(
        "archive", "model", "eclipsing", "eclipsing_preporcessed.pkl"
    )
    intrinsic_preprocessing_file_path: str = os.path.join(
        "archive", "model", "intrinsic", "intrinsic_preprocessed.pkl"
    )


def _period_to_seconds(val):
    if pd.isna(val):
        return np.nan

    if isinstance(val, (int, float, np.number)):
        return float(val)

    s = str(val).strip()

    h = float(re.search(r'(\d+(?:\.\d+)?)h', s).group(1)) if 'h' in s else 0.0
    m = float(re.search(r'(\d+(?:\.\d+)?)m', s).group(1)) if 'm' in s else 0.0
    sec = float(re.search(r'(\d+(?:\.\d+)?)s', s).group(1)) if 's' in s else 0.0

    return h * 3600.0 + m * 60.0 + sec


def parse_galactic_coordinates(ra, dec):
    if pd.isna(ra) or pd.isna(dec):
        return np.nan, np.nan

    ra_values = re.findall(r'\d+(?:\.\d+)?', str(ra))
    dec_values = re.findall(r'\d+(?:\.\d+)?', str(dec))

    if not ra_values or not dec_values:
        return np.nan, np.nan

    # RA: Hours, Minutes, Seconds -> Decimal Degrees
    ra_hours = float(ra_values[0])
    ra_minutes = float(ra_values[1]) if len(ra_values) > 1 else 0.0
    ra_seconds = float(ra_values[2]) if len(ra_values) > 2 else 0.0

    ra_degrees = (ra_hours + ra_minutes / 60 + ra_seconds / 3600) * 15

    # DEC: Degrees, Minutes, Seconds -> Decimal Degrees
    dec_sign = -1 if str(dec).strip().startswith('-') else 1

    dec_degrees = float(dec_values[0])
    dec_minutes = float(dec_values[1]) if len(dec_values) > 1 else 0.0
    dec_seconds = float(dec_values[2]) if len(dec_values) > 2 else 0.0

    dec_degrees = dec_sign * (
        dec_degrees + dec_minutes / 60 + dec_seconds / 3600
    )

    # Equatorial coordinates -> Galactic coordinates
    ra_rad = np.radians(ra_degrees)
    dec_rad = np.radians(dec_degrees)

    x = np.cos(dec_rad) * np.cos(ra_rad)
    y = np.cos(dec_rad) * np.sin(ra_rad)
    z = np.sin(dec_rad)

    matrix = np.array([
        [-0.0548755604, -0.8734370902, -0.4838350155],
        [0.4941094279, -0.4448296300, 0.7469822445],
        [-0.8676661490, -0.1980763734, 0.4559837762]
    ])

    galactic_x, galactic_y, galactic_z = matrix @ np.array([x, y, z])

    galactic_l = np.degrees(np.arctan2(galactic_y, galactic_x)) % 360
    galactic_b = np.degrees(np.arcsin(np.clip(galactic_z, -1, 1)))

    return galactic_l, galactic_b


class Data_Transformation:

    def __init__(self):
        self.config = Data_Transformation_Config()
        self.DROP_COLUMNS_FE = ['id', 'class']

    def feature_engginerring(self, df: pd.DataFrame, CLASS: str):

        df = df.copy()

        # Galactic Coordinate Conversion
        df[['galactic_l', 'galactic_b']] = df.apply(
            lambda row: parse_galactic_coordinates(row['ra'], row['dec']),
            axis=1,
            result_type='expand'
        )

        df.drop(columns=['ra', 'dec'], inplace=True)

        # Period Features
        period_seconds = df['period_length'].apply(_period_to_seconds)

        df['period_days'] = period_seconds / 86400.0
        df['log_period_days'] = np.log10(
            df['period_days'].clip(lower=10e-5)
        )

        df['fundamental_frequency'] = (
            1.0 / df['period_days'].replace(0, np.nan)
        )

        df['harmonic_period_2x'] = np.log10(
            (2.0 * df['period_days']).clip(lower=10e-5)
        )

        df['harmonic_period_0.5'] = np.log10(
            (0.5 * df['period_days']).clip(lower=10e-5)
        )

        # Additional Period Features
        df['period_hours'] = df['period_days'] * 24

        safe_period = df['period_days'].where(df['period_days'] > 0)

        df['log_frequency'] = np.log1p(1 / safe_period)

        # Magnitude Features
        df['log_mean_magnitude'] = np.log1p(df['mean_magnitude'])
        df['log_max_magnitude'] = np.log1p(df['max_magnitude'])
        df['log_mini_magnitude'] = np.log1p(df['mini_magnitude'])

        df['log_sigma'] = np.log1p(df['sigma'])

        # Bailey-Inspired Period-Amplitude Features
        df['log_period_amplitude'] = (
            np.log1p(df['period_days']) * df['amplitude']
        )

        df['amplitude_period_ratio'] = (
            df['amplitude'] / (df['period_days'] + 1e-8)
        )

        # Magnitude and Brightness Features
        df['magnitude_range'] = (
            df['max_magnitude'] - df['mini_magnitude']
        )

        df['mean_magnitude_offset'] = (
            df['mean_magnitude'] -
            (df['max_magnitude'] + df['mini_magnitude']) / 2
        )

        df['flux_ratio'] = 10 ** (0.4 * df['amplitude'])

        # Galactic Position Features
        df['abs_galactic_b'] = df['galactic_b'].abs()

        df['galactic_l_sin'] = np.sin(
            np.radians(df['galactic_l'])
        )

        df['galactic_l_cos'] = np.cos(
            np.radians(df['galactic_l'])
        )

        # Folding Flag Encoding
        FOLDING_FLAG_MAP = {
            'Uncertain': 0,
            'Half': 1,
            'Certain': 2
        }

        df['folding_flag'] = df['folding_flag'].map(FOLDING_FLAG_MAP)

        # Target Encoding
        if CLASS == "metadata":

            METADATA_MAP = {
                'eclipsing': 0,
                'intrinsic': 1
            }

            df['class'] = df['class'].map(METADATA_MAP)

        elif CLASS == 'eclipsing':

            ECLIPSING_MAP = {
                'EA_EB': 0,
                'EW': 1
            }

            df['class'] = df['class'].map(ECLIPSING_MAP)

        else:

            INTRINSIC_MAP = {
                'Pulsator': 0,
                'Rotator': 1
            }

            df['class'] = df['class'].map(INTRINSIC_MAP)

        return df

    def pipeline(self, df: pd.DataFrame):

        numerical_columns = df.select_dtypes(
            include=['number']
        ).columns.to_list()

        categorical_columns = df.select_dtypes(
            include=['object']
        ).columns.to_list()

        numerical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', RobustScaler())
        ])

        categorical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OrdinalEncoder(
                handle_unknown='use_encoded_value',
                unknown_value=-1
            ))
        ])

        preprocessing = ColumnTransformer([
            ('numerical', numerical_pipeline, numerical_columns),
            ('categorical', categorical_pipeline, categorical_columns)
        ])

        return preprocessing

    def metadata_initator(self, train_df, test_df):

        TRAIN = pd.read_csv(train_df)
        TEST = pd.read_csv(test_df)

        TRAIN_IDS = TRAIN['id'].to_numpy()
        TEST_IDS = TEST['id'].to_numpy()

        TARGET = 'class'

        METADATA_RENAME = {
            'EA_EB': 'eclipsing',
            'EW': 'eclipsing',
            'Pulsator': 'intrinsic',
            'Rotator': 'intrinsic'
        }

        TRAIN = TRAIN.replace(METADATA_RENAME)
        TEST = TEST.replace(METADATA_RENAME)

        TRAIN = self.feature_engginerring(df=TRAIN, CLASS='metadata')
        TEST = self.feature_engginerring(df=TEST, CLASS='metadata')

        TRAIN_FEATURES = TRAIN.drop(columns=self.DROP_COLUMNS_FE)
        TRAIN_TARGET = TRAIN[TARGET]

        TEST_FEATURES = TEST.drop(columns=self.DROP_COLUMNS_FE)
        TEST_TARGET = TEST[TARGET]

        preprocessing_object = self.pipeline(TRAIN_FEATURES)

        train_features_processed = preprocessing_object.fit_transform(TRAIN_FEATURES)
        test_features_processsed = preprocessing_object.transform(TEST_FEATURES)

        train_array_concatenated = np.c_[train_features_processed, TRAIN_TARGET]
        test_array_concatenated = np.c_[test_features_processsed, TEST_TARGET]

        save_object(
            file_path=self.config.metadata_preprocessing_file_path,
            obj=preprocessing_object
        )

        return (
            train_array_concatenated,
            test_array_concatenated,
            TRAIN_IDS,
            TEST_IDS
        )

    def eclipsing_initator(self, train_df, test_df):

        TRAIN = pd.read_csv(train_df)
        TEST = pd.read_csv(test_df)

        TRAIN_IDS = TRAIN['id'].to_numpy()
        TEST_IDS = TEST['id'].to_numpy()

        TARGET = 'class'

        TRAIN = self.feature_engginerring(df=TRAIN, CLASS='eclipsing')
        TEST = self.feature_engginerring(df=TEST, CLASS='eclipsing')

        TRAIN_FEATURES = TRAIN.drop(columns=self.DROP_COLUMNS_FE)
        TRAIN_TARGET = TRAIN[TARGET]

        TEST_FEATURES = TEST.drop(columns=self.DROP_COLUMNS_FE)
        TEST_TARGET = TEST[TARGET]

        preprocessing_obj = self.pipeline(TRAIN_FEATURES)

        train_features_preprocessed = preprocessing_obj.fit_transform(TRAIN_FEATURES)
        test_features_preprocesssed = preprocessing_obj.transform(TEST_FEATURES)

        train_array_concatenated = np.c_[train_features_preprocessed, TRAIN_TARGET]
        test_array_concatenated = np.c_[test_features_preprocesssed, TEST_TARGET]

        save_object(
            file_path=self.config.eclipsing_preprocessing_file_path,
            obj=preprocessing_obj
        )

        return (
            train_array_concatenated,
            test_array_concatenated,
            TRAIN_IDS,
            TEST_IDS
        )

    def intrinsic_initator(self, train_df, test_df):

        TRAIN = pd.read_csv(train_df)
        TEST = pd.read_csv(test_df)

        TRAIN_IDS = TRAIN['id'].to_numpy()
        TEST_IDS = TEST['id'].to_numpy()

        TARGET = 'class'

        TRAIN = self.feature_engginerring(df=TRAIN, CLASS='intrinsic')
        TEST = self.feature_engginerring(df=TEST, CLASS='intrinsic')

        TRAIN_FEATURES = TRAIN.drop(columns=self.DROP_COLUMNS_FE)
        TRAIN_TARGET = TRAIN[TARGET]

        TEST_FEATURES = TEST.drop(columns=self.DROP_COLUMNS_FE)
        TEST_TARGET = TEST[TARGET]

        preprocessing_obj = self.pipeline(TRAIN_FEATURES)

        train_features_preprocessed = preprocessing_obj.fit_transform(TRAIN_FEATURES)
        test_features_preprocesssed = preprocessing_obj.transform(TEST_FEATURES)

        train_array_concatenated = np.c_[train_features_preprocessed, TRAIN_TARGET]
        test_array_concatenated = np.c_[test_features_preprocesssed, TEST_TARGET]

        save_object(
            file_path=self.config.intrinsic_preprocessing_file_path,
            obj=preprocessing_obj
        )

        return (
            train_array_concatenated,
            test_array_concatenated,
            TRAIN_IDS,
            TEST_IDS
        )
