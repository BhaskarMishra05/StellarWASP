import os
import sys
import numpy as np
import pandas as pd
import re

from src.exception import CustomException
from src.logger import logging
from src.utilities import load_object


class DataTransformerForPrediction:
    """Handles raw data feature engineering for incoming prediction requests."""
    def __init__(self):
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

        drop_cols = [
            'id', 'wasp_id', 'SuperWASP ID', 'folding_flag', 'ra', 'dec', 
            'Period_days', 'period_length', 'source_year_folder', 'source_year_folde',
            'classification', 'Classification', 'FITS URL', 'JSON URL', 
            'Unfolded plot URL', 'Folded plot URL'
        ]
        
        raw_ra = data['ra'] if 'ra' in data.columns else (data['RA'] if 'RA' in data.columns else None)
        raw_dec = data['dec'] if 'dec' in data.columns else (data['Dec'] if 'Dec' in data.columns else None)

        data = data.drop(columns=[c for c in drop_cols if c in data.columns], errors='ignore')

        data['RA_deg'] = raw_ra.apply(self.parse_ra) if raw_ra is not None else 0.0
        data['Dec_deg'] = raw_dec.apply(self.parse_dec) if raw_dec is not None else 0.0

        numeric_convert_cols = [
            'period_length', 'chi_square', 'amplitude', 'sigma',
            'classification_count', 'mini_magnitude', 'max_magnitude', 'mean_magnitude'
        ]
        for col in numeric_convert_cols:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors='coerce')

        data['mean_magnitude'] = data['mean_magnitude'].fillna((data.get('mini_magnitude', 0) + data.get('max_magnitude', 0)) / 2.0)
        data['sigma'] = data['sigma'].fillna(0.01)
        data['chi_square'] = data['chi_square'].fillna(1.0)
        data['classification_count'] = data['classification_count'].fillna(1.0)

        data['Period_days'] = data.get('period_length', 1.0) / 86400.0
        data['log10_Period'] = np.log10(np.clip(data['Period_days'], 1e-5, 1e5))
        data['log10_Amplitude'] = np.log10(np.clip(data.get('amplitude', 1.0), 1e-5, 1e5))
        data['log10_Chi2'] = np.log10(np.clip(data.get('chi_square', 1.0), 1e-5, 1e6))
        data['log10_Sigma'] = np.log10(np.clip(data.get('sigma', 0.01), 1e-5, 1e5))

        return data.replace([np.inf, -np.inf], np.nan).fillna(0.0)


class PredictionPipeline:
    def __init__(self):
        model_dir = os.path.join('archive', 'model')
        self.meta_prep_path = os.path.join(model_dir, 'metadata', 'metadata_preprocessor.pkl')
        self.meta_model_path = os.path.join(model_dir, 'metadata', 'metadata_model.pkl')
        self.eclip_model_path = os.path.join(model_dir, 'eclipsing', 'eclipsing_model.pkl')
        self.intr_model_path = os.path.join(model_dir, 'intrinsic', 'intrinsic_model.pkl')
        
        self.class_labels = ['EA_EB', 'EW', 'Pulsator', 'Rotator']

    def predict(self, df: pd.DataFrame):
        try:
            transformer = DataTransformerForPrediction()
            processed_df = transformer.run_feature_engineering(df)

            # Load Preprocessor and Models
            preprocessor = load_object(self.meta_prep_path)
            meta_model = load_object(self.meta_model_path)
            eclip_model = load_object(self.eclip_model_path)
            intr_model = load_object(self.intr_model_path)

            X_transformed = preprocessor.transform(processed_df)

            # 1. Stage 1: Metadata Probabilities (Extrinsic vs Intrinsic)
            p_meta = meta_model.predict_proba(X_transformed)
            p_ext = p_meta[:, 0]
            p_intr = p_meta[:, 1]

            # 2. Stage 2A: Eclipsing Probabilities (EA_EB vs EW)
            p_eclip = eclip_model.predict_proba(X_transformed)
            p_ea_eb_cond = p_eclip[:, 0]
            p_ew_cond = p_eclip[:, 1]

            # 3. Stage 2B: Intrinsic Probabilities (Pulsator vs Rotator)
            p_intr_stage = intr_model.predict_proba(X_transformed)
            p_puls_cond = p_intr_stage[:, 0]
            p_rot_cond = p_intr_stage[:, 1]

            # Soft Join Bayesian Multiplication
            p_EA_EB = p_ext * p_ea_eb_cond
            p_EW = p_ext * p_ew_cond
            p_Pulsator = p_intr * p_puls_cond
            p_Rotator = p_intr * p_rot_cond

            sum_p = p_EA_EB + p_EW + p_Pulsator + p_Rotator + 1e-12
            joint_probs = np.vstack([
                p_EA_EB / sum_p,
                p_EW / sum_p,
                p_Pulsator / sum_p,
                p_Rotator / sum_p
            ]).T

            max_probs = np.max(joint_probs, axis=1)
            best_indices = np.argmax(joint_probs, axis=1)

            predictions = []
            for idx, prob in zip(best_indices, max_probs):
                if prob < 0.45:
                    predictions.append('Unknown')
                else:
                    predictions.append(self.class_labels[idx])

            return predictions, max_probs

        except Exception as e:
            raise CustomException(e, sys)