import os
import re
import sys
import uuid

import numpy as np
import pandas as pd

from src.exception import CustomException
from src.logger import logging
from src.utilities import load_object

# Project root = two levels above src/pipeline/
BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
)
MODEL_DIR = os.path.join(BASE_DIR, "archive", "model")
OUTPUT_DIR = os.path.join(BASE_DIR, "archive", "predictions")


# ----------------------------------------------------------------------------
# Single-row input container (fixes errors 1, 2, 3)
# ----------------------------------------------------------------------------
class CustomData:
    """Holds one manually entered star and converts it to a DataFrame.

    Accepts both the form names (class_count, star_id) and the dataset names
    (classification_count, wasp_id).
    """

    def __init__(
        self,
        period_length=None,
        ra=None,
        dec=None,
        max_magnitude=None,
        mini_magnitude=None,
        mean_magnitude=None,
        amplitude=None,
        folding_flag="Uncertain",
        sigma=0.0,
        class_count=3,
        star_id="MANUAL_INPUT_1",
        classification_count=None,
        wasp_id=None,
        chi_square=None,
    ):
        self.period_length = period_length
        self.ra = ra
        self.dec = dec
        self.max_magnitude = max_magnitude
        self.mini_magnitude = mini_magnitude
        self.mean_magnitude = mean_magnitude
        self.amplitude = amplitude
        self.folding_flag = folding_flag
        self.sigma = sigma
        self.classification_count = (
            classification_count if classification_count is not None else class_count
        )
        self.wasp_id = wasp_id if wasp_id is not None else star_id
        self.chi_square = chi_square

    def get_data_as_dataframe(self) -> pd.DataFrame:
        row = {
            "SuperWASP ID": self.wasp_id,
            "Period Length": self.period_length,
            "RA": self.ra,
            "Dec": self.dec,
            "Maximum magnitude": self.max_magnitude,
            "Minimum magnitude": self.mini_magnitude,
            "Mean magnitude": self.mean_magnitude,
            "Amplitude": self.amplitude,
            "Folding flag": self.folding_flag,
            "Sigma": self.sigma,
            "Classification count": self.classification_count,
            "Chi squared": self.chi_square,
        }
        return pd.DataFrame([row])


# ----------------------------------------------------------------------------
# Feature engineering
# ----------------------------------------------------------------------------
class DataTransformerForPrediction:
    """Raw data -> engineered features for incoming prediction requests."""

    def __init__(self):
        self.column_rename_map = {
            "SuperWASP ID": "wasp_id",
            "Period Length": "period_length",
            "Period": "period_length",
            "RA": "ra",
            "Dec": "dec",
            "Maximum magnitude": "max_magnitude",
            "Max magnitude": "max_magnitude",
            "Amplitude": "amplitude",
            "Classification": "classification",
            "Minimum magnitude": "mini_magnitude",
            "Min magnitude": "mini_magnitude",
            "Mean magnitude": "mean_magnitude",
            "Classification count": "classification_count",
            "Folding flag": "folding_flag",
            "Sigma": "sigma",
            "Chi squared": "chi_square",
            "Chi square": "chi_square",
        }
        self.drop_cols = [
            "id", "wasp_id", "folding_flag", "ra", "dec", "classification",
            "source_year_folder", "source_year_folde",
            "FITS URL", "JSON URL", "Unfolded plot URL", "Folded plot URL",
        ]

    # ---- coordinate parsing ------------------------------------------------
    @staticmethod
    def parse_ra(value) -> float:
        if pd.isna(value):
            return np.nan
        try:
            match = re.match(r"(\d+)h(\d+)m([\d\.]+)s", str(value).strip())
            if match:
                h, m, s = map(float, match.groups())
                return 15.0 * (h + m / 60.0 + s / 3600.0)
            return float(value)
        except Exception:
            return np.nan

    @staticmethod
    def parse_dec(value) -> float:
        if pd.isna(value):
            return np.nan
        try:
            val_str = str(value).strip()
            sign = -1.0 if val_str.startswith("-") else 1.0
            match = re.search(r"(\d+)d(\d+)m([\d\.]+)s", val_str)
            if match:
                d, m, s = map(float, match.groups())
                return sign * (d + m / 60.0 + s / 3600.0)
            return float(value)
        except Exception:
            return np.nan

    @staticmethod
    def to_galactic(ra_deg, dec_deg):
        """Equatorial (J2000) -> galactic l, b in degrees (no astropy needed)."""
        ra = np.radians(np.asarray(ra_deg, dtype=float))
        dec = np.radians(np.asarray(dec_deg, dtype=float))
        ra_ngp = np.radians(192.85948)
        dec_ngp = np.radians(27.12825)
        l_ncp = np.radians(122.93192)

        sin_b = np.sin(dec) * np.sin(dec_ngp) + np.cos(dec) * np.cos(dec_ngp) * np.cos(ra - ra_ngp)
        b = np.arcsin(np.clip(sin_b, -1.0, 1.0))
        y = np.cos(dec) * np.sin(ra - ra_ngp)
        x = np.sin(dec) * np.cos(dec_ngp) - np.cos(dec) * np.sin(dec_ngp) * np.cos(ra - ra_ngp)
        l = (l_ncp - np.arctan2(y, x)) % (2 * np.pi)
        return np.degrees(l), np.degrees(b)

    # ---- main --------------------------------------------------------------
    def run_feature_engineering(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):  # fixes error 11
            df = pd.DataFrame(df)

        data = df.rename(columns=self.column_rename_map).copy()
        data = data.loc[:, ~data.columns.duplicated()]  # 'Period' + 'Period Length' clash

        # Grab raw coordinates BEFORE dropping anything
        raw_ra = data["ra"] if "ra" in data.columns else None
        raw_dec = data["dec"] if "dec" in data.columns else None

        # Numeric columns (create if absent so later maths never KeyErrors)
        numeric_cols = [
            "period_length", "chi_square", "amplitude", "sigma",
            "classification_count", "mini_magnitude", "max_magnitude", "mean_magnitude",
        ]
        for col in numeric_cols:
            if col not in data.columns:
                data[col] = np.nan
            data[col] = pd.to_numeric(data[col], errors="coerce")

        # Fill missing values
        mm = (data["mini_magnitude"] + data["max_magnitude"]) / 2.0
        data["mean_magnitude"] = data["mean_magnitude"].fillna(mm)
        data["amplitude"] = data["amplitude"].fillna(
            (data["mini_magnitude"] - data["max_magnitude"]).abs()
        )
        data["sigma"] = data["sigma"].fillna(0.01)
        data["chi_square"] = data["chi_square"].fillna(1.0)
        data["classification_count"] = data["classification_count"].fillna(1.0)
        data["period_length"] = data["period_length"].fillna(86400.0)

        # Coordinates
        data["RA_deg"] = raw_ra.apply(self.parse_ra) if raw_ra is not None else 0.0
        data["Dec_deg"] = raw_dec.apply(self.parse_dec) if raw_dec is not None else 0.0
        data["RA_deg"] = data["RA_deg"].fillna(0.0)
        data["Dec_deg"] = data["Dec_deg"].fillna(0.0)
        gal_l, gal_b = self.to_galactic(data["RA_deg"], data["Dec_deg"])
        data["galactic_l"] = gal_l
        data["galactic_b"] = gal_b
        data["abs_galactic_b"] = np.abs(gal_b)

        # Period features (period_length is in seconds). Computed BEFORE dropping.
        period_days = np.clip(data["period_length"] / 86400.0, 1e-5, 1e5)
        data["Period_days"] = period_days
        data["period_days"] = period_days
        data["log10_Period"] = np.log10(period_days)
        data["log_period_days"] = data["log10_Period"]
        data["frequency"] = 1.0 / period_days
        data["log_frequency"] = np.log10(data["frequency"])
        data["freq_harmonic_2"] = 2.0 * data["frequency"]
        data["freq_harmonic_3"] = 3.0 * data["frequency"]
        data["period_half"] = period_days / 2.0
        data["period_double"] = period_days * 2.0

        # Magnitude / flux features
        data["magnitude_range"] = (data["mini_magnitude"] - data["max_magnitude"]).abs()
        data["flux_mean"] = 10 ** (-0.4 * data["mean_magnitude"])
        data["flux_max"] = 10 ** (-0.4 * data["max_magnitude"])
        data["flux_min"] = 10 ** (-0.4 * data["mini_magnitude"])
        data["flux_range"] = data["flux_max"] - data["flux_min"]
        data["flux_amplitude_ratio"] = data["flux_range"] / (data["flux_mean"] + 1e-12)

        # Log features
        data["log10_Amplitude"] = np.log10(np.clip(data["amplitude"], 1e-5, 1e5))
        data["log10_Chi2"] = np.log10(np.clip(data["chi_square"], 1e-5, 1e6))
        data["log10_Sigma"] = np.log10(np.clip(data["sigma"], 1e-5, 1e5))

        data = data.drop(columns=[c for c in self.drop_cols if c in data.columns], errors="ignore")
        return data.replace([np.inf, -np.inf], np.nan).fillna(0.0)


# ----------------------------------------------------------------------------
# Prediction pipeline
# ----------------------------------------------------------------------------
class PredictionPipeline:
    CATEGORY_MAP = {
        "EA_EB": "Eclipsing",
        "EW": "Eclipsing",
        "Pulsator": "Intrinsic",
        "Rotator": "Intrinsic",
        "Unknown": "Unknown",
    }

    def __init__(self):
        meta_dir = os.path.join(MODEL_DIR, "metadata")
        # Real file is metadata_preprocessed.pkl; fall back to the old name  (error 5)
        candidates = [
            os.path.join(meta_dir, "metadata_preprocessed.pkl"),
            os.path.join(meta_dir, "metadata_preprocessor.pkl"),
        ]
        self.meta_prep_path = next((p for p in candidates if os.path.exists(p)), candidates[0])
        self.meta_model_path = os.path.join(meta_dir, "metadata_model.pkl")
        self.eclip_model_path = os.path.join(MODEL_DIR, "eclipsing", "eclipsing_model.pkl")
        self.intr_model_path = os.path.join(MODEL_DIR, "intrinsic", "intrinsic_model.pkl")

        self.class_labels = ["EA_EB", "EW", "Pulsator", "Rotator"]
        self.threshold = 0.45
        self.transformer = DataTransformerForPrediction()

        self._preprocessor = None
        self._meta_model = None
        self._eclip_model = None
        self._intr_model = None

    # ---- helpers -----------------------------------------------------------
    def _load_models(self):
        if self._preprocessor is None:
            self._preprocessor = load_object(self.meta_prep_path)
            self._meta_model = load_object(self.meta_model_path)
            self._eclip_model = load_object(self.eclip_model_path)
            self._intr_model = load_object(self.intr_model_path)

    @staticmethod
    def _to_dataframe(data) -> pd.DataFrame:
        """Accept DataFrame, list of dicts, dict, or CustomData  (error 11)."""
        if isinstance(data, pd.DataFrame):
            return data.copy()
        if isinstance(data, CustomData):
            return data.get_data_as_dataframe()
        if isinstance(data, dict):
            return pd.DataFrame([data])
        if isinstance(data, (list, tuple)):
            return pd.DataFrame(list(data))
        raise TypeError(f"Unsupported input type: {type(data)}")

    def _expected_columns(self, preprocessor):
        """Columns the fitted preprocessor was trained on."""
        if hasattr(preprocessor, "feature_names_in_"):
            return list(preprocessor.feature_names_in_)
        cols = []
        for _, _, c in getattr(preprocessor, "transformers_", []):
            if isinstance(c, (list, tuple, np.ndarray, pd.Index)):
                cols.extend([x for x in c if isinstance(x, str)])
        return list(dict.fromkeys(cols))

    def _align_columns(self, processed_df: pd.DataFrame, preprocessor) -> pd.DataFrame:
        expected = self._expected_columns(preprocessor)
        if not expected:
            return processed_df
        missing = [c for c in expected if c not in processed_df.columns]
        if missing:
            logging.warning(
                f"Engineered columns not produced, filling with 0.0: {missing}. "
                "Add them to run_feature_engineering for accurate predictions."
            )
            for c in missing:
                processed_df[c] = 0.0
        return processed_df

    # ---- core --------------------------------------------------------------
    def predict(self, df):
        """Returns (labels, max_probs, joint_probs)."""
        try:
            df = self._to_dataframe(df)
            processed_df = self.transformer.run_feature_engineering(df)

            self._load_models()
            processed_df = self._align_columns(processed_df, self._preprocessor)
            X = self._preprocessor.transform(processed_df)

            p_meta = self._meta_model.predict_proba(X)
            p_ext, p_intr = p_meta[:, 0], p_meta[:, 1]

            p_eclip = self._eclip_model.predict_proba(X)
            p_ea_eb_cond, p_ew_cond = p_eclip[:, 0], p_eclip[:, 1]

            p_intr_stage = self._intr_model.predict_proba(X)
            p_puls_cond, p_rot_cond = p_intr_stage[:, 0], p_intr_stage[:, 1]

            p_EA_EB = p_ext * p_ea_eb_cond
            p_EW = p_ext * p_ew_cond
            p_Pulsator = p_intr * p_puls_cond
            p_Rotator = p_intr * p_rot_cond

            sum_p = p_EA_EB + p_EW + p_Pulsator + p_Rotator + 1e-12
            joint_probs = np.vstack(
                [p_EA_EB / sum_p, p_EW / sum_p, p_Pulsator / sum_p, p_Rotator / sum_p]
            ).T

            max_probs = np.max(joint_probs, axis=1)
            best_idx = np.argmax(joint_probs, axis=1)
            labels = [
                "Unknown" if p < self.threshold else self.class_labels[i]
                for i, p in zip(best_idx, max_probs)
            ]
            return labels, max_probs, joint_probs

        except Exception as e:
            raise CustomException(e, sys)

    # ---- single star (error 4) --------------------------------------------
    def predict_single(self, custom_data) -> dict:
        try:
            df = self._to_dataframe(custom_data)
            labels, max_probs, joint = self.predict(df)
            star_id = str(df["SuperWASP ID"].iloc[0]) if "SuperWASP ID" in df.columns else "N/A"
            return {
                "star_id": star_id,
                "class": labels[0],
                "category": self.CATEGORY_MAP.get(labels[0], "Unknown"),
                "confidence": round(float(max_probs[0]), 4),
                "probabilities": {
                    name: round(float(p), 4) for name, p in zip(self.class_labels, joint[0])
                },
            }
        except Exception as e:
            raise CustomException(e, sys)

    # ---- bulk (errors 7, 8, 9, 10) ----------------------------------------
    def predict_bulk(self, df, output_filename=None, save_file=True):
        """Returns (result_df, saved_path). saved_path is None if save_file=False."""
        try:
            df = self._to_dataframe(df)
            labels, max_probs, joint = self.predict(df)

            result_df = df.copy()
            result_df["class"] = labels
            result_df["category"] = [self.CATEGORY_MAP.get(l, "Unknown") for l in labels]
            result_df["confidence"] = np.round(max_probs, 4)
            for i, name in enumerate(self.class_labels):
                result_df[f"p_{name}"] = np.round(joint[:, i], 4)

            saved_path = None
            if save_file:
                os.makedirs(OUTPUT_DIR, exist_ok=True)
                if not output_filename:
                    output_filename = f"predictions_{uuid.uuid4().hex[:8]}.csv"
                saved_path = os.path.join(OUTPUT_DIR, os.path.basename(output_filename))
                result_df.to_csv(saved_path, index=False)
                logging.info(f"Bulk predictions saved to {saved_path}")

            return result_df, saved_path

        except Exception as e:
            raise CustomException(e, sys)