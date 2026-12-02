import os
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.components.data_transformation import (
    _period_to_seconds,
    parse_galactic_coordinates,
)
from src.exception import CustomException
from src.logger import logging
from src.utilities import load_object


@dataclass
class PredictionPipelineConfig:
    metadata_preprocessor_path: str = os.path.join(
        "archive", "model", "metadata", "metadata_preprocessed.pkl"
    )
    eclipsing_preprocessor_path: str = os.path.join(
        "archive", "model", "eclipsing", "eclipsing_preporcessed.pkl"
    )
    intrinsic_preprocessor_path: str = os.path.join(
        "archive", "model", "intrinsic", "intrinsic_preprocessed.pkl"
    )

    metadata_model_path: str = os.path.join(
        "archive", "model", "metadata", "metadata_model.pkl"
    )
    eclipsing_model_path: str = os.path.join(
        "archive", "model", "eclipsing", "eclipsing_model.pkl"
    )
    intrinsic_model_path: str = os.path.join(
        "archive", "model", "intrinsic", "intrinsic_model.pkl"
    )

    bulk_output_dir: str = os.path.join("archive", "predictions")


RAW_TO_CLEAN_COLUMNS = {
    "SuperWASP ID": "id",
    "Period Length": "period_length",
    "RA": "ra",
    "Dec": "dec",
    "Maximum magnitude": "max_magnitude",
    "Minimum magnitude": "mini_magnitude",
    "Mean magnitude": "mean_magnitude",
    "Amplitude": "amplitude",
    "Classification": "class",
    "Classification count": "class_count",
    "Folding flag": "folding_flag",
    "Sigma": "sigma",
}

FOLDING_FLAG_MAP = {
    "Uncertain": 0,
    "Half": 1,
    "Certain": 2,
    0: 0,
    1: 1,
    2: 2,
}

METADATA_INV_MAP = {
    0: "eclipsing",
    1: "intrinsic",
}

ECLIPSING_INV_MAP = {
    0: "EA_EB",
    1: "EW",
}

INTRINSIC_INV_MAP = {
    0: "Pulsator",
    1: "Rotator",
}

# Largest absolute value allowed in any engineered feature. Anything bigger
# is capped so the preprocessor / model never overflows to infinity.
MAX_ABS_FEATURE_VALUE = 1e15


class CustomData:
    """Builds a single-row DataFrame from manual form / JSON inputs."""

    def __init__(
        self,
        period_length: Any,
        ra: Any,
        dec: Any,
        max_magnitude: Any,
        mini_magnitude: Any,
        mean_magnitude: Any,
        amplitude: Any,
        folding_flag: Any = "Uncertain",
        sigma: Any = 0.0,
        class_count: Any = 3,
        star_id: Any = "MANUAL_INPUT_1",
    ):
        self.id = star_id
        self.period_length = period_length
        self.ra = ra
        self.dec = dec
        self.max_magnitude = max_magnitude
        self.mini_magnitude = mini_magnitude
        self.mean_magnitude = mean_magnitude
        self.amplitude = amplitude
        self.folding_flag = folding_flag
        self.sigma = sigma
        self.class_count = class_count

    def to_dataframe(self) -> pd.DataFrame:
        try:
            row = {
                "id": self.id,
                "period_length": self.period_length,
                "ra": self.ra,
                "dec": self.dec,
                "max_magnitude": self.max_magnitude,
                "mini_magnitude": self.mini_magnitude,
                "mean_magnitude": self.mean_magnitude,
                "amplitude": self.amplitude,
                "folding_flag": self.folding_flag,
                "sigma": self.sigma,
                "class_count": self.class_count,
            }
            return pd.DataFrame([row])
        except Exception as e:
            raise CustomException(e, sys)


class PredictionPipeline:
    def __init__(self, config: Optional[PredictionPipelineConfig] = None):
        self.config = config or PredictionPipelineConfig()
        self._artifacts_loaded = False

    def _load_artifacts(self) -> None:
        if self._artifacts_loaded:
            return
        try:
            logging.info("Loading preprocessing and model artifacts for prediction.")

            self.meta_preprocessor = load_object(self.config.metadata_preprocessor_path)
            self.ecl_preprocessor = load_object(self.config.eclipsing_preprocessor_path)
            self.int_preprocessor = load_object(self.config.intrinsic_preprocessor_path)

            self.meta_model = load_object(self.config.metadata_model_path)
            self.ecl_model = load_object(self.config.eclipsing_model_path)
            self.int_model = load_object(self.config.intrinsic_model_path)

            self._artifacts_loaded = True
            logging.info("All prediction artifacts loaded successfully.")
        except Exception as e:
            raise CustomException(e, sys)

    def _normalize_input_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        rename_map = {
            src_col: dst_col
            for src_col, dst_col in RAW_TO_CLEAN_COLUMNS.items()
            if src_col in df.columns and dst_col not in df.columns
        }
        if rename_map:
            df = df.rename(columns=rename_map)

        # Provide sensible defaults for optional columns if omitted in manual input
        if "id" not in df.columns:
            df["id"] = [f"STAR_{i + 1}" for i in range(len(df))]
        if "class_count" not in df.columns:
            df["class_count"] = 3
        if "sigma" not in df.columns:
            df["sigma"] = 0.0
        if "folding_flag" not in df.columns:
            df["folding_flag"] = "Uncertain"

        return df

    @staticmethod
    def _sanitize_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Removes every inf / -inf / NaN value and caps huge numbers so the
        preprocessor and models never receive invalid floats.
        Row count and order are preserved, so predictions stay aligned
        with the original input rows.
        """
        df = df.replace([np.inf, -np.inf], np.nan)

        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].clip(-MAX_ABS_FEATURE_VALUE, MAX_ABS_FEATURE_VALUE)

        df = df.fillna(0.0)
        return df

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Replicates the feature engineering used during training without requiring 'class'."""
        df = self._normalize_input_columns(df)

        # Ensure numeric types on magnitude / amplitude / sigma / class_count
        numeric_cols = [
            "max_magnitude",
            "mini_magnitude",
            "mean_magnitude",
            "amplitude",
            "sigma",
            "class_count",
        ]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        # Galactic Coordinate Conversion
        coords = df.apply(
            lambda row: parse_galactic_coordinates(row.get("ra"), row.get("dec")),
            axis=1,
            result_type="expand",
        )
        coords.columns = ["galactic_l", "galactic_b"]
        df = pd.concat([df.reset_index(drop=True), coords.reset_index(drop=True)], axis=1)

        if "ra" in df.columns:
            df.drop(columns=["ra"], inplace=True)
        if "dec" in df.columns:
            df.drop(columns=["dec"], inplace=True)

        # Period Features
        period_seconds = df["period_length"].apply(_period_to_seconds)
        df["period_days"] = period_seconds / 86400.0
        df["log_period_days"] = np.log10(df["period_days"].clip(lower=10e-5))
        df["fundamental_frequency"] = 1.0 / df["period_days"].replace(0, np.nan)
        df["harmonic_period_2x"] = np.log10((2.0 * df["period_days"]).clip(lower=10e-5))
        df["harmonic_period_0.5"] = np.log10((0.5 * df["period_days"]).clip(lower=10e-5))
        df["period_hours"] = df["period_days"] * 24.0

        safe_period = df["period_days"].where(df["period_days"] > 0)
        df["log_frequency"] = np.log1p(1.0 / safe_period)

        # Magnitude Features
        df["log_mean_magnitude"] = np.log1p(df["mean_magnitude"].clip(lower=-0.999999))
        df["log_max_magnitude"] = np.log1p(df["max_magnitude"].clip(lower=-0.999999))
        df["log_mini_magnitude"] = np.log1p(df["mini_magnitude"].clip(lower=-0.999999))
        df["log_sigma"] = np.log1p(df["sigma"].clip(lower=-0.999999))

        # Bailey-Inspired Period-Amplitude Features
        df["log_period_amplitude"] = np.log1p(df["period_days"].clip(lower=-0.999999)) * df["amplitude"]
        df["amplitude_period_ratio"] = df["amplitude"] / (df["period_days"] + 1e-8)

        # Magnitude and Brightness Features
        df["magnitude_range"] = df["max_magnitude"] - df["mini_magnitude"]
        df["mean_magnitude_offset"] = df["mean_magnitude"] - (
            (df["max_magnitude"] + df["mini_magnitude"]) / 2.0
        )
        df["flux_ratio"] = 10.0 ** (0.4 * df["amplitude"])

        # Galactic Position Features
        df["abs_galactic_b"] = df["galactic_b"].abs()
        df["galactic_l_sin"] = np.sin(np.radians(df["galactic_l"]))
        df["galactic_l_cos"] = np.cos(np.radians(df["galactic_l"]))

        # Folding Flag Encoding
        df["folding_flag"] = df["folding_flag"].apply(
            lambda v: FOLDING_FLAG_MAP.get(v, FOLDING_FLAG_MAP.get(str(v).strip(), np.nan))
        )

        # Drop non-feature identifier / target columns if present
        drop_cols = [c for c in ["id", "class"] if c in df.columns]
        df = df.drop(columns=drop_cols)

        # Remove all inf / -inf / NaN values before they reach the preprocessor
        df = self._sanitize_features(df)

        return df

    def _predict_batch_internal(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Runs two-stage prediction:
        1. metadata model predicts 'eclipsing' (0) vs 'intrinsic' (1).
        2. eclipsing model predicts 'EA_EB' (0) vs 'EW' (1);
           intrinsic model predicts 'Pulsator' (0) vs 'Rotator' (1).
        """
        self._load_artifacts()
        features_df = self._engineer_features(df)

        X_meta = self.meta_preprocessor.transform(features_df)
        meta_preds = self.meta_model.predict(X_meta).astype(int)

        final_classes = np.empty(len(features_df), dtype=object)
        broad_groups = np.empty(len(features_df), dtype=object)
        confidences = np.full(len(features_df), np.nan, dtype=float)

        meta_proba = (
            self.meta_model.predict_proba(X_meta)
            if hasattr(self.meta_model, "predict_proba")
            else None
        )

        ecl_mask = meta_preds == 0
        int_mask = meta_preds == 1

        if np.any(ecl_mask):
            broad_groups[ecl_mask] = "eclipsing"
            X_ecl = self.ecl_preprocessor.transform(features_df.loc[ecl_mask])
            ecl_preds = self.ecl_model.predict(X_ecl).astype(int)
            final_classes[ecl_mask] = [ECLIPSING_INV_MAP[p] for p in ecl_preds]

            if meta_proba is not None and hasattr(self.ecl_model, "predict_proba"):
                ecl_proba = self.ecl_model.predict_proba(X_ecl)
                ecl_max = np.max(ecl_proba, axis=1)
                meta_ecl_prob = meta_proba[ecl_mask, 0]
                confidences[ecl_mask] = np.round(meta_ecl_prob * ecl_max, 4)

        if np.any(int_mask):
            broad_groups[int_mask] = "intrinsic"
            X_int = self.int_preprocessor.transform(features_df.loc[int_mask])
            int_preds = self.int_model.predict(X_int).astype(int)
            final_classes[int_mask] = [INTRINSIC_INV_MAP[p] for p in int_preds]

            if meta_proba is not None and hasattr(self.int_model, "predict_proba"):
                int_proba = self.int_model.predict_proba(X_int)
                int_max = np.max(int_proba, axis=1)
                meta_int_prob = meta_proba[int_mask, 1]
                confidences[int_mask] = np.round(meta_int_prob * int_max, 4)

        return final_classes, broad_groups, confidences

    def predict_single(self, input_data: CustomData | Dict[str, Any]) -> Dict[str, Any]:
        """Mode 1: Single manual entry prediction for the web UI."""
        try:
            if isinstance(input_data, CustomData):
                df = input_data.to_dataframe()
            elif isinstance(input_data, dict):
                df = pd.DataFrame([input_data])
            else:
                raise ValueError("input_data must be a CustomData instance or a dict.")

            final_classes, broad_groups, confidences = self._predict_batch_internal(df)
            conf_val = None if np.isnan(confidences[0]) else float(confidences[0])

            return {
                "class": str(final_classes[0]),
                "category": str(broad_groups[0]),
                "confidence": conf_val,
            }
        except Exception as e:
            raise CustomException(e, sys)

    def predict_bulk(
        self,
        df: pd.DataFrame,
        output_filename: str = "predictions_with_class.csv",
        save_file: bool = True,
    ) -> Tuple[pd.DataFrame, Optional[str]]:
        """
        Mode 2: Bulk CSV prediction.
        Returns a new DataFrame containing a 'class' column and optionally writes it to disk.
        """
        try:
            result_df = df.copy()
            final_classes, broad_groups, confidences = self._predict_batch_internal(result_df)

            result_df["class"] = final_classes
            result_df["category"] = broad_groups
            if not np.all(np.isnan(confidences)):
                result_df["confidence"] = confidences

            saved_path = None
            if save_file:
                os.makedirs(self.config.bulk_output_dir, exist_ok=True)
                saved_path = os.path.join(self.config.bulk_output_dir, output_filename)
                result_df.to_csv(saved_path, index=False)
                logging.info(f"Bulk prediction CSV saved to {saved_path}")

            return result_df, saved_path
        except Exception as e:
            raise CustomException(e, sys)