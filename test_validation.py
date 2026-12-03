import os
import sys
import pandas as pd
import numpy as np
from src.utilities import load_object
from src.Components.data_transformation import Data_Transformation

if __name__ == "__main__":
    try:
        val_csv_path = os.path.join('archive', 'data', 'unseen_validation_50k.csv')
        val_df = pd.read_csv(val_csv_path)

        transformer = Data_Transformation()
        processed_df = transformer.run_feature_engineering(val_df)

        found_target_col = next((col for col in ['classification', 'Classification', 'target'] if col in val_df.columns), None)
        X_val_df = processed_df.drop(columns=[found_target_col], errors='ignore')

        model_base_dir = os.path.join('archive', 'model')
        meta_prep = load_object(os.path.join(model_base_dir, 'metadata', 'metadata_preprocessor.pkl'))
        meta_model = load_object(os.path.join(model_base_dir, 'metadata', 'metadata_model.pkl'))
        eclip_model = load_object(os.path.join(model_base_dir, 'eclipsing', 'eclipsing_model.pkl'))
        intr_model = load_object(os.path.join(model_base_dir, 'intrinsic', 'intrinsic_model.pkl'))

        X_val_transformed = meta_prep.transform(X_val_df)

        p_meta = meta_model.predict_proba(X_val_transformed)
        p_ext, p_intr = p_meta[:, 0], p_meta[:, 1]

        p_eclip = eclip_model.predict_proba(X_val_transformed)
        p_ea_eb_cond, p_ew_cond = p_eclip[:, 0], p_eclip[:, 1]

        p_intr_stage = intr_model.predict_proba(X_val_transformed)
        p_puls_cond, p_rot_cond = p_intr_stage[:, 0], p_intr_stage[:, 1]

        p_EA_EB = p_ext * p_ea_eb_cond
        p_EW = p_ext * p_ew_cond
        p_Pulsator = p_intr * p_puls_cond
        p_Rotator = p_intr * p_rot_cond

        sum_p = p_EA_EB + p_EW + p_Pulsator + p_Rotator + 1e-12
        joint_probs = np.vstack([p_EA_EB / sum_p, p_EW / sum_p, p_Pulsator / sum_p, p_Rotator / sum_p]).T

        target_map = {'EA_EB': 0, 'EA/EB': 0, 'EW': 1, 'Pulsator': 2, 'Rotator': 3}
        y_true = val_df[found_target_col].replace({'EA/EB': 'EA_EB'}).map(target_map).values

        valid_mask = ~np.isnan(y_true)
        y_true_valid = y_true[valid_mask].astype(int)
        preds = np.argmax(joint_probs[valid_mask], axis=1)

        acc = np.mean(preds == y_true_valid)
        print(f"\nOVERALL COMBINED PIPELINE ACCURACY: {acc * 100:.2f}%\n")

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)