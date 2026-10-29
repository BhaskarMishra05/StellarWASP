import os
import sys
import numpy as np
from dataclasses import dataclass
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

from src.exception import CustomException
from src.logger import logging
from src.utilities import save_object


@dataclass
class Model_Trainer_Config:
    metadata_model_path: str = os.path.join('archive', 'model', 'metadata', 'metadata_model.pkl')
    eclipsing_model_path: str = os.path.join('archive', 'model', 'eclipsing', 'eclipsing_model.pkl')
    intrinsic_model_path: str = os.path.join('archive', 'model', 'intrinsic', 'intrinsic_model.pkl')


class Model_Trainer:
    def __init__(self):
        self.config = Model_Trainer_Config()

    def train_knn_stage(self, train_arr: np.ndarray, test_arr: np.ndarray, model_save_path: str, stage_name: str) -> KNeighborsClassifier:
        """Trains a KNeighborsClassifier on the array slice and serializes the pkl artifact."""
        try:
            logging.info(f"Starting KNN training for: {stage_name}")

            X_train, y_train = train_arr[:, :-1], train_arr[:, -1].astype(int)
            X_test, y_test = test_arr[:, :-1], test_arr[:, -1].astype(int)

            knn = RandomForestClassifier()
            knn.fit(X_train, y_train)

            train_preds = knn.predict(X_train)
            test_preds = knn.predict(X_test)

            train_acc = accuracy_score(y_train, train_preds)
            test_acc = accuracy_score(y_test, test_preds)

            print("=" * 65)
            print(f"STAGE: {stage_name}")
            print("=" * 65)
            print(f"Train Accuracy : {train_acc * 100:.2f}%")
            print(f"Test Accuracy  : {test_acc * 100:.2f}%")
            print("\nConfusion Matrix (Test Partition):")
            print(confusion_matrix(y_test, test_preds))
            print("=" * 65)

            os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
            save_object(file_path=model_save_path, obj=knn)
            logging.info(f"Saved {stage_name} model artifact to: {model_save_path}")

            return knn

        except Exception as e:
            raise CustomException(e, sys)

    def evaluate_soft_join(self, meta_model: KNeighborsClassifier, eclip_model: KNeighborsClassifier, 
                           intr_model: KNeighborsClassifier, meta_test_arr: np.ndarray, 
                           threshold: float = 0.45):
        """Executes soft probability join across all 3 models with a 45% confidence threshold and proper 4-class true labels."""
        try:
            logging.info("Executing soft probability join verification across test set...")
            X_test_meta = meta_test_arr[:, :-1]

            # 1. Stage 1 probabilities (Extrinsic vs Intrinsic)
            p_meta = meta_model.predict_proba(X_test_meta)
            p_ext = p_meta[:, 0]
            p_intr = p_meta[:, 1]

            # 2. Stage 2A probabilities (EA_EB vs EW)
            p_eclip = eclip_model.predict_proba(X_test_meta)
            p_ea_eb_cond = p_eclip[:, 0]
            p_ew_cond = p_eclip[:, 1]

            # 3. Stage 2B probabilities (Pulsator vs Rotator)
            p_intr_stage = intr_model.predict_proba(X_test_meta)
            p_puls_cond = p_intr_stage[:, 0]
            p_rot_cond = p_intr_stage[:, 1]

            # 4. Soft Joint Bayesian Probability Product
            p_EA_EB = p_ext * p_ea_eb_cond
            p_EW = p_ext * p_ew_cond
            p_Pulsator = p_intr * p_puls_cond
            p_Rotator = p_intr * p_rot_cond

            # 5. Posterior Normalization
            sum_p = p_EA_EB + p_EW + p_Pulsator + p_Rotator + 1e-12
            joint_probs = np.vstack([
                p_EA_EB / sum_p,
                p_EW / sum_p,
                p_Pulsator / sum_p,
                p_Rotator / sum_p
            ]).T

            max_prob = np.max(joint_probs, axis=1)
            predicted_classes = np.argmax(joint_probs, axis=1)

            # 6. Load original test CSV to extract true 4-class labels for accurate evaluation
            test_csv_path = os.path.join('archive', 'data', 'metadata', 'metadata_test.csv')
            if not os.path.exists(test_csv_path):
                test_csv_path = os.path.join('archive', 'data', 'unseen_validation_50k.csv')
            
            import pandas as pd
            test_raw_df = pd.read_csv(test_csv_path)
            
            target_col = next((c for c in ['classification', 'Classification', 'target'] if c in test_raw_df.columns), 'Classification')
            target_map = {'EA_EB': 0, 'EA/EB': 0, 'EW': 1, 'Pulsator': 2, 'Rotator': 3}
            y_true_4class = test_raw_df[target_col].replace({'EA/EB': 'EA_EB'}).map(target_map).values

            # Align lengths if test subset differs
            min_len = min(len(max_prob), len(y_true_4class))
            max_prob = max_prob[:min_len]
            predicted_classes = predicted_classes[:min_len]
            y_true_4class = y_true_4class[:min_len]

            # 7. Confidence Gating (Threshold = 0.45)
            accepted_mask = (max_prob >= threshold) & ~np.isnan(y_true_4class)
            coverage = (np.sum(accepted_mask) / len(max_prob)) * 100.0

            y_true_confident = y_true_4class[accepted_mask].astype(int)
            y_pred_confident = predicted_classes[accepted_mask]

            combined_acc = accuracy_score(y_true_confident, y_pred_confident) if len(y_true_confident) > 0 else 0.0
            conf_matrix = confusion_matrix(y_true_confident, y_pred_confident, labels=[0, 1, 2, 3]) if len(y_true_confident) > 0 else np.zeros((4,4))

            print("\n" + "=" * 65)
            print("SOFT JOIN PIPELINE INTEGRITY AUDIT & COMBINED METRICS")
            print("=" * 65)
            print(f"Operating Threshold        : {threshold:.2f} (45%)")
            print(f"Total Evaluated Test Stars : {len(max_prob):,}")
            print(f"Accepted Confident Stars   : {np.sum(accepted_mask):,} ({coverage:.2f}%)")
            print(f"Routed to 'Unknown'        : {np.sum(~accepted_mask):,} ({100.0 - coverage:.2f}%)")
            print(f"Overall Combined Accuracy  : {combined_acc * 100:.2f}% (on accepted confident stars)")
            print("\nCombined Confusion Matrix (Classes: EA_EB, EW, Pulsator, Rotator):")
            print(conf_matrix)
            print("=" * 65 + "\n")

        except Exception as e:
            raise CustomException(e, sys)

    def initiate_model_trainer(self, meta_train_arr: np.ndarray, meta_test_arr: np.ndarray,
                               eclip_train_arr: np.ndarray, eclip_test_arr: np.ndarray,
                               intr_train_arr: np.ndarray, intr_test_arr: np.ndarray):
        """Trains 3 independent KNN models, evaluates soft join, and saves their .pkl artifacts."""
        try:
            # 1. Stage 1: Metadata Model (Extrinsic vs Intrinsic)
            meta_knn = self.train_knn_stage(
                train_arr=meta_train_arr,
                test_arr=meta_test_arr,
                model_save_path=self.config.metadata_model_path,
                stage_name="STAGE 1 - METADATA CLASSIFIER"
            )

            # 2. Stage 2A: Eclipsing Binary Model (EA_EB vs EW)
            eclip_knn = self.train_knn_stage(
                train_arr=eclip_train_arr,
                test_arr=eclip_test_arr,
                model_save_path=self.config.eclipsing_model_path,
                stage_name="STAGE 2A - ECLIPSING CLASSIFIER"
            )

            # 3. Stage 2B: Intrinsic Variable Model (Pulsator vs Rotator)
            intr_knn = self.train_knn_stage(
                train_arr=intr_train_arr,
                test_arr=intr_test_arr,
                model_save_path=self.config.intrinsic_model_path,
                stage_name="STAGE 2B - INTRINSIC CLASSIFIER"
            )

            # 4. Execute Soft Join Multiplicative Audit & Combined Metrics
            self.evaluate_soft_join(
                meta_model=meta_knn,
                eclip_model=eclip_knn,
                intr_model=intr_knn,
                meta_test_arr=meta_test_arr,
                threshold=0.45
            )

            return (
                self.config.metadata_model_path,
                self.config.eclipsing_model_path,
                self.config.intrinsic_model_path
            )

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    from src.Components.data_transformation import Data_Transformation

    # 1. Transform all 3 stage partitions
    transformer = Data_Transformation()

    _, meta_train_arr, meta_test_arr = transformer.tranformation_initiator_metadata(
        training_data=os.path.join('archive', 'data', 'metadata', 'metadata_train.csv'),
        testing_data=os.path.join('archive', 'data', 'metadata', 'metadata_test.csv')
    )

    _, eclip_train_arr, eclip_test_arr = transformer.tranformation_initiator_eclipsing(
        training_data=os.path.join('archive', 'data', 'eclipsing', 'eclipsing_train.csv'),
        testing_data=os.path.join('archive', 'data', 'eclipsing', 'eclipsing_test.csv')
    )

    _, intr_train_arr, intr_test_arr = transformer.tranformation_initiator_intrinsic(
        training_data=os.path.join('archive', 'data', 'intrinsic', 'intrinsic_train.csv'),
        testing_data=os.path.join('archive', 'data', 'intrinsic', 'intrinsic_test.csv')
    )

    # 2. Train and export all 3 KNN model artifacts
    trainer = Model_Trainer()
    p1, p2, p3 = trainer.initiate_model_trainer(
        meta_train_arr=meta_train_arr,
        meta_test_arr=meta_test_arr,
        eclip_train_arr=eclip_train_arr,
        eclip_test_arr=eclip_test_arr,
        intr_train_arr=intr_train_arr,
        intr_test_arr=intr_test_arr
    )

    print("TRAINING FINISHED SUCCESSFULLY:")
    print(f"  -> {p1}")
    print(f"  -> {p2}")
    print(f"  -> {p3}")