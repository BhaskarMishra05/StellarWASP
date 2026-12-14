import os
from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from src.utilities import save_object


@dataclass
class Model_Trainer_Config:
    metadata_model_file_path: str = os.path.join("archive", "model", "metadata", "metadata_model.pkl")
    eclipsing_model_file_path: str = os.path.join("archive", "model", "eclipsing", "eclipsing_model.pkl")
    intrinsic_model_file_path: str = os.path.join("archive", "model", "intrinsic", "intrinsic_model.pkl")


def _fit_check(train_acc, test_acc):
    gap = train_acc - test_acc
    if train_acc < 0.70 and test_acc < 0.70:
        return f"UNDERFITTING (gap: {gap * 100:.2f}%)"
    if gap > 0.10:
        return f"OVERFITTING (gap: {gap * 100:.2f}%)"
    return f"BALANCED (gap: {gap * 100:.2f}%)"


class Model_Trainer:
    def __init__(self):
        self.config = Model_Trainer_Config()

    def _run_stage(self, name, model, X_train, y_train, X_test, y_test):
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        train_acc = accuracy_score(y_train, train_pred)
        test_acc = accuracy_score(y_test, test_pred)
        print(f"\n--- {name} ({type(model).__name__}) ---")
        print("Train Accuracy:", round(train_acc * 100, 2), "%")
        print("Test Accuracy:", round(test_acc * 100, 2), "%")
        print("Fit Check:", _fit_check(train_acc, test_acc))
        print("Confusion Matrix:\n", confusion_matrix(y_test, test_pred))
        return model, train_pred, test_pred

    def model_runner(
        self,
        metadata_train_array,
        metadata_test_array,
        eclipsing_train_array,
        eclipsing_test_array,
        inrinsic_train_array,
        inrinsic_test_array,
        m_train_ids,
        m_test_ids,
        e_train_ids,
        e_test_ids,
        i_train_ids,
        i_test_ids,
    ):
        X_meta_train, y_meta_train = metadata_train_array[:, :-1], metadata_train_array[:, -1].astype(int)
        X_meta_test, y_meta_test = metadata_test_array[:, :-1], metadata_test_array[:, -1].astype(int)
        X_ecl_train, y_ecl_train = eclipsing_train_array[:, :-1], eclipsing_train_array[:, -1].astype(int)
        X_ecl_test, y_ecl_test = eclipsing_test_array[:, :-1], eclipsing_test_array[:, -1].astype(int)
        X_int_train, y_int_train = inrinsic_train_array[:, :-1], inrinsic_train_array[:, -1].astype(int)
        X_int_test, y_int_test = inrinsic_test_array[:, :-1], inrinsic_test_array[:, -1].astype(int)

        meta_clf = HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_depth=8, min_samples_leaf=20, random_state=42
        )
        ecl_clf = HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_depth=8, min_samples_leaf=20, random_state=42
        )
        int_clf = HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_depth=8, min_samples_leaf=20, random_state=42
        )

        model_meta, meta_tr, meta_te = self._run_stage("Metadata", meta_clf, X_meta_train, y_meta_train, X_meta_test, y_meta_test)
        model_ecl, ecl_tr, ecl_te = self._run_stage("Eclipsing", ecl_clf, X_ecl_train, y_ecl_train, X_ecl_test, y_ecl_test)
        model_int, int_tr, int_te = self._run_stage("Intrinsic", int_clf, X_int_train, y_int_train, X_int_test, y_int_test)

        comb_tr_acc = accuracy_score(np.concatenate([y_ecl_train, y_int_train]), np.concatenate([ecl_tr, int_tr]))
        comb_te_acc = accuracy_score(np.concatenate([y_ecl_test, y_int_test]), np.concatenate([ecl_te, int_te]))
        print("\nCombined Eclipsing + Intrinsic Train Accuracy:", round(comb_tr_acc * 100, 2), "%")
        print("Combined Eclipsing + Intrinsic Test Accuracy:", round(comb_te_acc * 100, 2), "%")
        print("Combined Fit Check:", _fit_check(comb_tr_acc, comb_te_acc))

        all3_tr_acc = accuracy_score(
            np.concatenate([y_meta_train, y_ecl_train, y_int_train]), np.concatenate([meta_tr, ecl_tr, int_tr])
        )
        all3_te_acc = accuracy_score(
            np.concatenate([y_meta_test, y_ecl_test, y_int_test]), np.concatenate([meta_te, ecl_te, int_te])
        )
        print("\nAll 3 Stages Train Accuracy:", round(all3_tr_acc * 100, 2), "%")
        print("All 3 Stages Test Accuracy:", round(all3_te_acc * 100, 2), "%")
        print("All 3 Stages Fit Check:", _fit_check(all3_tr_acc, all3_te_acc))

        save_object(self.config.metadata_model_file_path, model_meta)
        save_object(self.config.eclipsing_model_file_path, model_ecl)
        save_object(self.config.intrinsic_model_file_path, model_int)

        return model_meta, model_ecl, model_int