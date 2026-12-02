import os
from dataclasses import dataclass

from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

from src.utilities import save_object


@dataclass
class Model_Trainer_Config:
    metadata_model_file_path: str = os.path.join(
        "archive", "model", "metadata", "metadata_model.pkl"
    )
    eclipsing_model_file_path: str = os.path.join(
        "archive", "model", "eclipsing", "eclipsing_model.pkl"
    )
    intrinsic_model_file_path: str = os.path.join(
        "archive", "model", "intrinsic", "intrinsic_model.pkl"
    )


class Model_Trainer:

    def __init__(self):
        self.config = Model_Trainer_Config()

    def model_runner(self, metadata_train_array, metadata_test_array,
                     eclipsing_train_array, eclipsing_test_array,
                     inrinsic_train_array, inrinsic_test_array,
                     m_train_ids, m_test_ids,
                     e_train_ids, e_test_ids,
                     i_train_ids, i_test_ids):

        X_meta_train = metadata_train_array[:, :-1]
        y_meta_train = metadata_train_array[:, -1].astype(int)
        X_meta_test = metadata_test_array[:, :-1]
        y_meta_test = metadata_test_array[:, -1].astype(int)

        X_ecl_train = eclipsing_train_array[:, :-1]
        y_ecl_train = eclipsing_train_array[:, -1].astype(int)
        X_ecl_test = eclipsing_test_array[:, :-1]
        y_ecl_test = eclipsing_test_array[:, -1].astype(int)

        X_int_train = inrinsic_train_array[:, :-1]
        y_int_train = inrinsic_train_array[:, -1].astype(int)
        X_int_test = inrinsic_test_array[:, :-1]
        y_int_test = inrinsic_test_array[:, -1].astype(int)

        def create_model():
            return ExtraTreesClassifier(
                n_estimators=300,
                max_depth=None,
                min_samples_split=2,
                min_samples_leaf=1,
                max_features="sqrt",
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )

        model_meta = create_model()
        model_ecl = create_model()
        model_int = create_model()

        model_meta.fit(X_meta_train, y_meta_train)
        meta_pred = model_meta.predict(X_meta_test)

        print("Metadata Accuracy:",
              round(accuracy_score(y_meta_test, meta_pred) * 100, 2), "%")
        print("Metadata Confusion Matrix:\n",
              confusion_matrix(y_meta_test, meta_pred))

        model_ecl.fit(X_ecl_train, y_ecl_train)
        ecl_pred = model_ecl.predict(X_ecl_test)

        print("\nEclipsing Accuracy:",
              round(accuracy_score(y_ecl_test, ecl_pred) * 100, 2), "%")
        print("Eclipsing Confusion Matrix:\n",
              confusion_matrix(y_ecl_test, ecl_pred))

        model_int.fit(X_int_train, y_int_train)
        int_pred = model_int.predict(X_int_test)

        print("\nIntrinsic Accuracy:",
              round(accuracy_score(y_int_test, int_pred) * 100, 2), "%")
        print("Intrinsic Confusion Matrix:\n",
              confusion_matrix(y_int_test, int_pred))

        overall_actual = list(y_ecl_test) + list(y_int_test)
        overall_pred = list(ecl_pred) + list(int_pred)

        print("\nOverall Accuracy:",
              round(accuracy_score(overall_actual, overall_pred) * 100, 2), "%")

        save_object(self.config.metadata_model_file_path, model_meta)
        save_object(self.config.eclipsing_model_file_path, model_ecl)
        save_object(self.config.intrinsic_model_file_path, model_int)

        return model_meta, model_ecl, model_int