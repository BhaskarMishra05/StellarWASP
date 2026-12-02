
from src.components.data_transformation import Data_Transformation
from src.components.model_trainer import Model_Trainer
from src.components.data_inhibition import Data_Inhibition
from src.utilities import load_object
import os


metadata_raw_file_path: str = os.path.join("archive", "data", "metadata", "metadata_raw.csv")
metadata_train_file_path: str = os.path.join("archive", "data", "metadata", "metadata_train.csv")
metadata_test_file_path: str = os.path.join("archive", "data", "metadata", "metadata_test.csv")

# ECLIPSING SPLIT ------
eclipsing_raw_file_path: str = os.path.join("archive", "data", "eclipsing", "eclipsing_raw.csv")
eclipsing_train_file_path: str = os.path.join("archive", "data", "eclipsing", "eclipsing_train.csv")
eclipsing_test_file_path: str = os.path.join("archive", "data", "eclipsing", "eclipsing_test.csv")

# INTRINSIC SPLIT -------
intrinsic_raw_file_path: str = os.path.join("archive", "data", "intrinsic", "intrinsic_raw.csv")
intrinsic_train_file_path: str = os.path.join("archive", "data", "intrinsic", "intrinsic_train.csv")
intrinsic_test_file_path: str = os.path.join("archive", "data", "intrinsic", "intrinsic_test.csv")


dt = Data_Transformation()
mt = Model_Trainer()

# CHANGED
m_train_arry, m_test_array, m_train_ids, m_test_ids = dt.metadata_initator(
    train_df=metadata_train_file_path,
    test_df=metadata_test_file_path
)

# CHANGED
e_train_array, e_test_array, e_train_ids, e_test_ids = dt.eclipsing_initator(
    train_df=eclipsing_train_file_path,
    test_df=eclipsing_test_file_path
)

# CHANGED
i_train_array, i_test_array, i_train_ids, i_test_ids = dt.intrinsic_initator(
    train_df=intrinsic_train_file_path,
    test_df=intrinsic_test_file_path
)

m_pre = load_object(file_path=dt.config.metadata_preprocessing_file_path)
e_pre = load_object(file_path=dt.config.eclipsing_preprocessing_file_path)
i_pre = load_object(file_path=dt.config.intrinsic_preprocessing_file_path)

# CHANGED
mt.model_runner(
    m_train_arry, m_test_array,
    e_train_array, e_test_array,
    i_train_array, i_test_array,
    m_train_ids, m_test_ids,
    e_train_ids, e_test_ids,
    i_train_ids, i_test_ids
)
