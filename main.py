import sys
import os
from src.logger import logging
from src.exception import CustomException
from src.Components.data_transformation import Data_Transformation
from src.Components.model_trainer import Model_Trainer

if __name__ == "__main__":
    try:
        transformer = Data_Transformation()

        # 1. Metadata Stage (Extrinsic vs Intrinsic)
        print("Running Metadata stage transformation...")
        _, meta_train_arr, meta_test_arr = transformer.tranformation_initiator_metadata(
            training_data=os.path.join('archive', 'data', 'metadata', 'metadata_train.csv'),
            testing_data=os.path.join('archive', 'data', 'metadata', 'metadata_test.csv'),
            sampling_strategy='auto'
        )

        # 2. Eclipsing Stage (EA_EB vs EW)
        print("Running Eclipsing stage transformation...")
        _, eclip_train_arr, eclip_test_arr = transformer.tranformation_initiator_eclipsing(
            training_data=os.path.join('archive', 'data', 'eclipsing', 'eclipsing_train.csv'),
            testing_data=os.path.join('archive', 'data', 'eclipsing', 'eclipsing_test.csv'),
            sampling_strategy='auto'
        )

        # 3. Intrinsic Stage (Pulsator vs Rotator)
        print("Running Intrinsic stage transformation...")
        _, intr_train_arr, intr_test_arr = transformer.tranformation_initiator_intrinsic(
            training_data=os.path.join('archive', 'data', 'intrinsic', 'intrinsic_train.csv'),
            testing_data=os.path.join('archive', 'data', 'intrinsic', 'intrinsic_test.csv'),
            sampling_strategy='auto'
        )

        print("Data transformation and preprocessors completed successfully.")
        logging.info("Data transformation pipeline completed successfully.")

        # 4. Model Training & Evaluation Pipeline
        print("Initializing Model Trainer pipeline...")
        trainer = Model_Trainer()
        trainer.initiate_model_trainer(
            meta_train_arr=meta_train_arr,
            meta_test_arr=meta_test_arr,
            eclip_train_arr=eclip_train_arr,
            eclip_test_arr=eclip_test_arr,
            intr_train_arr=intr_train_arr,
            intr_test_arr=intr_test_arr
        )

        print("Pipeline execution, model training, and metrics evaluation completed successfully.")
        logging.info("Main pipeline execution completed successfully.")

    except Exception as e:
        error_msg = CustomException(e, sys)
        logging.error(str(error_msg))
        print(f"Error: {error_msg}")
        sys.exit(1)