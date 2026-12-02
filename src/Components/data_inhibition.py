import pandas as pd 
import numpy as np 
import os
from src.logger import logging
from src.exception import CustomException
from src.utilities import save_object, load_object
from dataclasses import dataclass
from sklearn.model_selection import train_test_split

@dataclass
class Data_Inhibition_Config:
    
    #ORGINAL FILE ----------
    orginal_file_path: str = os.path.join("archive","super_wasp_data_archive",
                                          "merged_2021_to_2025","final_archive.csv")
    # METADATA SPLIT ------- 
    metadata_raw_file_path: str = os.path.join("archive","data","metadata","metadata_raw.csv")
    metadata_train_file_path: str = os.path.join("archive","data","metadata","metadata_train.csv")
    metadata_test_file_path: str = os.path.join("archive","data","metadata","metadata_test.csv")
    
    # ECLIPSING SPLIT ------
    eclipsing_raw_file_path: str = os.path.join("archive","data","eclipsing","eclipsing_raw.csv")
    eclipsing_train_file_path: str = os.path.join("archive","data","eclipsing","eclipsing_train.csv")
    eclipsing_test_file_path: str = os.path.join("archive","data","eclipsing","eclipsing_test.csv")
    
    #INTRINSIC SPLIT -------
    intrinsic_raw_file_path: str = os.path.join("archive","data","intrinsic","intrinsic_raw.csv")
    intrinsic_train_file_path: str = os.path.join("archive","data","intrinsic","intrinsic_train.csv")
    intrinsic_test_file_path: str = os.path.join("archive","data","intrinsic","intrinsic_test.csv")
    
    
class Data_Inhibition:
    def __init__(self):
        self.config = Data_Inhibition_Config()
        
    def data_cleaning_method(self, df_path: pd.DataFrame):
        
        COLUMNS_NAMES = {
            "SuperWASP ID" : "id",
            "Period Length" : "period_length",
            "RA" : "ra",
            "Dec" : "dec",
            "Maximum magnitude" : "max_magnitude",
            "Minimum magnitude" : "mini_magnitude",
            "Mean magnitude": "mean_magnitude",
            "Amplitude": "amplitude",
            "Classification": "class",
            "Classification count" : "class_count",
            "Folding flag" : "folding_flag",
            "Sigma" : "sigma",
            "Chi squared" : "chi_squared",
            "FITS URL" : "fits_url",
            "JSON URL" : "json_url",
            "Unfolded plot URL" : "unfolded_plot",
            "Folded plot URL" : "folded_plot_url",
            "source_year_folder" : "source_year_folder"
        }
        
        DROP_COLUMNS = ["chi_squared","fits_url","json_url",
                        "unfolded_plot","folded_plot_url","source_year_folder"]
        
        CLASSES_EXCLUDING_UNKNOWN = ["EA_EB", "EW", "Pulsator", "Rotator"]
        

        ECLIPSING_CLASS = ['EA_EB', 'EW']
        INTRINSIC_CLASS = ['Pulsator', 'Rotator']
        
        MINIMUM_CLASS_COUNT = 3
        SEED = 42
        
        df = pd.read_csv(df_path)
        print(df.shape)
        df_original = df.copy()
        
        df_original = df_original.rename(columns= COLUMNS_NAMES)
        
        col = df_original.pop('class')
        df_original.insert(len(df_original.columns), 'class', col)
        
        df_original["class"] = df_original["class"].replace({"EA/EB": "EA_EB"})
        df_original = df_original[df_original["class"].isin(CLASSES_EXCLUDING_UNKNOWN) & (df_original["class_count"] >= MINIMUM_CLASS_COUNT)]
        df_original = df_original.replace([np.inf, -np.inf], np.nan).dropna()
        df_original = df_original.drop_duplicates(subset=["id"], keep="first")
        print(f'DF ORIGINAL SHAPE WITHOUT -INF / +INF AND NAN : {df_original.shape}')
        
        df_raw = df_original.drop(columns = DROP_COLUMNS)

        metadata_train, metadata_test = train_test_split(df_raw, test_size= 0.3, random_state= SEED)
        print(f'METADATA_RAW SHAPE : {df_raw.shape}')
        print(f'METADATA_TRAIN SHAPE : {metadata_train.shape}')
        print(f'METADATA_TEST SHAPE : {metadata_test.shape}')
        
        df_eclipsing_raw = df_raw.copy()
        df_eclipsing_raw = df_raw[df_raw['class'].isin(ECLIPSING_CLASS)]
        
        df_eclipsing_train, df_eclipsing_test = train_test_split(df_eclipsing_raw, 
                                                                 test_size= 0.3, random_state= SEED)
        
        print(f'ECLIPSING_RAW SHAPE : {df_eclipsing_raw.shape}')
        print(f'ECLIPSING_TRAIN SHAPE : {df_eclipsing_train.shape}')
        print(f'ECLIPSING_TEST SHAPE : {df_eclipsing_test.shape}')
        
        
        df_intrinsic_raw = df_raw.copy()
        df_intrinsic_raw = df_raw[df_raw['class'].isin(INTRINSIC_CLASS)]
        
        df_intrinsic_train, df_intrinsic_test = train_test_split(df_intrinsic_raw, 
                                                                 test_size= 0.3, random_state= SEED)
        
        print(f'INTRINSIC_RAW SHAPE : {df_intrinsic_raw.shape}')
        print(f'INTRINSIC_TRAIN SHAPE : {df_intrinsic_train.shape}')
        print(f'INTRINSIC_TEST SHAPE : {df_intrinsic_test.shape}')
        
        
        metadata_raw = df_raw.to_csv(self.config.metadata_raw_file_path, index = False)
        metadata_train = metadata_train.to_csv(self.config.metadata_train_file_path, index = False)
        metadata_test = metadata_test.to_csv(self.config.metadata_test_file_path, index = False) 
        
        eclipsing_raw = df_eclipsing_train.to_csv(self.config.eclipsing_raw_file_path, index = False)
        df_eclipsing_train = df_eclipsing_train.to_csv(self.config.eclipsing_train_file_path, index = False) 
        df_eclipsing_test = df_eclipsing_test.to_csv(self.config.eclipsing_test_file_path, index = False) 
        
        df_intrinsic_raw = df_intrinsic_raw.to_csv(self.config.intrinsic_raw_file_path, index = False)
        df_intrinsic_train = df_intrinsic_train.to_csv(self.config.intrinsic_train_file_path, index = False)
        df_intrinsic_test = df_intrinsic_test.to_csv(self.config.intrinsic_test_file_path, index = False)
        
        
        return (self.config.metadata_raw_file_path,
                self.config.metadata_train_file_path,
                self.config.metadata_test_file_path,
                
                self.config.eclipsing_raw_file_path,
                self.config.eclipsing_train_file_path,
                self.config.eclipsing_test_file_path,
                
                self.config.intrinsic_raw_file_path,
                self.config.intrinsic_train_file_path,
                self.config.intrinsic_test_file_path)
        
if __name__ == "__main__":
    di = Data_Inhibition()
    di.data_cleaning_method(df_path=di.config.orginal_file_path)