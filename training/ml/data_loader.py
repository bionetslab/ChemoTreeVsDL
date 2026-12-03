"""
Data loading and processing module for ML/NN training.
"""

import pickle
from pathlib import Path
from re import sub
from types import SimpleNamespace
from typing import Tuple, Optional, Any, List

import pandas as pd
from utils.preprocessing_utils import fit_transform_gender, oversample_minority_with_groups
from preprocessing.ml_feature_matrix_builder import FeatureExtractorFactory
from utils.io_utils import load_pickle, save_pickle, fold_file
from training.ts.extractor import ExtractorTrain
from training.ts.logger import Logger


class DataLoader:
    """Handles data loading and processing for machine learning models."""
    
    def __init__(self, 
                 target_cohort: str,
                 feature_combination_method: str,
                 training_data_type: str,
                 feature_selection_boolen: bool,
                 oversampling_method: str,
                 saved_data_path: str,
                 paths: Any,
                 feat_type: str = 'VMD',
                 agg_interval: int = 24,
                 days_before_discharge: int = 14,
                 logger: Optional[Logger] = None,
                 label: str = 'label'):
        """
        Initialize the data loader.
        
        Args:
            target_cohort: Name of the target cohort
            feature_combination_method: Method for combining features
            training_data_type: Type of training data
            feature_selection_boolen: Whether to apply feature selection
            oversampling_method: Method for oversampling
            saved_data_path: Path to saved data
            paths: Path configuration object
            feat_type: Feature type ('V', 'M', 'D', 'VD', 'VM', 'MD', 'VMD')
            agg_interval: Aggregation interval in hours (default: 24)
        """
        self.target_cohort = target_cohort
        self.feature_combination_method = feature_combination_method
        self.training_data_type = training_data_type
        self.feature_selection_boolen = feature_selection_boolen
        self.oversampling_method = oversampling_method
        self.saved_data_path = saved_data_path
        self.paths = paths
        self.feat_type = feat_type
        self.agg_interval = agg_interval
        self.days_before_discharge = days_before_discharge
        self.logger = logger if logger is not None else Logger()
        self.log = self.logger.write
        self.labs = None
        self.cohort = None
        self.label = label

        self.feature_extractor_type = 'timeseries'
        
        # Initialize feature extractor
        self.feature_extractor = FeatureExtractorFactory.create_extractor(self.feature_extractor_type)
    

    def load_and_process_data(self, fold: int, load_training_data_boolen: bool = False) -> Optional[Tuple]:
        """
        Load and process training data for a specific fold.
        
        Args:
            fold: Fold number for cross-validation
            load_training_data_boolen: Whether to load pre-saved data
            
        Returns:
            Tuple of (X_train, Y_train, X_test, Y_test, X_val, Y_val, subj_ids_train)
        """
        # other target column: matrices always rebuilt (in memory, not saved)
        if load_training_data_boolen and self.label == 'label':
            return self._load_pre_saved_data(fold)
        else:
            return self._extract_and_process_data(fold)
    
    def _load_pre_saved_data(self, fold: int) -> Optional[Tuple]:
        """Load previously saved training data."""
        self.log("Loading previously saved training data...")
        base = self.paths.training
        x_train_path = fold_file(base, 'X_train', fold)

        if not x_train_path.exists():
            self.log(f'Training data not found: {x_train_path}')
            return None
        # Load all pre-saved data
        X_train = load_pickle(fold_file(base, 'X_train', fold))
        Y_train = load_pickle(fold_file(base, 'Y_train', fold))
        X_test = load_pickle(fold_file(base, 'X_test', fold))
        Y_test = load_pickle(fold_file(base, 'Y_test', fold))
        X_val = load_pickle(fold_file(base, 'X_val', fold))
        Y_val = load_pickle(fold_file(base, 'Y_val', fold))
        subj_ids_train = load_pickle(fold_file(base, 'Sub_train', fold))
        subj_ids_val = load_pickle(fold_file(base, 'Sub_val', fold))
        
        return (X_train, Y_train, X_test, Y_test, X_val, Y_val, subj_ids_train, subj_ids_val)

    def _load_labs(self):
        if self.labs is None:
            extractor = ExtractorTrain(SimpleNamespace(dataset=Path(self.saved_data_path).name, cohort=self.target_cohort, days_before_discharge=self.days_before_discharge, logger=self.logger))
            labs = pd.read_csv(extractor.data_path, usecols=['hadm_id', 'itemid', 'value', 'minute'])
            labs['bin'] = labs['minute'] // (60 * self.agg_interval)
            labs = labs[labs['bin'] >= 0]
            self.labs = labs.groupby(['hadm_id', 'itemid', 'bin'])['value'].mean().reset_index()
            self.cohort = (pd.read_csv(extractor.cohort_path, usecols=['hadm_id', 'age', 'gender', self.label])
                           .rename(columns={self.label: 'label'}).set_index('hadm_id'))

    def _extract_and_process_data(self, fold: int) -> Tuple:
        """Extract and process fresh data from folds."""
        # Load fold data
        fold_path = self.paths.folds / f'fold_{fold}.pkl'
        if not fold_path.exists():
            raise FileNotFoundError(f"{fold_path} not found. Run: python -m preprocessing.create_cv_folds --dataset {Path(self.saved_data_path).name} --cohorts {self.target_cohort}")
        with open(fold_path, 'rb') as f:
            train_ids, val_ids, test_ids = pickle.load(f)
        self._load_labs()

        self.log(f'Feature extractor type: {self.feature_extractor_type}')
        self.log(f'Feature type: {self.feat_type}')
        if self.feature_selection_boolen:
            self.log(f'Feature selection applied (Top 100 features in cancer chemo cohort), Threshold: 100')
        # Extract features and labels for training split first (to get itemids and bins)
        X_train, Y_train, subj_ids_train, hadm_ids_train, train_itemids, train_bins = self._extract_data_split(train_ids, "training", fold)
        # Extract features for test and val splits using training itemids and bins
        X_test, Y_test, subj_ids_test, hadm_ids_test = self._extract_data_split(test_ids, "test", fold, itemids=train_itemids, bins=train_bins)
        X_val, Y_val, subj_ids_val, hadm_ids_val = self._extract_data_split(val_ids, "validation", fold, itemids=train_itemids, bins=train_bins)
        
        
        # Display dataset information
        #self._display_dataset_info(X_train, Y_train, X_test, Y_test, X_val, Y_val)
        
        # Apply oversampling if needed
        #if self.oversampling_method == 'minority':
        #    X_train, Y_train, subj_ids_train = self._apply_minority_oversampling(X_train, Y_train, subj_ids_train)
        
        # Validate data for leakage
        self._validate_data_leakage(train_ids, test_ids)
        self._validate_data_leakage(val_ids, test_ids)
        
        # Apply gender transformation if needed
        if "DEMO" in self.training_data_type:
            X_train, X_test, X_val = fit_transform_gender(X_train, X_test, X_val)

        # Save processed data AFTER all transformations (default label only: saved matrices hold the default label)
        if self.label == 'label':
            self._save_processed_data(X_train, Y_train, X_test, Y_test, X_val, Y_val, subj_ids_train, subj_ids_val, fold)
        
        return X_train, Y_train, X_test, Y_test, X_val, Y_val, subj_ids_train, subj_ids_val
    
    def _extract_data_split(self, ids, split_name: str, fold: int, itemids=None, bins=None):
        """Extract data for a specific split (train/test/val)."""
        #print(f'Extracting {split_name} data using {self.feature_extractor_type} extractor.')
        #print(f'Feature type: {self.feat_type}')
        
        result = self.feature_extractor.extract_features(
            target_cohort=self.target_cohort,
            ids=ids,
            feature_combination_method=self.feature_combination_method,
            training_data_types=self.training_data_type,
            fold=fold,
            feature_threshold=self.feature_selection_boolen,
            saved_data_path=self.saved_data_path,
            feat_type=self.feat_type,
            agg_interval=self.agg_interval,
            itemids=itemids,
            bins=bins,
            labs=self.labs,
            cohort=self.cohort
        )
        
        return result
    
    def _display_dataset_info(self, X_train, Y_train, X_test, Y_test, X_val, Y_val):
        """Display information about the dataset."""
        self.log(f'Dataset sizes - Train: {len(Y_train)}, Test: {len(Y_test)}, Validation: {len(Y_val)}')
        # Data loading completed
        self.log(f'Training data shape: {X_train.shape}')
        self.log('Training data preview:\n' + X_train.head().to_string())
    
    
    def _validate_data_leakage(self, train_ids, test_ids):
        """Validate that there's no data leakage between train and test sets."""
        train_patients = set(train_ids[:, 0])
        test_patients = set(test_ids[:, 0])
        train_admissions = set(train_ids[:, 1])
        test_admissions = set(test_ids[:, 1])
        
        if train_patients.intersection(test_patients):
            self.log('WARNING: There are common patients in test and train sets!')

        if train_admissions.intersection(test_admissions):
            self.log('WARNING: There are common admissions in test and train sets!')
    
    def _save_processed_data(self, X_train, Y_train, X_test, Y_test, X_val, Y_val, subj_ids_train, subj_ids_val, fold):
        """Save processed data for future use."""
        base = self.paths.training
        save_pickle(X_train, fold_file(base, 'X_train', fold))
        save_pickle(Y_train, fold_file(base, 'Y_train', fold))
        save_pickle(X_test, fold_file(base, 'X_test', fold))
        save_pickle(Y_test, fold_file(base, 'Y_test', fold))
        save_pickle(X_val, fold_file(base, 'X_val', fold))
        save_pickle(Y_val, fold_file(base, 'Y_val', fold))
        save_pickle(subj_ids_train, fold_file(base, 'Sub_train', fold))
        save_pickle(subj_ids_val, fold_file(base, 'Sub_val', fold))


# Convenience function for backward compatibility
def load_and_process_data(target_cohort: str,
                         feature_combination_method: str,
                         training_data_type: str,
                         feature_selection_boolen: bool,
                         oversampling_method: str,
                         saved_data_path: str,
                         paths: Any,
                         fold: int,
                         load_training_data_boolen: bool = False,
                         feat_type: str = 'VMD') -> Optional[Tuple]:
    """
    Convenience function for loading and processing data.
    
    This function creates a DataLoader instance and calls load_and_process_data.
    Useful for backward compatibility or when you don't need to reuse the loader.
    
    Args:
        feat_type: Feature type ('V', 'M', 'D', 'VD', 'VM', 'MD', 'VMD')
    """
    loader = DataLoader(
        target_cohort=target_cohort,
        feature_combination_method=feature_combination_method,
        training_data_type=training_data_type,
        feature_selection_boolen=feature_selection_boolen,
        oversampling_method=oversampling_method,
        saved_data_path=saved_data_path,
        paths=paths,
        feat_type=feat_type
    )
    
    return loader.load_and_process_data(fold, load_training_data_boolen)
