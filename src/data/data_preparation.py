from pathlib import Path

import pandas as pd


class DataPreparation:
    """
    Handles dataset loading, target generation, and data preparation
    for the earthquake impact classification project.
    """

    def __init__(self, dataset_path, feature_columns=None):
        
        self.dataset_path = Path(dataset_path)

        self.feature_columns = feature_columns or [
            "Latitude",
            "Longitude",
            "Earthquake Magnitude",
            "Depth (km)"
        ]

        self.target_column = "Impact Score Category"
        self.source_target_column = "Impact Score"
        self.class_labels = ["Low", "Moderate", "High"]

        self.dataset = None
        self.X = None
        self.y = None
        self.tertile_edges = None



    def load_dataset(self):
        """
        Load the CSV dataset specified during initialization.
        """

        if not self.dataset_path.exists():
            
            raise FileNotFoundError(
                
                f"Dataset not found: {self.dataset_path}"
            )

        self.dataset = pd.read_csv(self.dataset_path)
        
        return self.dataset



    def create_target_variable(self, df=None):
        """
        Create 'Impact Score Category' using tertile classification.

        Impact Score is divided into three equal-frequency categories:
        Low, Moderate, and High.
        """

        if df is None:
        
            if self.dataset is None:
        
                raise ValueError(
        
                    "No dataset loaded. Call load_dataset() first."
                )
            df = self.dataset

        df = df.copy()

        ## apply the tertile boudaries qcut(q=3)
        ## https://www.w3resource.com/pandas/qcut.php
        df[self.target_column], self.tertile_edges = pd.qcut(
            df[self.source_target_column],
            q=3,
            labels=self.class_labels,
            retbins=True
        )

        self.display_tertile_boundaries()
        self.dataset = df

        return df



    def display_tertile_boundaries(self):
        """
        Display the calculated Impact Score tertile boundaries.
        """
        
        if self.tertile_edges is None:
        
            raise ValueError(
        
                "Tertile boundaries are unavailable. "
                "Call create_target_variable() first."
            )

        print("\nImpact Score Tertile Boundaries")
        print("-" * 40)
        print(
            f"Low       : {self.tertile_edges[0]:.1f} to "
            f"{self.tertile_edges[1]:.1f}"
        )
        print(
            f"Moderate  : {self.tertile_edges[1]:.1f} to "
            f"{self.tertile_edges[2]:.1f}"
        )
        print(
            f"High      : {self.tertile_edges[2]:.1f} to "
            f"{self.tertile_edges[3]:.1f}"
        )

    def prepare_data(self, df=None):
        """
        Prepare predictor features (X) and target labels (y).

        Missing records are removed from the predictors and target.
        Impact Score is not included among the predictor features.
        """
        
        if df is None:
        
            if self.dataset is None:
        
                self.load_dataset()
            df = self.dataset

        df = self.create_target_variable(df)

        X = df[self.feature_columns].copy()
        y = df[self.target_column].copy()

        valid_records = X.notna().all(axis=1) & y.notna()

        ## features
        self.X = X.loc[valid_records]
        ## target
        self.y = y.loc[valid_records]

        self.display_dataset_info()
        return self.X, self.y



    def display_dataset_info(self):
        """
        Display information about the prepared dataset.
        """
        
        if self.X is None or self.y is None:
        
            raise ValueError(
        
                "Data has not been prepared. Call prepare_data() first."
            )

        print("\nDataset Information")
        print("-" * 40)
        print(f"Total valid records  : {len(self.X)}")
        print(f"Features             : {len(self.feature_columns)}")
        print(f"Target classes       : {self.y.nunique()}")

        print("\nRecords per Impact Score Category")
        print("-" * 60)

        category_counts = self.y.value_counts(sort=False).reindex(
            self.class_labels,
            fill_value=0
        )

        for category, count in category_counts.items():
        
            percentage = (
        
                (count / len(self.y)) * 100
                if len(self.y) else 0
            )
        
            print(
        
                f"{category:<10}: {count:>8,} records "
                f"({percentage:>6.2f}%)"
            )

        # display data coverage
        print("\n")
        print("-" * 50)
        dates = pd.to_datetime(self.dataset["Date"], format="%Y-%m-%d")
        impact_scores = self.dataset["Impact Score"]
        depth = self.dataset["Depth (km)"]
        print(f"Date coverage       : {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}")
        print(f"Impact Score range  : {impact_scores.min():,} to {impact_scores.max():,}")
        print(f"Depth (km) Range    : {depth.min():,} to {depth.max():,}")
    
        print("--"*40)


    def get_features(self):
        """
        Return the prepared predictor features.
        """
        
        if self.X is None:
            raise ValueError("Call prepare_data() before get_features().")
        
        return self.X

    def get_target(self):
        """Return the prepared target labels."""
        if self.y is None:
            raise ValueError("Call prepare_data() before get_target().")
        return self.y
