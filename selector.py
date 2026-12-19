"""Selection of the four ideal functions by the least-squares criterion."""

import numpy as np
import pandas as pd

from database import BaseDatabaseHandler
from exceptions import AnalysisError


class FunctionSelector(BaseDatabaseHandler):
    """Chooses, for each training function, the ideal function with the
    smallest sum of squared y-deviations."""

    def fetch_data_from_db(self):
        """Read the training and ideal tables back from SQLite.

        :raises AnalysisError: if the tables cannot be read.
        :return: (training DataFrame, ideal-functions DataFrame)
        """
        try:
            train_df = pd.read_sql_table("training_data", con=self.engine)
            ideal_df = pd.read_sql_table("ideal_functions", con=self.engine)
        except Exception as error:
            raise AnalysisError(f"Could not read data from database: {error}")
        return train_df, ideal_df

    @staticmethod
    def sum_squared_deviation(train_y, ideal_y):    # CHANGED: own method
        """Return the sum of squared differences between two y-columns."""
        return float(np.sum((np.asarray(train_y) - np.asarray(ideal_y)) ** 2))

    def select_best_fits(self, train_df, ideal_df):
        """For each training column, find the ideal column with minimum SSE.

        :return: dict such as {"y1": {"ideal_function": "y13",
                 "sse": 34.08, "max_deviation": 0.499}, ...}
        :raises AnalysisError: if the x-values of the two tables differ.
        """
        if not np.allclose(train_df["x"], ideal_df["x"]):   # CHANGED
            raise AnalysisError("Training and ideal x-values do not match.")

        best_matches = {}
        for train_col in train_df.columns[1:]:
            best_sse, best_func = float("inf"), None
            for ideal_col in ideal_df.columns[1:]:
                sse = self.sum_squared_deviation(train_df[train_col],
                                                 ideal_df[ideal_col])
                if sse < best_sse:
                    best_sse, best_func = sse, ideal_col

            max_dev = float((train_df[train_col]                # CHANGED
                             - ideal_df[best_func]).abs().max())
            best_matches[train_col] = {"ideal_function": best_func,
                                       "sse": best_sse,
                                       "max_deviation": max_dev}
            print(f"{train_col} -> {best_func}  SSE={best_sse:.4f}  "
                  f"max deviation={max_dev:.4f}")
        return best_matches