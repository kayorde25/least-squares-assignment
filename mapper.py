"""Mapping of test points to the four chosen ideal functions."""

import math
import pandas as pd

from database import BaseDatabaseHandler
from exceptions import AnalysisError


class TestDataMapper(BaseDatabaseHandler):
    """Assigns each test point to a chosen ideal function if its deviation
    is within the largest training deviation multiplied by sqrt(2)."""

    def __init__(self, best_matches, ideal_df, db_name="assignment.db"):
        """Store the chosen functions and their thresholds.

        :param best_matches: output of FunctionSelector.select_best_fits.
        :param ideal_df: the 51-column ideal-functions DataFrame.
        :raises AnalysisError: if no chosen functions are given.
        """
        super().__init__(db_name)
        if not best_matches:
            raise AnalysisError("No chosen ideal functions were given.")
        self.ideal_by_x = ideal_df.set_index(ideal_df["x"].round(1))

        self.thresholds = {}
        for info in best_matches.values():
            name = info["ideal_function"]
            self.thresholds[name] = info["max_deviation"] * math.sqrt(2)

    def map_point(self, x, y):
        """Map one test point.

        The point is compared with all four chosen functions. It is
        accepted by a function if its deviation does not exceed that
        function's threshold. If several accept it, the one with the
        smallest deviation is used.

        :return: (x, y, deviation, function name), or None if no
                 function accepts the point.
        """
        x_key = round(x, 1)
        if x_key not in self.ideal_by_x.index:
            return None

        candidates = []
        for name, threshold in self.thresholds.items():
            ideal_y = self.ideal_by_x.at[x_key, name]
            deviation = abs(y - ideal_y)
            if deviation <= threshold:
                candidates.append((deviation, name))

        if not candidates:
            return None
        deviation, name = min(candidates)
        return (x, y, deviation, name)

    def process_file(self, file_path):
        """Read the test CSV line by line and map every point.

        :param file_path: path to the test CSV file.
        :return: DataFrame of mapped points only (4 columns).
        """
        rows = []
        with open(file_path, "r") as test_file:
            next(test_file)                       # skip header line
            for line in test_file:
                parts = line.strip().split(",")
                if len(parts) != 2:
                    continue
                try:
                    x, y = float(parts[0]), float(parts[1])
                except ValueError:
                    print(f"Skipped unreadable line: {line.strip()}")
                    continue
                result = self.map_point(x, y)
                if result is not None:
                    rows.append(result)
        return pd.DataFrame(rows, columns=["x", "y", "delta_y",
                                           "ideal_function"])

    def save_results(self, results_df):
        """Write the mapped points to the 'test_data_mapping' table."""
        results_df.to_sql("test_data_mapping", con=self.engine,
                          if_exists="replace", index=False)
        print(f"Saved {len(results_df)} mapped test points.")