"""Unit tests for the least-squares assignment.

Every test imports and calls the program's own classes, so a change
to the program that breaks its behaviour makes a test fail.

Run from the project folder with:  python -m unittest -v
"""

import math
import os
import shutil
import tempfile
import unittest

import pandas as pd
from sqlalchemy.engine import Engine

from database import BaseDatabaseHandler, DataLoader
from exceptions import AnalysisError, AssignmentError, DataValidationError
from mapper import TestDataMapper
from selector import FunctionSelector


class TempDatabaseTestCase(unittest.TestCase):
    """Gives every test its own empty folder and database file."""

    def setUp(self):
        """Create a temporary folder and a database path inside it."""
        self.folder = tempfile.mkdtemp()
        self.db_name = os.path.join(self.folder, "test.db")
        self.handlers = []

    def tearDown(self):
        """Close every handler opened by the test, then delete the folder."""
        for handler in self.handlers:
            handler.close()
        shutil.rmtree(self.folder, ignore_errors=True)

    def open(self, cls, *args):
        """Create a handler of class cls and remember it for clean-up."""
        handler = cls(*args, db_name=self.db_name) if args else cls(self.db_name)
        self.handlers.append(handler)
        return handler

    def write_csv(self, name, frame):
        """Save a DataFrame as a CSV file in the temporary folder."""
        path = os.path.join(self.folder, name)
        frame.to_csv(path, index=False)
        return path


class TestExceptions(unittest.TestCase):
    """The user-defined exceptions form one family."""

    def test_custom_errors_inherit_from_assignment_error(self):
        """Both specific errors can be caught as AssignmentError."""
        self.assertTrue(issubclass(DataValidationError, AssignmentError))
        self.assertTrue(issubclass(AnalysisError, AssignmentError))


class TestDatabase(TempDatabaseTestCase):
    """Loading the CSV files into SQLite."""

    def test_inheritance_gives_child_an_engine(self):
        """DataLoader gets its engine from BaseDatabaseHandler."""
        loader = self.open(DataLoader)
        self.assertIsInstance(loader, BaseDatabaseHandler)
        self.assertIsInstance(loader.engine, Engine)

    def test_training_table_has_five_columns(self):
        """A valid training file is stored with 5 columns."""
        path = self.write_csv("train.csv", pd.DataFrame(
            {"x": [0.0, 0.1], "y1": [1, 2], "y2": [1, 2],
             "y3": [1, 2], "y4": [1, 2]}))
        loader = self.open(DataLoader)
        loader.load_training_data(path)
        stored = pd.read_sql_table("training_data", con=loader.engine)
        self.assertEqual(stored.shape[1], 5)

    def test_wrong_training_shape_raises_error(self):
        """A training file with 3 columns raises DataValidationError."""
        path = self.write_csv("bad.csv", pd.DataFrame(
            {"x": [0.0], "y1": [1], "y2": [1]}))
        loader = self.open(DataLoader)
        with self.assertRaises(DataValidationError):
            loader.load_training_data(path)

    def test_wrong_ideal_shape_raises_error(self):
        """An ideal-functions file without 51 columns raises an error."""
        path = self.write_csv("bad_ideal.csv", pd.DataFrame(
            {"x": [0.0], "y1": [1]}))
        loader = self.open(DataLoader)
        with self.assertRaises(DataValidationError):
            loader.load_ideal_functions(path)


class TestFunctionSelector(TempDatabaseTestCase):
    """The least-squares selection."""

    def test_sum_squared_deviation(self):
        """(1-0)^2 + (2-0)^2 + (3-1)^2 = 1 + 4 + 4 = 9."""
        self.assertAlmostEqual(
            FunctionSelector.sum_squared_deviation([1, 2, 3], [0, 0, 1]), 9.0)

    def test_selects_closest_ideal_function(self):
        """The ideal function nearest to the training data is chosen."""
        x = [0.0, 0.1, 0.2]
        train = pd.DataFrame({"x": x, "y1": [1.0, 2.0, 3.0]})
        ideal = pd.DataFrame({"x": x,
                              "y1": [10.0, 10.0, 10.0],
                              "y2": [1.1, 2.0, 2.9]})
        selector = self.open(FunctionSelector)
        result = selector.select_best_fits(train, ideal)
        self.assertEqual(result["y1"]["ideal_function"], "y2")
        self.assertAlmostEqual(result["y1"]["max_deviation"], 0.1)

    def test_mismatched_x_values_raise_error(self):
        """Tables with different x-values cannot be compared."""
        train = pd.DataFrame({"x": [0.0, 0.1], "y1": [1.0, 2.0]})
        ideal = pd.DataFrame({"x": [5.0, 5.1], "y1": [1.0, 2.0]})
        selector = self.open(FunctionSelector)
        with self.assertRaises(AnalysisError):
            selector.select_best_fits(train, ideal)


class TestTestDataMapper(TempDatabaseTestCase):
    """The sqrt(2) mapping rule.

    Two chosen functions are used, both with a largest training deviation
    of 1.0, so each threshold is sqrt(2), about 1.414.
    """

    def make_mapper(self):
        """Build a mapper with two flat ideal functions at y=0 and y=2."""
        ideal = pd.DataFrame({"x": [1.0, 2.0],
                              "y5": [0.0, 0.0],
                              "y9": [2.0, 2.0]})
        best = {"y1": {"ideal_function": "y5", "sse": 0, "max_deviation": 1.0},
                "y2": {"ideal_function": "y9", "sse": 0, "max_deviation": 1.0}}
        return self.open(TestDataMapper, best, ideal)

    def test_threshold_is_max_deviation_times_sqrt2(self):
        """The stored threshold equals 1.0 x sqrt(2)."""
        mapper = self.make_mapper()
        self.assertAlmostEqual(mapper.thresholds["y5"], math.sqrt(2))

    def test_point_inside_threshold_is_mapped(self):
        """y = 0.3 is 0.3 from y5 and 1.7 from y9, so it maps to y5."""
        result = self.make_mapper().map_point(1.0, 0.3)
        self.assertEqual(result[3], "y5")
        self.assertAlmostEqual(result[2], 0.3)

    def test_point_outside_all_thresholds_is_rejected(self):
        """y = 5.0 is more than 1.414 from both functions."""
        self.assertIsNone(self.make_mapper().map_point(1.0, 5.0))

    def test_smallest_deviation_wins_when_both_accept(self):
        """y = 1.2 is accepted by both; y9 is closer (0.8 vs 1.2)."""
        result = self.make_mapper().map_point(2.0, 1.2)
        self.assertEqual(result[3], "y9")

    def test_unknown_x_is_not_mapped(self):
        """An x-value that is not in the ideal table cannot be mapped."""
        self.assertIsNone(self.make_mapper().map_point(7.5, 0.0))

    def test_empty_matches_raise_error(self):
        """The mapper refuses to start without chosen functions."""
        with self.assertRaises(AnalysisError):
            self.open(TestDataMapper, {}, pd.DataFrame({"x": [1.0]}))


if __name__ == "__main__":
    unittest.main()
