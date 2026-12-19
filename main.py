"""Run the whole assignment: load, select, map, save and plot.

Usage:  python main.py
"""

import pandas as pd

from database import DataLoader
from exceptions import AssignmentError
from mapper import TestDataMapper
from selector import FunctionSelector
from visualise import create_plots

DB_NAME = "assignment.db"
TRAIN_FILE = "data/train.csv"
IDEAL_FILE = "data/ideal.csv"
TEST_FILE = "data/test.csv"


def main():
    """Run each stage of the program in order."""
    loader = DataLoader(DB_NAME)
    loader.load_training_data(TRAIN_FILE)
    loader.load_ideal_functions(IDEAL_FILE)
    loader.close()

    selector = FunctionSelector(DB_NAME)
    train_df, ideal_df = selector.fetch_data_from_db()
    best_matches = selector.select_best_fits(train_df, ideal_df)
    selector.close()

    mapper = TestDataMapper(best_matches, ideal_df, DB_NAME)
    results_df = mapper.process_file(TEST_FILE)
    mapper.save_results(results_df)
    mapper.close()

    print(f"{len(results_df)} of {len(pd.read_csv(TEST_FILE))} "
          "test points were mapped.")
    print(results_df["ideal_function"].value_counts().to_string())

    create_plots(train_df, ideal_df, pd.read_csv(TEST_FILE),
                 results_df, best_matches)


if __name__ == "__main__":
    try:
        main()
    except AssignmentError as error:
        print(f"Program stopped: {error}")
    except FileNotFoundError as error:
        print(f"Input file not found: {error.filename}")