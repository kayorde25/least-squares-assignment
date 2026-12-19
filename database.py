"""Database access for the least-squares assignment.

BaseDatabaseHandler opens the SQLite database through SQLAlchemy.
DataLoader inherits from it and loads the CSV files into tables.
"""

import pandas as pd
import sqlalchemy as db
from sqlalchemy.exc import SQLAlchemyError

from exceptions import DataValidationError   # CHANGED: imported, not redefined


class BaseDatabaseHandler:
    """Creates the SQLAlchemy engine and connection for a SQLite file.

    Every class that needs the database inherits from this class,
    so the connection code exists in one place only.
    """

    def __init__(self, db_name="assignment.db"):
        """Open the database.

        :param db_name: name of the SQLite file to create or open.
        :raises SQLAlchemyError: if the database cannot be opened.
        """
        try:
            self.engine = db.create_engine(f"sqlite:///{db_name}")
            self.connection = self.engine.connect()
        except SQLAlchemyError as error:
            print(f"Could not open database {db_name}: {error}")
            raise                                   # CHANGED: no longer swallowed

    def close(self):                                # CHANGED: new method
        """Close the connection and release the engine."""
        self.connection.close()
        self.engine.dispose()


class DataLoader(BaseDatabaseHandler):              # CHANGED: renamed
    """Loads the training data and the ideal functions into SQLite."""

    def load_training_data(self, file_path):
        """Load train.csv into the five-column table 'training_data'.

        :param file_path: path to the training CSV file.
        :raises DataValidationError: if the file does not have 5 columns.
        :return: the training data as a DataFrame.
        """
        df = pd.read_csv(file_path)
        if df.shape[1] != 5:
            raise DataValidationError(
                f"Training data needs 5 columns, found {df.shape[1]}")
        df.to_sql("training_data", con=self.engine,
                  if_exists="replace", index=False)
        print("Training table created with 5 columns.")
        return df                                   # CHANGED: returns the data

    def load_ideal_functions(self, file_path):
        """Load ideal.csv into the 51-column table 'ideal_functions'.

        :param file_path: path to the ideal-functions CSV file.
        :raises DataValidationError: if the file does not have 51 columns.
        :return: the ideal functions as a DataFrame.
        """
        df = pd.read_csv(file_path)
        if df.shape[1] != 51:
            raise DataValidationError(
                f"Ideal functions need 51 columns, found {df.shape[1]}")
        df.to_sql("ideal_functions", con=self.engine,
                  if_exists="replace", index=False)
        print("Ideal functions table created with 51 columns.")
        return df