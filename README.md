\# Least-squares selection of ideal functions



DLMDSPWP01 Programming with Python, IU International University.



The program chooses, for each of four training functions, the ideal function

(out of 50) with the smallest sum of squared deviations. It then maps each

test point to one of the four chosen functions if its deviation does not

exceed the largest training deviation multiplied by sqrt(2). All data is

stored in SQLite via SQLAlchemy and visualised with Bokeh.



\## Run



&#x20;   python -m venv .venv

&#x20;   .venv\\Scripts\\activate          (Windows)

&#x20;   pip install -r requirements.txt

&#x20;   python main.py                  creates assignment.db and results.html

&#x20;   python -m unittest -v           runs the 14 unit tests



\## Files



| File | Purpose |

| --- | --- |

| exceptions.py | User-defined exceptions (AssignmentError family) |

| database.py | BaseDatabaseHandler (parent) and DataLoader |

| selector.py | FunctionSelector: least-squares choice |

| mapper.py | TestDataMapper: sqrt(2) mapping rule |

| visualise.py | Bokeh plots |

| main.py | Runs the whole program |

| tests/ | Unit tests |

| data/ | train.csv, ideal.csv, test.csv |

