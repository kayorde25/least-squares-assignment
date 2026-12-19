"""Custom exceptions for the least-squares assignment.

All errors raised on purpose by this program inherit from
AssignmentError, so a caller can catch them all in one place.
"""


class AssignmentError(Exception):
    """Base class for all errors raised by this program."""
    pass


class DataValidationError(AssignmentError):
    """Raised when an input file does not have the expected structure,
    for example a training file without exactly five columns."""
    pass


class AnalysisError(AssignmentError):
    """Raised when function selection or test-data mapping cannot be
    carried out, for example because required data is missing."""
    pass