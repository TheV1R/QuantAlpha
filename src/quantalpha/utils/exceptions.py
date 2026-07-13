"""Custom exceptions used across QuantAlpha."""


class QuantAlphaError(Exception):
    """Base exception for all QuantAlpha-specific errors."""


class DataLoadingError(QuantAlphaError):
    """Raised when market data cannot be loaded or standardized."""


class DataValidationError(QuantAlphaError):
    """Raised when market data violates the data contract."""


class EmptyDataError(DataValidationError):
    """Raised when an empty dataset is provided."""


class MissingColumnError(DataValidationError):
    """Raised when required columns are missing."""


class InvalidDataTypeError(DataValidationError):
    """Raised when columns contain invalid data types."""


class MissingValueError(DataValidationError):
    """Raised when required fields contain missing values."""


class DuplicateObservationError(DataValidationError):
    """Raised when duplicate date-symbol observations exist."""
        