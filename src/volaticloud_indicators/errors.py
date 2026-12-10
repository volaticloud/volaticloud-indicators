class BuildingBlockError(ValueError):
    """Base class for errors raised by compute()."""


class UnknownBlockError(BuildingBlockError):
    """The block id is not in the catalog."""


class ParameterError(BuildingBlockError):
    """A parameter is unknown, of the wrong type, or outside its bounds."""
