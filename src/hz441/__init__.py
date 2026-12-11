"""441Hz: a slightly sharp music explorer. Places every moment of every song of a library in shared spaces of how
music sounds, and lets you look, listen and walk through them. (One hertz above concert pitch.)"""

NAME = "441Hz"
SUBTITLE = "A slightly sharp music explorer"
SLUG = "441hz"              # the command, the data folder and the settings' organisation

from .config import FeatureConfig  # noqa: E402 - after the names, which config uses
from .project import Project

__all__ = ["FeatureConfig", "Project"]
__version__ = "0.1.0"
