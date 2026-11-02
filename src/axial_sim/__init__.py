"""axial-sim: the flu-season simulator from axial, as a standalone package."""
__version__ = "0.1.0"

from axial_sim.api import Seasons, generate, populations  # noqa: E402
from axial_sim.priors import PRIORS  # noqa: E402

__all__ = ["generate", "Seasons", "populations", "PRIORS", "__version__"]
