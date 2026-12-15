""" spinnystar: a stellar angular momentum evolution model assuming solid-body rotation """

from .star import SpinnyStar

from .utils import (
    StarPresets, 
    EvolutionPresets,
    STAR_OUTPUTS,
    MODEL_KEYS,  
    sequence_evolution, 
    cluster_evolution,
    load_reference_stars,
    save_rtrk,
    save_gyro,
)

from .plots import (
    plot_rotation_vs_age,
    plot_rotational_contributions,
    plot_gyrochrones,
    SpinnyDominance,
    SpinnyContributionsNormalized,
    plot_reference_gyrochrones,
)

from .stats import (
    solar_wind_calibration,
    chi2_staged_fit
)
__version__ = "0.1.0"

__all__ = [
    "SpinnyStar",
    "StarPresets", 
    "EvolutionPresets", 
    "STAR_OUTPUTS",
    "MODEL_KEYS",  
    "sequence_evolution", 
    "cluster_evolution",
    "load_reference_stars",
    "plot_rotation_vs_age",
    "plot_rotational_contributions",
    "plot_gyrochrones",
    "SpinnyDominance",
    "SpinnyContributionsNormalized",
    "plot_reference_gyrochrones",
    "solar_wind_calibration",
    "chi2_staged_fit",
    "save_rtrk",
    "save_gyro",
]
