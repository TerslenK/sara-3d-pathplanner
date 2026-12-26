"""6-DOF and 3-DOF Fossen AUV physics: hydrodynamics, actuators, surface, and payload."""

from sara_sim.physics.actuators import (
    ActuatorModel,
    FinGeometry,
    compute_fin_geometries,
    symmetric_elevator_fins_rad,
)
from sara_sim.physics.cad_mesh import (
    CadHullAnalysis,
    analyze_stl_hull,
    apply_cad_hull_to_vehicle,
    parse_stl_bytes,
)
from sara_sim.physics.environment import EnvironmentModel
from sara_sim.physics.hydrodynamics import (
    CsvCfdHydrodynamics,
    HydrodynamicProvider,
    MyringRemusHydrodynamics,
    build_hydrodynamic_provider,
    myring_radius_m,
)
from sara_sim.physics.payload import PayloadModel
from sara_sim.physics.plant_3dof import IDX_3DOF, Plant3DOF
from sara_sim.physics.plant_6dof import Plant6DOF, coriolis_matrix_from_inertia, rigid_body_inertia
from sara_sim.physics.surface import FreeSurfaceModel, SurfaceMetrics

__all__ = [
    "IDX_3DOF",
    "ActuatorModel",
    "CadHullAnalysis",
    "CsvCfdHydrodynamics",
    "EnvironmentModel",
    "FinGeometry",
    "FreeSurfaceModel",
    "HydrodynamicProvider",
    "MyringRemusHydrodynamics",
    "PayloadModel",
    "Plant3DOF",
    "Plant6DOF",
    "SurfaceMetrics",
    "analyze_stl_hull",
    "apply_cad_hull_to_vehicle",
    "build_hydrodynamic_provider",
    "compute_fin_geometries",
    "coriolis_matrix_from_inertia",
    "myring_radius_m",
    "parse_stl_bytes",
    "rigid_body_inertia",
    "symmetric_elevator_fins_rad",
]
