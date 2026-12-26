# SARA CFD Polar CSV Specification (ANSYS Fluent / Star-CCM+ / OpenFOAM)

Give this guide to the mechanical/CFD team so their simulation exports plug straight into SARA's `csv_cfd_table` hydrodynamic provider without code changes.

## Reference Quantities & Sign Conventions (TEKNOFEST 2027 NED Body Frame)
- **Body axes:** $+x_b$ nose forward, $+y_b$ starboard, $+z_b$ down. Moment origin at $C_G$.
- **Reference area:** Frontal area $A_f = \frac{\pi}{4} D_{\max}^2$.
- **Reference length:** Total hull length $L$.
- **Angles:**
  - Angle of attack $\alpha = \text{atan2}(w, |u|)$ (positive $\alpha$: flow coming from underneath the nose, i.e., vehicle sinking with $w > 0$).
  - Sideslip angle $\beta = \text{atan2}(v, \sqrt{u^2 + w^2})$ (positive $\beta$: flow coming from starboard, $v > 0$).
- **Coefficients** (normalized by $q A_f$ for forces and $q A_f L$ for moments):
  - `C_D`: Drag opposing flow ($> 0$).
  - `C_L`: Heave/vertical opposing force coefficient (positive resists $+w$).
  - `C_Y`: Lateral side-force coefficient along $+y_b$ (negative opposes $+v$).
  - `C_K`, `C_M`, `C_N`: Roll ($+K$), Pitch ($+M$, nose-up), Yaw ($+N$, nose-starboard) moment coefficients.

## Enabling Your CFD Table in a Vehicle YAML
```yaml
hydrodynamics:
  provider: "csv_cfd_table"
  includes_neutral_fins: false   # true if CAD mesh in CFD already had neutral tail fins
  csv_cfd_table_path: "configs/cfd/my_sara_cfd.csv"
```
See `configs/cfd/cfd_2d_template.csv` for a valid 2D $(\alpha, \beta)$ table.
