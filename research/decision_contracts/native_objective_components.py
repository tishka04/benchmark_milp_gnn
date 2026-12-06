"""Offline attribution from the original populated Pyomo objective."""
from math import fsum, isclose

from pyomo.environ import value
from pyomo.repn import generate_standard_repn


GROUP = {
    "p_thermal": "thermal_fuel", "v_thermal_startup": "thermal_startup",
    "p_nuclear": "nuclear", "dr_shed_block": "dr",
    "unserved": "ens", "spill_solar": "renewable_spill", "spill_wind": "renewable_spill",
    "h_spill": "hydro_spill", "overgen_spill": "overgen",
    "b_charge": "battery", "b_discharge": "battery",
    "pumped_charge": "pumped", "pumped_discharge": "pumped",
    "net_import": "imports", "net_export": "exports",
}


def objective_components(model):
    # compute_values=False preserves terms for fixed variables.
    flat = generate_standard_repn(model.obj.expr, compute_values=False)
    assert flat.is_linear()
    data = {component: [] for component in GROUP.values()}
    data["constant"] = [float(value(flat.constant))]
    for coeff, var in zip(flat.linear_coefs, flat.linear_vars):
        data[GROUP[var.parent_component().local_name]].append(float(value(coeff) * value(var)))
    totals = {k: fsum(v) for k, v in data.items()}
    assert isclose(fsum(totals.values()), value(model.obj), abs_tol=1.e-4, rel_tol=1.e-9)
    return totals
