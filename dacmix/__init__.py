"""Mixture adsorption models and an equilibrium TVSA cycle for humid direct air capture."""

GASES = ("CO2", "H2O", "N2", "O2", "Ar")
INERTS = ("N2", "O2", "Ar")
MATERIALS = ("CALF-20", "KAUST-7", "KEN-KENVOR", "MOF-303", "Mg-MOF-74", "SIFSIX-3-Ni", "UiO-66")

SELECTED = {
    "CALF-20": "RAST",
    "KAUST-7": "PINN-IAST",
    "KEN-KENVOR": "RAST",
    "MOF-303": "PINN-IAST",
    "Mg-MOF-74": "PINN-VST",
    "SIFSIX-3-Ni": "IAST",
    "UiO-66": "IAST",
}
