import numpy as np

ROUGHNESS_ALPHA = {
    "open": 0.14,
    "trees": 0.28,
    "urban": 0.38
}

def wind_speed_profile(v_ref, z_ref, heights, surface):
    alpha = ROUGHNESS_ALPHA[surface]
    return v_ref * (heights / z_ref) ** alpha
