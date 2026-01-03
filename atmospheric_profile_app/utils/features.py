import numpy as np
from physics.stability import stability_proxy

SURFACE_ROUGHNESS = {
    "open": 0.1,
    "trees": 0.5,
    "urban": 0.9
}

def build_features(heights, wind_speeds, temp_gradient, surface):
    features = []
    roughness = SURFACE_ROUGHNESS[surface]

    for z, v in zip(heights, wind_speeds):
        features.append([
            z,
            v,
            roughness,
            stability_proxy(temp_gradient, v)
        ])

    return np.array(features)
