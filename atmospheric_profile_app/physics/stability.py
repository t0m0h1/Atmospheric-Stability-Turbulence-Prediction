def stability_proxy(temp_gradient, wind_speed):
    return temp_gradient / max(wind_speed, 0.1)
