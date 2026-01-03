import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from flask import Flask, render_template, request

from physics.wind_profile import wind_speed_profile
from utils.features import build_features

app = Flask(__name__)

with open("model/turbulence_model.pkl", "rb") as f:
    turb_model = pickle.load(f)

with open("model/source_model.pkl", "rb") as f:
    src_model = pickle.load(f)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        v_ref = float(request.form["wind_speed"])
        surface = request.form["surface"]
        temp_grad = float(request.form["temp_gradient"])
        max_height = int(request.form["max_height"])

        heights = np.linspace(1, max_height, max_height)
        wind_profile = wind_speed_profile(v_ref, 10, heights, surface)

        X = build_features(heights, wind_profile, temp_grad, surface)
        turbulence = turb_model.predict(X)
        sources = src_model.predict(X)

        plot_path = plot_results(heights, wind_profile, turbulence, sources)
        return render_template("result.html", plot=plot_path)

    return render_template("index.html")

def plot_results(h, v, t, s):
    path = "static/plots/profile.png"

    fig, ax = plt.subplots(1, 3, figsize=(15, 5))

    ax[0].plot(v, h)
    ax[0].set_xlabel("Wind speed (m/s)")
    ax[0].set_ylabel("Height (m)")
    ax[0].set_title("Wind Profile")

    ax[1].plot(t, h)
    ax[1].set_xlabel("Turbulence Intensity")
    ax[1].set_title("Turbulence vs Height")

    colors = {"buildings": "red", "trees": "green", "thermal": "orange", "clean_air": "blue"}
    ax[2].scatter([1]*len(h), h, c=[colors[x] for x in s], s=5)
    ax[2].set_title("Turbulence Source")
    ax[2].set_xticks([])

    plt.tight_layout()
    plt.savefig(path)
    plt.close()

    return path

if __name__ == "__main__":
    os.makedirs("static/plots", exist_ok=True)
    app.run(debug=True)
