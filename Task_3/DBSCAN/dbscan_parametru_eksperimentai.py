import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))  # Task_3/: bendri moduliai
from dbscan import dbscan_kelio, dbscan_matai
from erdves import ERDVES, ERDVIU_PAVADINIMAI, ikelti, rez_katalogas, visos_erdves
from grafiku_kodas.grafikai import issaugoti
from kelio_metodas import MIN_SAMPLES

EPS_DAUGIKLIAI = [0.6, 0.8, 1.0, 1.2, 1.5]  # eps tyrimas aplink kelio tašką
GRAFIKAI = ["klasteriai", "triukšmas %", "Silhouette", "ARI", "NMI"]


# Visų min_samples × eps daugiklio derinių tinklelis vienoje erdvėje
def eksperimentu_lentele(X, klasiu_zymes):
    eksperimentai = []
    for ms in MIN_SAMPLES:
        for dg in EPS_DAUGIKLIAI:
            klasteriu_zymes, eps = dbscan_kelio(X, ms, dg)
            eksperimentai.append({"min_samples": ms, "eps daugiklis": dg, "eps": eps,
                                  **dbscan_matai(X, klasteriu_zymes, klasiu_zymes)})
    return pd.DataFrame(eksperimentai)


def piesti_eksperimentus(lentele, pavadinimas, kelias):
    _, asys = plt.subplots(1, len(GRAFIKAI), figsize=(4 * len(GRAFIKAI), 3.8))
    for ax, st in zip(asys, GRAFIKAI):
        for ms, g in lentele.groupby("min_samples"):
            ax.plot(g["eps"], g[st], marker="o", label=f"min_samples={ms}")
        ax.set_xlabel("eps")
        ax.set_title(st)
        ax.grid(alpha=0.3)
    asys[0].legend()
    plt.suptitle(pavadinimas)
    issaugoti(kelias)


def main():
    X, klasiu_zymes, _ = ikelti()
    erdves = visos_erdves(X)
    pd.set_option("display.width", 200)

    for erdve in ERDVES:
        rez = rez_katalogas(erdve)
        lentele = eksperimentu_lentele(erdves[erdve], klasiu_zymes)
        lentele.to_csv(f"{rez}/eksperimentai.csv", index=False)
        print(f"\n{ERDVIU_PAVADINIMAI[erdve]}:")
        print(lentele.round(3).to_string(index=False))
        piesti_eksperimentus(lentele, ERDVIU_PAVADINIMAI[erdve], f"{rez}/eksperimentai.png")


if __name__ == "__main__":
    main()
