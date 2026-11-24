import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

_DBSCAN = Path(__file__).resolve().parents[1]
sys.path.append(str(_DBSCAN.parent))  # Task_3/: bendri moduliai
sys.path.append(str(_DBSCAN))         # DBSCAN/: dbscan, grafiku_kodas
from dbscan import PASIRINKTAS_MIN_SAMPLES, TRIUKSMAS, parametru_tekstas, pasirinktas_dbscan
from erdves import ERDVES, ERDVIU_PAVADINIMAI, ikelti, rez_katalogas, visos_erdves
from grafiku_kodas.grafikai import (issaugoti, pavadinti_asis, piesti_grupes, piesti_kelio_kreive,
                                    piesti_klasterius, rodymo_erdve)


# Pasirinkto DBSCAN varianto grafikai kiekvienoje erdvėje
# (matai ir lentelės – dbscan_rezultatai.py)

# 2×2: DBSCAN klasteriai ir tikrosios klasės PCA 2D bei UMAP 2D projekcijose
def piesti_projekcijas(erdves, klasteriu_zymes, klases, pavadinimas, rez):
    grupes = pd.Series(klasteriu_zymes).map(
        lambda k: "triukšmas" if k == TRIUKSMAS else f"klasteris {k}").values
    _, asys = plt.subplots(2, 2, figsize=(12, 10))
    for eil, (asiu_vardas, erdve) in zip(asys, [("PCA", "pca2"), ("UMAP", "umap2")]):
        proj = f"{asiu_vardas} 2D"
        piesti_grupes(eil[0], erdves[erdve], grupes, f"DBSCAN klasteriai ({proj})", asiu_vardas)
        piesti_grupes(eil[1], erdves[erdve], klases, f"Tikrosios klasės ({proj})", asiu_vardas)
    plt.suptitle(pavadinimas)
    issaugoti(f"{rez}/dbscan_projekcijos.png")


def piesti_klasteriu_ribas(erdves, erdve, klasteriu_zymes, pavadinimas, rez):
    rodymas = rodymo_erdve(erdve)
    _, ax = plt.subplots(figsize=(7, 5.6))
    piesti_klasterius(ax, erdves[rodymas], klasteriu_zymes, ribos=True)
    ax.set(title=f"{pavadinimas}\n({ERDVIU_PAVADINIMAI[rodymas]} projekcija)")
    pavadinti_asis(ax, ERDVES[rodymas][0].upper())
    ax.legend(markerscale=2, fontsize=8)
    issaugoti(f"{rez}/dbscan_klasteriu_ribos.png")


def piesti_pasirinktus_kelius(erdves):
    _, asys = plt.subplots(1, len(ERDVES), figsize=(4.2 * len(ERDVES), 4))
    for ax, erdve in zip(asys, ERDVES):
        piesti_kelio_kreive(ax, erdves[erdve], PASIRINKTAS_MIN_SAMPLES[erdve],
                            f"{ERDVIU_PAVADINIMAI[erdve]}\n")
    plt.suptitle("Pasirinkti DBSCAN parametrai: kelio metodas kiekvienoje erdvėje", fontweight="bold")
    issaugoti(f"{rez_katalogas('palyginimas')}/pasirinkti_keliai.png")


def main():
    X, klasiu_zymes, klasiu_pavadinimai = ikelti()
    erdves = visos_erdves(X)
    klases = klasiu_pavadinimai[klasiu_zymes]

    for erdve in ERDVES:
        rez = rez_katalogas(erdve)
        klasteriu_zymes, eps, ms = pasirinktas_dbscan(erdves[erdve], erdve)
        pavadinimas = f"{ERDVIU_PAVADINIMAI[erdve]}: DBSCAN {parametru_tekstas(eps, ms)}"
        piesti_projekcijas(erdves, klasteriu_zymes, klases, pavadinimas, rez)
        piesti_klasteriu_ribas(erdves, erdve, klasteriu_zymes, pavadinimas, rez)

    piesti_pasirinktus_kelius(erdves)


if __name__ == "__main__":
    main()
