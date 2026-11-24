import sys
from pathlib import Path

import matplotlib.pyplot as plt

_DBSCAN = Path(__file__).resolve().parents[1]
sys.path.append(str(_DBSCAN.parent))  # Task_3/: bendri moduliai
sys.path.append(str(_DBSCAN))         # DBSCAN/: dbscan, grafiku_kodas
from dbscan import klasteriai, parametru_tekstas, pasirinktas_dbscan, triuksmo_dalis
from erdves import ERDVIU_PAVADINIMAI, ikelti, rez_katalogas, visos_erdves
from grafiku_kodas.grafikai import issaugoti, pavadinti_asis, piesti_klases, piesti_klasterius

# Ataskaitos 1×3 tinkleliai: 5D ir 2D erdvių DBSCAN bei tikrosios klasės –
# visi toje pačioje 2D projekcijoje
TINKLELIAI = {
    "pca": ("pca2", ["pca5", "pca2"]),
    "umap": ("umap2", ["umap5", "umap2"]),
}


def uzbaigti_ax(ax, pavadinimas):
    ax.set_title(pavadinimas, fontsize=10)
    ax.legend(markerscale=2, fontsize=7, loc="best")


def piesti_tinkleli(erdves, klases, metodas, rodymas, rodomos_erdves):
    Z, asiu_vardas = erdves[rodymas], metodas.upper()
    _, asys = plt.subplots(1, 3, figsize=(16, 5.2))
    piesti_klases(asys[-1], Z, klases)
    uzbaigti_ax(asys[-1], "Tikrosios klasės")
    for ax, erdve in zip(asys, rodomos_erdves):
        zymes, eps, ms = pasirinktas_dbscan(erdves[erdve], erdve)
        piesti_klasterius(ax, Z, zymes, triuksmo_dydis=14)
        uzbaigti_ax(ax, f"DBSCAN – {ERDVIU_PAVADINIMAI[erdve]}\n{parametru_tekstas(eps, ms)}; "
                        f"k={len(klasteriai(zymes))}, triukšmas {triuksmo_dalis(zymes):.1f} %")
    for ax in asys:
        pavadinti_asis(ax, asiu_vardas)
    plt.suptitle(f"DBSCAN klasteriai {asiu_vardas} erdvėse ir tikrosios klasės "
                 f"({ERDVIU_PAVADINIMAI[rodymas]} projekcija)", fontweight="bold")
    issaugoti(f"{rez_katalogas('palyginimas')}/dbscan_tinklelis_{metodas}.png")


def main():
    X, klasiu_zymes, klasiu_pavadinimai = ikelti()
    erdves = visos_erdves(X)
    klases = klasiu_pavadinimai[klasiu_zymes].to_numpy()
    for metodas, (rodymas, rodomos_erdves) in TINKLELIAI.items():
        piesti_tinkleli(erdves, klases, metodas, rodymas, rodomos_erdves)


if __name__ == "__main__":
    main()
