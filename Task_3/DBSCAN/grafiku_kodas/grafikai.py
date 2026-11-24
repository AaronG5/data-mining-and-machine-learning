import sys
from pathlib import Path

import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull, QhullError

_DBSCAN = Path(__file__).resolve().parents[1]
sys.path.append(str(_DBSCAN.parent))  # Task_3/: bendri moduliai
sys.path.append(str(_DBSCAN))         # DBSCAN/: dbscan, kelio_metodas
from dbscan import TRIUKSMAS, klasteriai
from erdves import ERDVES
from kelio_metodas import kelio_eps

KLASIU_SPALVOS = ["#1b9e77", "#d95f02", "#7570b3"]  # kitokia paletė nei klasteriams


# ---------------------------------------------------------------- bendra

def pavadinti_asis(ax, asiu_vardas):
    ax.set(xlabel=f"{asiu_vardas} 1", ylabel=f"{asiu_vardas} 2")


def issaugoti(kelias, **tight_layout):
    plt.tight_layout(**tight_layout)
    plt.savefig(kelias, dpi=150)
    plt.close()


# Originali ir PCA erdvės rodomos PCA 2D projekcijoje, UMAP – UMAP 2D
def rodymo_erdve(erdve):
    metodas, _ = ERDVES[erdve]
    return "umap2" if metodas == "umap" else "pca2"


# ---------------------------------------------------------------- kelio metodas

def piesti_kelio_kreive(ax, X, min_samples, pavadinimas=""):
    atstumai, kelias, eps = kelio_eps(X, min_samples)
    ax.plot(atstumai, lw=1.2)
    ax.axhline(eps, ls="--", c="red", lw=0.8)
    ax.scatter([kelias], [eps], c="red", zorder=3)
    ax.set_title(f"{pavadinimas}min_samples = {min_samples}\nkelio eps = {eps:.3f}")
    ax.set_xlabel("Objektai, surikiuoti pagal atstumą")
    ax.set_ylabel(f"Atstumas iki {min_samples - 1}-ojo kaimyno")
    return eps


# ---------------------------------------------------------------- sklaidos diagramos

# Taškai spalvinami pagal grupių pavadinimus (numatytoji spalvų seka, triukšmas – šviesiai pilkas)
def piesti_grupes(ax, Z, grupes, pavadinimas, asiu_vardas):
    for g in sorted(set(grupes)):
        m = grupes == g
        ax.scatter(Z[m, 0], Z[m, 1], s=8, alpha=0.7, label=g,
                   c="lightgrey" if g == "triukšmas" else None)
    ax.set(title=pavadinimas)
    pavadinti_asis(ax, asiu_vardas)
    ax.legend(markerscale=2, fontsize=8)


def _piesti_ribas(ax, taskai, spalva):
    try:
        kampai = taskai[ConvexHull(taskai).vertices]
    except QhullError:  # mažiau nei 3 taškai arba visi vienoje tiesėje
        return
    # Ribos – tik orientyras, todėl beveik permatomos
    ax.fill(kampai[:, 0], kampai[:, 1], facecolor=(*spalva[:3], 0.05),
            edgecolor=(*spalva[:3], 0.35), linewidth=0.8, zorder=0)


# DBSCAN klasteriai (tab10) ir triukšmas (pilki kryželiai); pasirinktinai – iškiliosios klasterių ribos
def piesti_klasterius(ax, Z, klasteriu_zymes, ribos=False, triuksmo_dydis=12):
    spalvos = plt.get_cmap("tab10")
    for k in klasteriai(klasteriu_zymes):
        taskai = Z[klasteriu_zymes == k]
        spalva = spalvos(k % 10)
        ax.scatter(taskai[:, 0], taskai[:, 1], s=6, color=spalva, label=f"klasteris {k}")
        if ribos:
            _piesti_ribas(ax, taskai, spalva)
    triuksmas = Z[klasteriu_zymes == TRIUKSMAS]
    ax.scatter(triuksmas[:, 0], triuksmas[:, 1], s=triuksmo_dydis, c="grey", marker="x",
               label="triukšmas")


def piesti_klases(ax, Z, klases):
    for spalva, klase in zip(KLASIU_SPALVOS, sorted(set(klases))):
        m = klases == klase
        ax.scatter(Z[m, 0], Z[m, 1], s=6, color=spalva, label=klase)
