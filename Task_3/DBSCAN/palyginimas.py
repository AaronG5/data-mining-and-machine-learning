import os
import sys
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))  # Task_3/: bendri moduliai
from dbscan import (TRIUKSMAS, dbscan_matai, parametru_tekstas, pasirinktas_dbscan,
                    varianto_pavadinimas, zymiu_pavadinimai)
from dbscan_stabilumas import DALIS, N
from erdves import ERDVES, ERDVIU_PAVADINIMAI, RANDOM_STATE, ikelti, rez_katalogas, visos_erdves
from grafiku_kodas.grafikai import issaugoti, rodymo_erdve
from matai import isoriniai

ATSKAITA = "originali"
# Lentelės stulpelis: stabilumas.csv stulpelis
STABILUMAS = {"Stabilumas ARI": "ARI vid ± SN", "Stabilumas NMI": "NMI vid ± SN",
              "Stabilumas Jaccard": "Jaccard vid ± SN", "k (imtys)": "klasteriai vid ± SN (imtys)",
              "Silhouette (imtys)": "Silhouette vid ± SN (imtys)",
              "CH (imtys)": "Calinski-Harabasz vid ± SN (imtys)",
              "DB (imtys)": "Davies-Bouldin vid ± SN (imtys)"}


def nuskaityti_stabiluma(erdve, min_samples):
    stabilumo_failas = f"{rez_katalogas(erdve)}/stabilumas.csv"
    if not os.path.exists(stabilumo_failas):
        raise FileNotFoundError(f"Nėra {stabilumo_failas} – pirmiau paleiskite dbscan_stabilumas.py")
    return pd.read_csv(stabilumo_failas, index_col="variantas").loc[varianto_pavadinimas(min_samples)]


def eksperimento_eilute(erdve, X, klasteriu_zymes, atskaitos_zymes, klasiu_zymes, eps, ms):
    m = dbscan_matai(X, klasteriu_zymes, klasiu_zymes)
    stab = nuskaityti_stabiluma(erdve, ms)
    return {
        "Erdvė": ERDVIU_PAVADINIMAI[erdve], "Algoritmas": "DBSCAN",
        "Parametrai": parametru_tekstas(eps, ms),
        "k": m["klasteriai"], "triukšmas %": m["triukšmas %"],
        "Silhouette ↑": m["Silhouette"], "CH ↑": m["Calinski-Harabasz"], "DB ↓": m["Davies-Bouldin"],
        "ARI (klasės)": m["ARI"], "NMI (klasės)": m["NMI"], "Jaccard (klasės)": m["Jaccard"],
        **{f"{matas} (atskaita)": reiksme
           for matas, reiksme in isoriniai(atskaitos_zymes, klasteriu_zymes).items()},
        **{pav: stab[st] for pav, st in STABILUMAS.items()},
    }


# Ataskaitai: lentelė pagal skaidrės šabloną; ARI*, NMI* – lyginant su originalios erdvės rezultatu
def ataskaitos_lentele(lentele):
    sablonas = lentele[["Erdvė", "Algoritmas", "Parametrai", "k"]].assign(**{
        "Silhouette ↑": lentele["Silhouette ↑"].map("{:.3f}".format),
        "CH ↑": lentele["CH ↑"].map("{:.1f}".format),
        "DB ↓": lentele["DB ↓"].map("{:.3f}".format),
        "ARI* ↑": lentele["ARI (atskaita)"].map("{:.3f}".format),
        "NMI* ↑": lentele["NMI (atskaita)"].map("{:.3f}".format),
        "Jaccard* ↑": lentele["Jaccard (atskaita)"].map("{:.3f}".format),
        "Stabilumas (ARI vid. ± SN)": lentele["Stabilumas ARI"],
    })
    sablonas.loc[sablonas["Erdvė"] == ERDVIU_PAVADINIMAI[ATSKAITA],
                 ["ARI* ↑", "NMI* ↑", "Jaccard* ↑"]] = "atskaita"
    return sablonas


# Stabilumo lentelė: vidurkis ± SN per N imčių (išoriniai – per imčių poras)
def stabilumo_lentele(lentele):
    return lentele[["Erdvė", "Parametrai"]].assign(**{
        "Imtys": f"{N} × {DALIS * 100:.0f} %",
        "random_state": f"0…{N - 1}",
        "ARI": lentele["Stabilumas ARI"],
        "NMI": lentele["Stabilumas NMI"],
        "Jaccard": lentele["Stabilumas Jaccard"],
        "k": lentele["k (imtys)"],
        "Silhouette": lentele["Silhouette (imtys)"],
        "CH": lentele["CH (imtys)"],
        "DB": lentele["DB (imtys)"],
    })


# Sutampantys taškai: originalios erdvės klasteriai vs sumažintos erdvės
def issaugoti_sutapimus(klasteriu_zymes, rez):
    for erdve in ERDVES:
        if erdve == ATSKAITA:
            continue
        kryz = pd.crosstab(pd.Series(zymiu_pavadinimai(klasteriu_zymes[ATSKAITA]), name=ATSKAITA),
                           pd.Series(zymiu_pavadinimai(klasteriu_zymes[erdve]), name=erdve))
        kryz.to_csv(f"{rez}/sutapimas_originali_vs_{erdve}.csv")
        print(f"\nSutampantys taškai: originali (eilutės) vs {ERDVIU_PAVADINIMAI[erdve]} (stulpeliai)\n{kryz}")


def piesti_erdviu_palyginima(erdves, klasteriu_zymes, eilutes, kelias):
    _, asys = plt.subplots(1, len(ERDVES), figsize=(4.6 * len(ERDVES), 4.8))
    for ax, erdve, e in zip(asys, ERDVES, eilutes):
        Z, z = erdves[rodymo_erdve(erdve)], klasteriu_zymes[erdve]
        triuksmas = z == TRIUKSMAS
        ax.scatter(Z[triuksmas, 0], Z[triuksmas, 1], s=10, c="lightgrey", marker="x")
        ax.scatter(Z[~triuksmas, 0], Z[~triuksmas, 1], s=6, c=z[~triuksmas], cmap="tab10",
                   vmin=0, vmax=9)
        ax.set_title(f"{ERDVIU_PAVADINIMAI[erdve]}\n"
                     f"k={e['k']}  Sil={e['Silhouette ↑']:.2f}  ARI(atsk.)={e['ARI (atskaita)']:.2f}",
                     fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    plt.suptitle("DBSCAN rezultatai skirtingose erdvėse", fontweight="bold")
    plt.figtext(0.5, 0.01, "Originali, PCA 5D ir PCA 2D – PCA 2D projekcijoje; UMAP 5D ir UMAP 2D – UMAP 2D projekcijoje. "
                "Pilki kryželiai – triukšmo taškai.", ha="center", fontsize=8, color="grey")
    issaugoti(kelias, rect=(0, 0.03, 1, 1))


def main():
    rez = rez_katalogas("palyginimas")
    X, klasiu_zymes, _ = ikelti()
    erdves = visos_erdves(X)

    klasteriu_zymes, eilutes = {}, []
    for erdve in ERDVES:  # originali – pirma, todėl atskaitos žymės jau būna apskaičiuotos
        klasteriu_zymes[erdve], eps, ms = pasirinktas_dbscan(erdves[erdve], erdve)
        eilutes.append(eksperimento_eilute(erdve, erdves[erdve], klasteriu_zymes[erdve],
                                           klasteriu_zymes[ATSKAITA], klasiu_zymes, eps, ms))

    lentele = pd.DataFrame(eilutes)
    lentele.to_csv(f"{rez}/eksperimentu_lentele.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"Data: {date.today()}, random_state={RANDOM_STATE}; stabilumas – iš res/<erdvė>/stabilumas.csv")
    print("(imtys) – vidurkis ± SN per stabilumo imtis")
    print("(atskaita) – lyginama su originalios erdvės DBSCAN rezultatu\n")
    print(lentele.round(3).T.to_string(header=False))

    sablonas = ataskaitos_lentele(lentele)
    sablonas.to_csv(f"{rez}/eksperimentu_lentele_ataskaitai.csv", index=False)
    print(f"\nAtaskaitos lentelė (* – lyginant su originalios erdvės DBSCAN):\n{sablonas.to_string(index=False)}")

    stabilumas = stabilumo_lentele(lentele)
    stabilumas.to_csv(f"{rez}/stabilumo_lentele.csv", index=False)
    print(f"\nStabilumo lentelė:\n{stabilumas.to_string(index=False)}")

    issaugoti_sutapimus(klasteriu_zymes, rez)
    piesti_erdviu_palyginima(erdves, klasteriu_zymes, eilutes, f"{rez}/erdviu_palyginimas.png")


if __name__ == "__main__":
    main()
