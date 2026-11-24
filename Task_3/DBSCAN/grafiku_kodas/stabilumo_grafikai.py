import sys
from pathlib import Path

import matplotlib.pyplot as plt

_DBSCAN = Path(__file__).resolve().parents[1]
sys.path.append(str(_DBSCAN.parent))  # Task_3/: bendri moduliai
sys.path.append(str(_DBSCAN))         # DBSCAN/: grafiku_kodas
from erdves import ERDVES, ERDVIU_PAVADINIMAI
from grafiku_kodas.grafikai import issaugoti

# Stabilumo grafikai; juos kviečia dbscan_stabilumas.py su jau apskaičiuotomis imčių poromis.
# poros – DataFrame su stulpeliais „variantas“ ir matų (ARI, NMI, Jaccard) reikšmėmis;
# pasirinkti – {erdvė: pasirinkto varianto pavadinimas}


# Horizontalios stačiakampės diagramos, po vieną kiekvienam variantui
def variantu_dezes(ax, poros, matas, **kwargs):
    variantai = list(poros["variantas"].unique())
    grupes = [g[matas].values for _, g in poros.groupby("variantas", sort=False)]
    return variantai, ax.boxplot(grupes, tick_labels=variantai, orientation="horizontal", **kwargs)


def piesti_erdves_stabiluma(poros, erdve, matai, imciu_aprasas, kelias):
    _, asys = plt.subplots(1, len(matai), figsize=(15, 6), sharey=True)
    for ax, matas in zip(asys, matai):
        variantu_dezes(ax, poros, matas)
        ax.set_title(matas)
        ax.grid(alpha=0.3, axis="x")
    plt.suptitle(f"{ERDVIU_PAVADINIMAI[erdve]}: DBSCAN stabilumas "
                 f"({imciu_aprasas}, kiekviena normuojama atskirai; lyginami bendri objektai)")
    issaugoti(kelias)


def piesti_pakankamuma(pasirinkti, n_reiksmes, kelias):
    _, ax = plt.subplots(figsize=(7, 4.5))
    for erdve in ERDVES:
        d = pasirinkti[pasirinkti["erdvė"] == ERDVIU_PAVADINIMAI[erdve]]
        ax.errorbar(d["N"], d["ARI vid"], yerr=d["ARI SN"], marker="o", capsize=3,
                    label=f"{ERDVIU_PAVADINIMAI[erdve]} ({d['variantas'].iloc[0]})")
    ax.set(xlabel="Imčių skaičius N", ylabel="ARI vidurkis ± SN", xticks=n_reiksmes,
           title="Imčių skaičiaus pakankamumas (pasirinkti variantai)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    issaugoti(kelias)


# Skaidrė „Stabilumas – vienu paveikslu“: ARI pasiskirstymas visiems variantams visose erdvėse
def piesti_visu_variantu_ari(visu_erdviu_poros, pasirinkti, imciu_aprasas, kelias):
    _, asys = plt.subplots(1, len(ERDVES), figsize=(4.4 * len(ERDVES), 6), sharex=True)
    for ax, erdve in zip(asys, ERDVES):
        variantai, dezes = variantu_dezes(ax, visu_erdviu_poros[erdve], "ARI", patch_artist=True)
        for deze, variantas in zip(dezes["boxes"], variantai):
            deze.set_facecolor("#b8e186" if variantas == pasirinkti[erdve] else "white")
        ax.set(title=ERDVIU_PAVADINIMAI[erdve], xlabel="ARI")
        ax.grid(alpha=0.3, axis="x")
    plt.suptitle("DBSCAN stabilumas: ARI pasiskirstymas visiems variantams", fontweight="bold")
    plt.figtext(0.5, 0.01, f"Žalia – pasirinktas variantas. {imciu_aprasas}, kiekviena normuojama "
                "ir projektuojama atskirai; lyginami bendri objektai.", ha="center", fontsize=8,
                color="grey")
    issaugoti(kelias, rect=(0, 0.04, 1, 1))


# Ataskaitai: tik pasirinkti variantai – po vieną kiekvienai erdvei
def piesti_pasirinktu_ari(visu_erdviu_poros, pasirinkti, kelias):
    pasirinktu_ari = [poros.loc[poros["variantas"] == pasirinkti[erdve], "ARI"].values
                      for erdve, poros in visu_erdviu_poros.items()]
    etiketes = [ERDVIU_PAVADINIMAI[e] for e in visu_erdviu_poros]
    _, ax = plt.subplots(figsize=(8, 4.2))
    ax.boxplot(pasirinktu_ari[::-1], tick_labels=etiketes[::-1], orientation="horizontal")
    ax.set(xlabel="ARI tarp imčių porų")
    ax.grid(alpha=0.3, axis="x")
    issaugoti(kelias)
