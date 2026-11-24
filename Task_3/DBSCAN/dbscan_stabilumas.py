import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))  # Task_3/: bendri moduliai
from dbscan import PASIRINKTAS_MIN_SAMPLES, dbscan_kelio, dbscan_vidiniai, varianto_pavadinimas
from erdves import ERDVES, ERDVIU_PAVADINIMAI, ikelti, rez_katalogas
from grafiku_kodas.stabilumo_grafikai import (piesti_erdves_stabiluma, piesti_pakankamuma,
                                              piesti_pasirinktu_ari, piesti_visu_variantu_ari)
from kelio_metodas import MIN_SAMPLES
from stabilumas import imciu_pakankamumas, imtys, palyginti_imciu_poras, projektuoti_imtis

# ---------------------------------------------------------------- nustatymai

N = 20                        
DALIS = 0.8
N_TIKRINIMUI = [5, 10, 15, 20]  # pakankamumas: ar ARI vidurkis nusistovi
IMCIU_APRASAS = f"{N} × {DALIS:.0%} imtys"

ISORINIAI = ["ARI", "NMI", "Jaccard"]  # imčių porų palyginimas
VIDINIAI = ["eps", "klasteriai", "triukšmas %", "Silhouette", "Calinski-Harabasz", "Davies-Bouldin"]

# Variantas = (min_samples, eps daugiklis); eps = imties kelio eps × daugiklis.
# Be kelio eps (×1,0) variantų tiriami papildomi eps daugikliai iš parametrų eksperimentų tinklelio
EPS_ALTERNATYVOS = {
    "originali": [(5, 0.8), (32, 0.6)],
    "pca5": [(16, 1.2), (32, 0.6)],
    "pca2": [(25, 1.2), (50, 0.8)],
    "umap5": [(5, 1.5), (50, 0.8)],
    "umap2": [(25, 0.6), (50, 0.8)],
}


def pasirinktas_variantas(erdve):
    return PASIRINKTAS_MIN_SAMPLES[erdve], 1.0


# Pasirinktas variantas – pirmas, po jo visos min_samples reikšmės su kelio eps ir eps alternatyvos
def erdves_variantai(erdve):
    pasirinktas = pasirinktas_variantas(erdve)
    kiti = [(min_samples, 1.0) for min_samples in MIN_SAMPLES] + EPS_ALTERNATYVOS[erdve]
    return [pasirinktas] + [v for v in kiti if v != pasirinktas]


PASIRINKTU_PAVADINIMAI = {erdve: varianto_pavadinimas(*pasirinktas_variantas(erdve))
                          for erdve in ERDVES}


# ---------------------------------------------------------------- vienas variantas

def vid_sn(x):
    return f"{x.mean():.3f} ± {x.std():.3f}"


# DBSCAN kiekvienoje imtyje. Grąžina imčių porų palyginimą (išoriniai matai)
# ir kiekvienos imties vidinius matus
def tirti_varianta(projekcijos, imciu_sarasas, min_samples, eps_daugiklis):
    klasteriu_zymes, imciu_eilutes = [], []
    for i, X in enumerate(projekcijos):
        zymes, eps = dbscan_kelio(X, min_samples, eps_daugiklis)
        klasteriu_zymes.append(zymes)
        imciu_eilutes.append({"imtis": i, "eps": eps, **dbscan_vidiniai(X, zymes)})
    return palyginti_imciu_poras(imciu_sarasas, klasteriu_zymes), pd.DataFrame(imciu_eilutes)


def santraukos_eilute(variantas, imciu_poros, imciu_lentele):
    return {"variantas": variantas,
            **{f"{m} vid ± SN": vid_sn(imciu_poros[m]) for m in ISORINIAI},
            **{f"{m} min": imciu_poros[m].min() for m in ISORINIAI},
            **{f"{m} vid ± SN (imtys)": vid_sn(imciu_lentele[m]) for m in VIDINIAI}}


def pakankamumo_eilutes(erdve, variantas, pasirinktas, imciu_poros):
    return [{"erdvė": ERDVIU_PAVADINIMAI[erdve], "variantas": variantas,
             "pasirinktas": pasirinktas, **eilute}
            for eilute in imciu_pakankamumas(imciu_poros, N_TIKRINIMUI)]


# ---------------------------------------------------------------- viena erdvė

def spausdinti_erdves_santrauka(erdve, santrauka, klasteriu_sk):
    print(f"\n{ERDVIU_PAVADINIMAI[erdve]}:\n{santrauka.round(3).T.to_string()}")
    print(f"\nKlasterių skaičius {N} imčių (kiek imčių davė tiek klasterių):")
    print(pd.DataFrame(klasteriu_sk).groupby("variantas", sort=False)["klasteriai"]
          .value_counts().unstack(fill_value=0).sort_index(axis=1))


# Visi erdvės variantai.
# Grąžina visų variantų imčių poras ir imčių skaičiaus pakankamumo eilutes
def tirti_erdve(X_nenorm, imciu_sarasas, erdve):
    projekcijos = projektuoti_imtis(X_nenorm, erdve, imciu_sarasas)
    poros, santrauka, klasteriu_sk, pakankamumas = [], [], [], []

    for min_samples, eps_daugiklis in erdves_variantai(erdve):
        variantas = varianto_pavadinimas(min_samples, eps_daugiklis)
        pasirinktas = (min_samples, eps_daugiklis) == pasirinktas_variantas(erdve)
        imciu_poros, imciu_lentele = tirti_varianta(projekcijos, imciu_sarasas,
                                                    min_samples, eps_daugiklis)

        poros.append(imciu_poros.assign(variantas=variantas))
        santrauka.append(santraukos_eilute(variantas, imciu_poros, imciu_lentele))
        klasteriu_sk += [{"variantas": variantas, "klasteriai": k} for k in imciu_lentele["klasteriai"]]
        pakankamumas += pakankamumo_eilutes(erdve, variantas, pasirinktas, imciu_poros)

    rez = rez_katalogas(erdve)
    poros = pd.concat(poros)
    santrauka = pd.DataFrame(santrauka).set_index("variantas")
    santrauka.to_csv(f"{rez}/stabilumas.csv")
    spausdinti_erdves_santrauka(erdve, santrauka, klasteriu_sk)
    piesti_erdves_stabiluma(poros, erdve, ISORINIAI, IMCIU_APRASAS, f"{rez}/stabilumas.png")
    return poros, pakankamumas


# ---------------------------------------------------------------- visos erdvės

# Imčių skaičiaus pakankamumas: išsaugo visų variantų lentelę, grąžina tik pasirinktus
def issaugoti_pakankamuma(pakankamumas, rez):
    pakankamumas = pd.DataFrame(pakankamumas)
    pakankamumas.to_csv(f"{rez}/imciu_skaiciaus_pakankamumas.csv", index=False)
    pasirinkti = pakankamumas[pakankamumas["pasirinktas"]]
    print("\nImčių skaičiaus pakankamumas (pasirinktas variantas, ARI vidurkis):")
    print(pasirinkti.pivot(index="erdvė", columns="N", values="ARI vid")
          .reindex([ERDVIU_PAVADINIMAI[e] for e in ERDVES]).round(3).to_string())
    return pasirinkti


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)

    X_nenorm, _, _ = ikelti()
    imciu_sarasas = imtys(len(X_nenorm), N, DALIS)
    print(f"Stabilumas: {N} imčių po {DALIS:.0%} (kiekviena normuojama ir projektuojama atskirai, "
          f"random_state = 0…{N - 1}), {N * (N - 1) // 2} poros kiekvienam variantui")

    visu_erdviu_poros, pakankamumas = {}, []
    for erdve in ERDVES:
        visu_erdviu_poros[erdve], erdves_pakankamumas = tirti_erdve(X_nenorm, imciu_sarasas, erdve)
        pakankamumas += erdves_pakankamumas

    rez = rez_katalogas("palyginimas")
    pasirinkti = issaugoti_pakankamuma(pakankamumas, rez)
    piesti_pakankamuma(pasirinkti, N_TIKRINIMUI, f"{rez}/imciu_skaiciaus_pakankamumas.png")
    piesti_visu_variantu_ari(visu_erdviu_poros, PASIRINKTU_PAVADINIMAI, IMCIU_APRASAS,
                             f"{rez}/stabilumas_ari.png")
    piesti_pasirinktu_ari(visu_erdviu_poros, PASIRINKTU_PAVADINIMAI,
                          f"{rez}/stabilumas_erdves_ari.png")


if __name__ == "__main__":
    main()
