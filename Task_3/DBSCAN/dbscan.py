import sys
from pathlib import Path

import pandas as pd
from sklearn.cluster import DBSCAN

sys.path.append(str(Path(__file__).resolve().parents[1]))  # Task_3/: bendri moduliai
from kelio_metodas import kelio_eps
from matai import isoriniai, vidiniai

TRIUKSMAS = -1

# Pasirinktas min_samples kiekvienoje erdvėje; eps – kelio eps
PASIRINKTAS_MIN_SAMPLES = {
    "originali": 10,
    "pca5": 10,
    "pca2": 10,
    "umap5": 25,
    "umap2": 25,
}


# ---------------------------------------------------------------- DBSCAN

def dbscan_kelio(X, min_samples, eps_daugiklis=1.0):
    eps = kelio_eps(X, min_samples).eps * eps_daugiklis
    klasteriu_zymes = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    return klasteriu_zymes, eps


# DBSCAN su erdvei pasirinktu min_samples ir kelio eps
def pasirinktas_dbscan(X, erdve):
    ms = PASIRINKTAS_MIN_SAMPLES[erdve]
    klasteriu_zymes, eps = dbscan_kelio(X, ms)
    return klasteriu_zymes, eps, ms


# ---------------------------------------------------------------- matai

def klasteriai(klasteriu_zymes):
    return sorted(set(klasteriu_zymes) - {TRIUKSMAS})


def triuksmo_dalis(klasteriu_zymes):
    return 100 * (klasteriu_zymes == TRIUKSMAS).mean()


def dbscan_vidiniai(X, klasteriu_zymes):
    triuksmas = klasteriu_zymes == TRIUKSMAS
    X_be_triuksmo, klasteriu_zymes_be_triuksmo = X[~triuksmas], klasteriu_zymes[~triuksmas]
    return {"klasteriai": len(set(klasteriu_zymes_be_triuksmo)),
            "triukšmas": int(triuksmas.sum()),
            "triukšmas %": triuksmo_dalis(klasteriu_zymes),
            **vidiniai(X_be_triuksmo, klasteriu_zymes_be_triuksmo)}


# Išoriniai matai skaičiuojami visiems taškams: triukšmas lyginamas kaip atskira grupė
def dbscan_matai(X, klasteriu_zymes, klasiu_zymes):
    return {**dbscan_vidiniai(X, klasteriu_zymes), **isoriniai(klasiu_zymes, klasteriu_zymes)}


# ---------------------------------------------------------------- pavadinimai

def parametru_tekstas(eps, min_samples):
    return f"eps={eps:.3f}, min_samples={min_samples}"


def varianto_pavadinimas(min_samples, eps_daugiklis=1.0):
    return f"ms={min_samples}, eps={eps_daugiklis}×kelio"


# Klasterių žymės lentelėms: triukšmas (−1) pavadinamas žodžiu ir rodomas paskutinis
def zymiu_pavadinimai(klasteriu_zymes, name="klasteris"):
    zymes = pd.Series(klasteriu_zymes, name=name)
    tvarka = sorted(set(zymes), key=lambda k: (k == TRIUKSMAS, k))
    vardai = ["Triukšmas" if k == TRIUKSMAS else str(k) for k in tvarka]
    return pd.Categorical(zymes.map(dict(zip(tvarka, vardai))), categories=vardai, ordered=True)
