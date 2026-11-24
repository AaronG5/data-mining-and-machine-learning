from typing import NamedTuple

import numpy as np
from kneed import KneeLocator
from sklearn.neighbors import NearestNeighbors

# Ta pati min_samples kandidatų aibė visose erdvėse; apima 2·D reikšmes
# (Sander et al.): 4 – 2D, 10 – 5D, 32 – 16D
MIN_SAMPLES = [4, 5, 10, 16, 25, 32, 50]


class KelioRezultatas(NamedTuple):
    surikiuoti_k_atstumai: np.ndarray
    kelio_indeksas: int
    eps: float


def kelio_eps(X, min_samples):
    # kneighbors grąžina ir patį tašką, kaip ir DBSCAN min_samples jį įskaičiuoja
    atstumai_iki_kaimynu = NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)[0]
    k_atstumai = np.sort(atstumai_iki_kaimynu[:, -1])
    kelias = KneeLocator(np.arange(len(k_atstumai)), k_atstumai,
                         curve="convex", direction="increasing").knee
    return KelioRezultatas(k_atstumai, kelias, k_atstumai[kelias])
