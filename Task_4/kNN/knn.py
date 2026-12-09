import sys
from pathlib import Path

from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import RobustScaler

sys.path.append(str(Path(__file__).resolve().parents[1]))
import grafikai
import protokolas as pr

PAVADINIMAS = "kNN"
K = "klasifikatorius__n_neighbors"

# Default: n_neighbors=5; weights="uniform"; p=2;
TINKLELIS = {
   K: list(range(1, 32, 2)),
   "klasifikatorius__weights": ["uniform", "distance"],
   "klasifikatorius__p": [1, 2],
}

if __name__ == "__main__":
   pipeline = pr.sukurti_pipeline(KNeighborsClassifier(), normavimas=RobustScaler())
   paieska, _ = pr.tirti(pipeline, TINKLELIS, PAVADINIMAS)
   grafikai.parametro_itaka(
      paieska.cv_results_,
      K,
      pr.PAGRINDINE_METRIKA,
      pr.rezultatai(PAVADINIMAS) / pr.MOKYMAS / "k_itaka.png",
      pasirinktas=paieska.best_params_[K],
   )
