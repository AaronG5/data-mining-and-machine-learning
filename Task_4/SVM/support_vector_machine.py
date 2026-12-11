"""Support Vector Machine klasifikatorius."""

import sys
from pathlib import Path

from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

sys.path.append(str(Path(__file__).resolve().parents[1]))
import grafikai
import protokolas as pr

PAVADINIMAS = "SVM"
C = "klasifikatorius__C"

# Default: kernel="rbf"; C=1.0; gamma="scale"
TINKLELIS = {
   C: [0.01, 0.1, 1, 10, 100, 1000, 10000],
   "klasifikatorius__gamma": ["scale", 0.001, 0.01, 0.1, 1],
}

if __name__ == "__main__":
   # probability=True: Platt kalibravimas, kad ROC/PR būtų iš tikimybių kaip kNN ir RF
   pipeline = pr.sukurti_pipeline(
      SVC(kernel="rbf", probability=True, random_state=pr.RANDOM_STATE),  # pyright: ignore[reportArgumentType]
      normavimas=RobustScaler(),
   )
   paieska, _ = pr.tirti(pipeline, TINKLELIS, PAVADINIMAS)
   grafikai.parametro_itaka(
      paieska.cv_results_,
      C,
      pr.PAGRINDINE_METRIKA,
      pr.rezultatai(PAVADINIMAS) / pr.MOKYMAS / "c_itaka.png",
      pasirinktas=paieska.best_params_[C],
      log_x=True,
   )
