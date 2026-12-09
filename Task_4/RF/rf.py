import sys
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier

sys.path.append(str(Path(__file__).resolve().parents[1]))
import grafikai
import protokolas as pr

PAVADINIMAS = "RF"
MEDZIAI = "klasifikatorius__n_estimators"

TINKLELIS = {
    MEDZIAI: [50, 100, 200, 300, 500],
    "klasifikatorius__max_depth": [None, 10],
    "klasifikatorius__max_features": ["sqrt", 0.5],
    "klasifikatorius__min_samples_leaf": [1, 3],
}

if __name__ == "__main__":
    # Medžiams požymių masteliai nesvarbūs, todėl normavimas praleidžiamas
    pipeline = pr.sukurti_pipeline(RandomForestClassifier(random_state=pr.RANDOM_STATE, n_jobs=1),
                                   normavimas="passthrough")
    paieska, _ = pr.tirti(pipeline, TINKLELIS, PAVADINIMAS)
    grafikai.parametro_itaka(paieska.cv_results_, MEDZIAI, pr.PAGRINDINE_METRIKA,
                             pr.rezultatai(PAVADINIMAS) / pr.MOKYMAS / "medziu_skaiciaus_itaka.png",
                             pasirinktas=paieska.best_params_[MEDZIAI])
