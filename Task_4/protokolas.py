"""Bendras protokolas."""

import json
import time
from pathlib import Path

import grafikai
import lenteles
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (
   accuracy_score,
   auc,
   balanced_accuracy_score,
   confusion_matrix,
   f1_score,
   precision_recall_curve,
   roc_curve,
)
from sklearn.model_selection import GridSearchCV, PredefinedSplit, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

KATALOGAS = Path(__file__).resolve().parent
FAILAS = KATALOGAS.parent / "Task_3" / "pradiniai_duomenys" / "steel_plates_full.csv"
PADALIJIMO_FAILAS = KATALOGAS / "duomenys" / "padalijimas.csv"
MOKYMAS, TESTAVIMAS = "mokymas", "testavimas"
BENDRA = KATALOGAS / "res_bendra"
# Metodų tvarka grupės lentelėje ir grafikuose; nežinomi metodai rikiuojami gale
METODU_TVARKA = ["kNN", "SVM", "RF"]


RANDOM_STATE = 42
KLASES = ["Bumps", "K_Scatch", "Z_Scratch"]
NEREIKALINGI = ["TypeOfSteel_A300", "TypeOfSteel_A400"]
PAGRINDINE_METRIKA = "f1_macro"
CV_METRIKOS = ["f1_macro", "balanced_accuracy", "accuracy"]


def metodo_eile(pavadinimas):
   """Metodo vieta grupės palyginime pagal METODU_TVARKA."""
   return METODU_TVARKA.index(pavadinimas) if pavadinimas in METODU_TVARKA else len(METODU_TVARKA)


def rezultatai(pavadinimas):
   """Metodo rezultatų katalogas, pvz. kNN/res."""
   return KATALOGAS / pavadinimas / "res"


def ikelti():
   df = pd.read_csv(FAILAS).rename_axis("ID")
   df = df[df["class"].isin(KLASES)].drop(columns=NEREIKALINGI)
   return df.drop(columns="class"), df["class"]


def padalijimas(X, y):
   if PADALIJIMO_FAILAS.exists():
      return pd.read_csv(PADALIJIMO_FAILAS, index_col="ID").loc[X.index]
   mok, _ = train_test_split(X.index, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
   p = pd.DataFrame({"aibe": "testas", "cv_dalis": -1}, index=X.index)
   p.loc[mok, "aibe"] = "mokymas"
   skv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
   for dalis, (_, val) in enumerate(skv.split(mok, y.loc[mok])):
      p.loc[mok[val], "cv_dalis"] = dalis
   PADALIJIMO_FAILAS.parent.mkdir(exist_ok=True)
   p.to_csv(PADALIJIMO_FAILAS)
   return p


def aibes():
   X, y = ikelti()
   p = padalijimas(X, y)
   mok, test = p["aibe"] == "mokymas", p["aibe"] == "testas"
   return X[mok], X[test], y[mok], y[test], PredefinedSplit(p.loc[mok, "cv_dalis"])


# Kaip 3 užduotyje
class KoreliuotuSalinimas(TransformerMixin, BaseEstimator):
   def __init__(self, slenkstis=0.9):
      self.slenkstis = slenkstis

   def fit(self, X, y=None):
      rho = X.corr(method="spearman").abs()
      stulpeliai = list(X.columns)
      poros = [
         (rho.loc[a, b], a, b)
         for i, a in enumerate(stulpeliai)
         for b in stulpeliai[i + 1 :]
         if rho.loc[a, b] >= self.slenkstis
      ]
      self.pasalinti_ = []
      for _, a, b in sorted(poros, key=lambda t: -t[0]):
         if a not in self.pasalinti_ and b not in self.pasalinti_:
            self.pasalinti_.append(b)
      return self

   def transform(self, X):
      return X.drop(columns=self.pasalinti_)


# Ilgauodegiai požymiai, 10 IQR
class IsskirciuSalinimas(TransformerMixin, BaseEstimator):
   def __init__(self, k=10.0, asimetrija=5.0):
      self.k = k
      self.asimetrija = asimetrija

   def fit(self, X, y=None):
      self.pozymiai_ = list(X.columns[X.skew().abs() > self.asimetrija])
      q1, q3 = X[self.pozymiai_].quantile(0.25), X[self.pozymiai_].quantile(0.75)
      self.apacia_, self.virsus_ = q1 - self.k * (q3 - q1), q3 + self.k * (q3 - q1)
      return self

   def transform(self, X):
      X = X.copy()
      X[self.pozymiai_] = X[self.pozymiai_].clip(self.apacia_, self.virsus_, axis=1)
      return X


def sukurti_pipeline(klasifikatorius, normavimas):
   return Pipeline(
      [
         ("koreliuoti", KoreliuotuSalinimas()),
         ("isskirtys", IsskirciuSalinimas()),
         ("normavimas", normavimas),
         ("klasifikatorius", klasifikatorius),
      ]
   )


def tirti(pipeline, tinklelis, pavadinimas, n_jobs=-1):
   X_mok, _, y_mok, _, cv = aibes()
   kelias = rezultatai(pavadinimas) / MOKYMAS
   kelias.mkdir(parents=True, exist_ok=True)

   pradiniai = cross_validate(pipeline, X_mok, y_mok, cv=cv, scoring=CV_METRIKOS)
   lenteles.cv_pradiniai_param(pradiniai, CV_METRIKOS, kelias / "cv_pradiniai_param.csv")

   paieska = GridSearchCV(
      pipeline, tinklelis, scoring=CV_METRIKOS, refit=PAGRINDINE_METRIKA, cv=cv, n_jobs=n_jobs, return_train_score=True
   ).fit(X_mok, y_mok)
   lenteles.cv_visi_param(paieska.cv_results_, CV_METRIKOS, PAGRINDINE_METRIKA, kelias / "cv_visi_param.csv")
   lenteles.cv_dalys(paieska.cv_results_, paieska.best_index_, PAGRINDINE_METRIKA, kelias / "cv_dalys.csv")

   suvestine = ivertinti_testa(paieska, pavadinimas)
   print(f"\n=== {pavadinimas} ===")
   print(f"CV (pradiniai): macro-F1 = {pradiniai['test_f1_macro'].mean():.4f} ± {pradiniai['test_f1_macro'].std():.4f}")
   print(f"CV (parinkti):  macro-F1 = {suvestine['CV_macro_F1']}  {paieska.best_params_}")
   print(
      f"Testas: macro-F1 = {suvestine['macro_F1']:.4f}, balanced acc = "
      f"{suvestine['balanced_accuracy']:.4f}, accuracy = {suvestine['accuracy']:.4f}, "
      f"klaidų = {suvestine['klaidu_sk']}"
   )
   return paieska, suvestine


def roc_pr(y_test, ivertis, klases):
   """ROC ir PR kreivės kiekvienai klasei principu "viena prieš likusias"."""
   kreives = {}
   for i, k in enumerate(klases):
      tikra = (y_test == k).to_numpy()
      fpr, tpr, _ = roc_curve(tikra, ivertis[:, i])
      precision, recall, _ = precision_recall_curve(tikra, ivertis[:, i])
      kreives[k] = {
         "fpr": fpr,
         "tpr": tpr,
         "precision": precision,
         "recall": recall,
         "ROC-AUC": auc(fpr, tpr),
         "PR-AUC": auc(recall, precision),
         "dalis": tikra.mean(),
      }
   return kreives


def ivertinti_testa(paieska, pavadinimas):
   _, X_test, _, y_test, _ = aibes()
   modelis, kelias, klases = paieska.best_estimator_, rezultatai(pavadinimas) / TESTAVIMAS, list(paieska.classes_)
   kelias.mkdir(parents=True, exist_ok=True)

   pradzia = time.perf_counter()
   y_pred = modelis.predict(X_test)
   prognozes_laikas = time.perf_counter() - pradzia
   # SVC atvejis
   ivertis = modelis.predict_proba(X_test) if hasattr(modelis, "predict_proba") else modelis.decision_function(X_test)

   lenteles.iverciai(y_test, y_pred, ivertis, klases, kelias / "iverciai.csv")
   kreives = roc_pr(y_test, ivertis, klases)
   grafikai.roc_pr_kreives(kreives, kelias / "roc_pr_kreives.png")

   lenteles.klasiu_rodikliai(y_test, y_pred, kreives, kelias / "klasiu_rodikliai.csv")

   km = confusion_matrix(y_test, y_pred, labels=klases)
   lenteles.klaidu_matrica(km, klases, kelias / "klaidu_matrica.csv")
   grafikai.klaidu_matrica(km, klases, pavadinimas, kelias / "klaidu_matrica.png")

   lenteles.klaidingi_objektai(X_test, y_test, y_pred, ivertis, klases, kelias / "klaidingi_objektai.csv")

   i = paieska.best_index_
   suvestine = {
      "klasifikatorius": pavadinimas,
      "parametrai": json.dumps(paieska.best_params_, default=str),
      "CV_macro_F1": (
         f"{paieska.cv_results_['mean_test_f1_macro'][i]:.4f} ± {paieska.cv_results_['std_test_f1_macro'][i]:.4f}"
      ),
      "accuracy": accuracy_score(y_test, y_pred),
      "macro_F1": f1_score(y_test, y_pred, average="macro"),
      "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
      "macro_ROC_AUC": np.mean([c["ROC-AUC"] for c in kreives.values()]),
      "macro_PR_AUC": np.mean([c["PR-AUC"] for c in kreives.values()]),
      "klaidu_sk": int((y_test != y_pred).sum()),
      "mokymo_laikas_s": paieska.cv_results_["mean_fit_time"][i],
      "prognozes_laikas_s": prognozes_laikas,
   }
   lenteles.suvestine(suvestine, kelias.parent / "suvestine.csv")
   return suvestine


def grupes_palyginimas():
   """Suvestinė lentelė ir visų metodų ROC bei PR kreivės (po vieną paveikslą)."""
   BENDRA.mkdir(exist_ok=True)
   lentele = lenteles.grupes_palyginimas(
      KATALOGAS, BENDRA / "grupes_palyginimas.csv", raktas=lambda f: metodo_eile(f.parents[1].name)
   )
   kreives = {}
   for failas in sorted(
      KATALOGAS.glob(f"*/res/{TESTAVIMAS}/iverciai.csv"), key=lambda f: metodo_eile(f.parents[2].name)
   ):
      d = pd.read_csv(failas, index_col="ID")
      klases = [c.removeprefix("ivertis_") for c in d.columns if c.startswith("ivertis_")]
      kreives[failas.parents[2].name] = roc_pr(d["tikra"], d[[f"ivertis_{k}" for k in klases]].to_numpy(), klases)
   grafikai.grupes_roc_kreives(kreives, BENDRA / "grupes_roc_kreives.png")
   grafikai.grupes_pr_kreives(kreives, BENDRA / "grupes_pr_kreives.png")

   dalys = {
      f.parents[2].name: pd.read_csv(f)[PAGRINDINE_METRIKA]
      for f in sorted(KATALOGAS.glob(f"*/res/{MOKYMAS}/cv_dalys.csv"), key=lambda f: metodo_eile(f.parents[2].name))
   }
   grafikai.grupes_boxplot(dalys, PAGRINDINE_METRIKA, BENDRA / "grupes_cv_boxplot.png")
   return lentele


if __name__ == "__main__":
   # Aprašas
   X, y = ikelti()
   dazniai = y.value_counts()
   print(pd.DataFrame({"objektų": dazniai, "dalis_%": (100 * dazniai / len(y)).round(2)}))
   print(
      f"Praleistų reikšmių: {X.isna().sum().sum()}, dublikatų: {X.duplicated().sum()}, "
      f"imb = M/m = {dazniai.max() / dazniai.min():.2f}"
   )
   p = padalijimas(X, y)
   print(pd.crosstab([p["aibe"], p["cv_dalis"]], y))
   # Vienodi visiems metodams: fiksuotas slenkstis, ta pati mokymo aibė
   X_mok = X[p["aibe"] == "mokymas"]
   koreliuoti = KoreliuotuSalinimas().fit(X_mok)
   print(
      f"Pašalinti koreliuoti požymiai (|rho| >= {koreliuoti.slenkstis}, mokymo aibė): "
      f"{len(koreliuoti.pasalinti_)}: {koreliuoti.pasalinti_}"
   )
