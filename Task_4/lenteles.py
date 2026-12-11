"""Lentelės."""

import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report


def cv_pradiniai_param(rezultatai, metrikos, failas):
   pd.DataFrame(
      {m: [f"{rezultatai[f'test_{m}'].mean():.4f} ± {rezultatai[f'test_{m}'].std():.4f}"] for m in metrikos}
   ).to_csv(failas, index=False)


def cv_visi_param(cv_results, metrikos, pagrindine, failas):
   r = pd.DataFrame(cv_results)
   r["params"] = r["params"].apply(lambda d: json.dumps(d, default=str))
   stulpeliai = (
      ["params"]
      + [f"{s}_test_{m}" for m in metrikos for s in ("mean", "std")]
      + [f"mean_train_{pagrindine}", "mean_fit_time", f"rank_test_{pagrindine}"]
   )
   r[stulpeliai].sort_values(f"rank_test_{pagrindine}").to_csv(  # pyright: ignore[reportCallIssue]
      failas,
      index=False,
      float_format="%.4f",
   )


def cv_dalys(cv_results, indeksas, metrika, failas):
   """Pasirinkto parametrų derinio metrikos reikšmės kiekvienoje CV dalyje."""
   dalys = [k for k in cv_results if k.startswith("split") and k.endswith(f"_test_{metrika}")]
   # Be apvalinimo, kad grupės grafike vid. ± SD sutaptų su suvestine.csv
   pd.DataFrame({"dalis": range(1, len(dalys) + 1), metrika: [cv_results[k][indeksas] for k in dalys]}).to_csv(
      failas, index=False
   )


def klasiu_rodikliai(y_test, y_pred, kreives, failas):
   ataskaita = pd.DataFrame(classification_report(y_test, y_pred, output_dict=True)).T
   for k, c in kreives.items():
      ataskaita.loc[k, ["ROC-AUC", "PR-AUC"]] = c["ROC-AUC"], c["PR-AUC"]
   ataskaita.to_csv(failas, float_format="%.4f")


def klaidu_matrica(km, klases, failas):
   pd.DataFrame(km, index=klases, columns=klases).rename_axis("tikra \\ prognozė").to_csv(failas)


def iverciai(y_test, y_pred, ivertis, klases, failas):
   pd.concat(
      [
         y_test.rename("tikra"),
         pd.Series(y_pred, y_test.index, name="prognoze"),
         pd.DataFrame(ivertis, y_test.index, [f"ivertis_{k}" for k in klases]),
      ],
      axis=1,
   ).to_csv(failas)


def klaidingi_objektai(X_test, y_test, y_pred, ivertis, klases, failas):
   lentele = pd.concat(
      [
         y_test.rename("tikra"),
         pd.Series(y_pred, X_test.index, name="prognoze"),
         pd.DataFrame(ivertis, X_test.index, [f"ivertis_{k}" for k in klases]),
         X_test,
      ],
      axis=1,
   )
   lentele[y_test != y_pred].to_csv(failas, float_format="%.4f")


def suvestine(eilute, failas):
   pd.DataFrame([eilute]).to_csv(failas, index=False, float_format="%.4f")


def grupes_palyginimas(rezultatai_katalogas, failas, raktas=None):
   katalogas = Path(rezultatai_katalogas)
   lentele = pd.concat(map(pd.read_csv, sorted(katalogas.glob("*/res/suvestine.csv"), key=raktas)))
   lentele.to_csv(failas, index=False, float_format="%.4f")
   return lentele
