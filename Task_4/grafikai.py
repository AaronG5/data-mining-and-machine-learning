"""Grafikai."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay


def klaidu_matrica(km, klases, pavadinimas, failas):
   fig, ax = plt.subplots(figsize=(5, 4.5))
   ConfusionMatrixDisplay(km, display_labels=klases).plot(ax=ax, cmap="Blues", colorbar=False)
   ax.set(title=f"{pavadinimas}: klaidų matrica", xlabel="Prognozuota klasė", ylabel="Tikra klasė")
   fig.tight_layout()
   fig.savefig(failas, dpi=150)
   plt.close(fig)


def roc_pr_kreives(kreives, failas):
   fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(12, 5))
   for k, c in kreives.items():
      ax_roc.plot(c["fpr"], c["tpr"], label=f"{k} (AUC = {c['ROC-AUC']:.3f})")
      (linija,) = ax_pr.plot(c["recall"], c["precision"], label=f"{k} (AUC = {c['PR-AUC']:.3f})")
      ax_pr.axhline(c["dalis"], ls=":", lw=0.8, color=linija.get_color())
   ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
   ax_roc.set(xlabel="FPR (1 - specifiškumas)", ylabel="TPR (jautrumas)", title="ROC kreivės")
   ax_pr.set(
      xlabel="Jautrumas (recall)",
      ylabel="Preciziškumas (precision)",
      title="PR kreivės (taškinė linija - klasės dalis)",
   )
   ax_roc.legend(loc="lower right")
   ax_pr.legend(loc="lower left")
   for ax in (ax_roc, ax_pr):
      ax.grid(alpha=0.3)
   fig.tight_layout()
   fig.savefig(failas, dpi=150)
   plt.close(fig)


def grupes_roc_kreives(kreives, failas):
   """kreives: {metodas: {klase: {"fpr", "tpr", "ROC-AUC"}}}. Po vieną poskydį kiekvienai klasei."""
   metodai = list(kreives)
   klases = list(kreives[metodai[0]])
   fig, asys = plt.subplots(1, len(klases), figsize=(5 * len(klases), 5), sharey=True, squeeze=False)
   for ax, k in zip(asys[0], klases):
      for i, m in enumerate(metodai):
         c = kreives[m][k]
         ax.plot(c["fpr"], c["tpr"], color=f"C{i}", label=f"{m} (AUC = {c['ROC-AUC']:.3f})")
      ax.plot([0, 1], [0, 1], "k--", lw=0.8)
      ax.set(title=f"{k} prieš likusias", xlabel="FPR (1 - specifiškumas)")
      ax.legend(loc="lower right")
      ax.grid(alpha=0.3)
   asys[0][0].set_ylabel("TPR (jautrumas)")
   fig.tight_layout()
   fig.savefig(failas, dpi=150)
   plt.close(fig)


def grupes_pr_kreives(kreives, failas):
   """kreives: {metodas: {klase: {"recall", "precision", "PR-AUC", "dalis"}}}. Po vieną poskydį kiekvienai klasei."""
   metodai = list(kreives)
   klases = list(kreives[metodai[0]])
   fig, asys = plt.subplots(1, len(klases), figsize=(5 * len(klases), 5), sharey=True, squeeze=False)
   for ax, k in zip(asys[0], klases):
      for i, m in enumerate(metodai):
         c = kreives[m][k]
         ax.plot(c["recall"], c["precision"], color=f"C{i}", label=f"{m} (AUC = {c['PR-AUC']:.3f})")
      dalis = kreives[metodai[0]][k]["dalis"]
      ax.axhline(dalis, color="k", ls=":", lw=0.8, label=f"klasės dalis ({dalis:.2f})")
      ax.set(title=f"{k} prieš likusias", xlabel="Jautrumas (recall)")
      ax.legend(loc="lower left")
      ax.grid(alpha=0.3)
   asys[0][0].set_ylabel("Preciziškumas (precision)")
   fig.tight_layout()
   fig.savefig(failas, dpi=150)
   plt.close(fig)


def grupes_boxplot(dalys, metrika, failas):
   """dalys: {metodas: metrikos reikšmės CV dalyse}. Pirmasis metodas viršuje."""
   metodai = list(dalys)[::-1]
   fig, ax = plt.subplots(figsize=(8, 1 + 0.8 * len(metodai)))
   ax.boxplot([dalys[m] for m in metodai], orientation="horizontal")
   ax.set_yticks([])
   # SD kaip GridSearchCV (ddof=0), kad sutaptų su suvestine.csv
   for y, m in enumerate(metodai, start=1):
      ax.text(
         1.02,
         y,
         f"{m}: {np.mean(dalys[m]):.4f} ± {np.std(dalys[m]):.4f}",
         transform=ax.get_yaxis_transform(),
         va="center",
      )
   ax.set(xlabel=f"CV {metrika}", title=f"{metrika} pagal CV dalis")
   ax.grid(alpha=0.3)
   fig.tight_layout()
   fig.savefig(failas, dpi=150)
   plt.close(fig)


def parametro_itaka(cv_results, parametras, metrika, failas, pasirinktas=None, log_x=False):
   r = pd.DataFrame(cv_results)
   x = f"param_{parametras}"
   kiti = [c for c in r.columns if c.startswith("param_") and c != x]
   fig, ax = plt.subplots(figsize=(8, 5))
   for reiksmes, g in r.groupby([r[c].map(str) for c in kiti]) if kiti else [((), r)]:
      g = g.sort_values(x)
      vid, sd = g[f"mean_test_{metrika}"], g[f"std_test_{metrika}"]
      pav = ", ".join(f"{c.split('__')[-1]}={v}" for c, v in zip(kiti, reiksmes))  # pyright: ignore[reportArgumentType]
      (linija,) = ax.plot(g[x].astype(float), vid, marker="o", ms=3, label=pav)
      ax.fill_between(g[x].astype(float), vid - sd, vid + sd, alpha=0.12, color=linija.get_color())
   if pasirinktas is not None:
      ax.axvline(pasirinktas, color="k", ls="--", lw=0.8, label=f"pasirinkta: {pasirinktas}")
   ax.set(
      xlabel=parametras.split("__")[-1], ylabel=f"CV {metrika} (vid. ± SD)", title=f"{parametras.split('__')[-1]} įtaka"
   )
   if log_x:
      ax.set_xscale("log")
   ax.legend(fontsize=8)
   ax.grid(alpha=0.3)
   fig.tight_layout()
   fig.savefig(failas, dpi=150)
   plt.close(fig)
