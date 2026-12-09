"""Grafikai."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
        linija, = ax_pr.plot(c["recall"], c["precision"], label=f"{k} (AUC = {c['PR-AUC']:.3f})")
        ax_pr.axhline(c["dalis"], ls=":", lw=0.8, color=linija.get_color())
    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax_roc.set(xlabel="FPR (1 - specifiškumas)", ylabel="TPR (jautrumas)", title="ROC kreivės")
    ax_pr.set(xlabel="Jautrumas (recall)", ylabel="Preciziškumas (precision)",
              title="PR kreivės (taškinė linija – klasės dalis)")
    ax_roc.legend(loc="lower right")
    ax_pr.legend(loc="lower left")
    for ax in (ax_roc, ax_pr):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(failas, dpi=150)
    plt.close(fig)
