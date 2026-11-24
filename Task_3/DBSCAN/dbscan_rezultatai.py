import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))  # Task_3/: bendri moduliai
from dbscan import dbscan_matai, parametru_tekstas, pasirinktas_dbscan, zymiu_pavadinimai
from erdves import ERDVES, ERDVIU_PAVADINIMAI, ikelti, normuoti, rez_katalogas, visos_erdves


# Pasirinkto DBSCAN varianto rezultatai kiekvienoje erdvėje: matai ir lentelės
# (grafikai – grafiku_kodas/rezultatu_grafikai.py)

def issaugoti_lenteles(X, klasteriu_zymes, klasiu_zymes, klasiu_pavadinimai, rez):
    grupes = zymiu_pavadinimai(klasteriu_zymes)
    kryz = pd.crosstab(pd.Series(grupes, name="klasteris"),
                       pd.Series(klasiu_pavadinimai[klasiu_zymes], name="klasė"))
    kryz.to_csv(f"{rez}/klasteriai_vs_klases.csv")
    print("\nKlasteriai vs tikrosios klasės:\n", kryz)

    normuoti(X).groupby(grupes, observed=True).median().T.to_csv(f"{rez}/klasteriu_profiliai.csv")
    X.groupby(grupes, observed=True).agg(["median", "mean", "std"]).T.to_csv(
        f"{rez}/klasteriu_statistikos_originalios.csv")
    print("\nKlasterių medianos (originalūs vienetai):\n",
          X.groupby(grupes, observed=True).median().T.round(3).to_string())


def main():
    X, klasiu_zymes, klasiu_pavadinimai = ikelti()
    erdves = visos_erdves(X)

    for erdve in ERDVES:
        Xv, rez = erdves[erdve], rez_katalogas(erdve)
        klasteriu_zymes, eps, ms = pasirinktas_dbscan(Xv, erdve)

        print(f"\n{'=' * 70}\n{ERDVIU_PAVADINIMAI[erdve]}: DBSCAN {parametru_tekstas(eps, ms)}")
        print(pd.Series(dbscan_matai(Xv, klasteriu_zymes, klasiu_zymes)).round(3).to_string())
        issaugoti_lenteles(X, klasteriu_zymes, klasiu_zymes, klasiu_pavadinimai, rez)


if __name__ == "__main__":
    main()
