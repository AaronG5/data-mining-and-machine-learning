import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))  # Task_3/: bendri moduliai
from erdves import ERDVES, ERDVIU_PAVADINIMAI, ikelti, rez_katalogas, visos_erdves
from grafiku_kodas.grafikai import issaugoti, piesti_kelio_kreive
from kelio_metodas import MIN_SAMPLES


# Kelio kreivės visoms min_samples reikšmėms vienoje erdvėje; grąžina kelio eps lentelę
def piesti_erdves_kelius(X, rez, pavadinimas):
    _, asys = plt.subplots(1, len(MIN_SAMPLES), figsize=(3.8 * len(MIN_SAMPLES), 4))
    kelio_rez = {ms: piesti_kelio_kreive(ax, X, ms) for ax, ms in zip(asys, MIN_SAMPLES)}
    plt.suptitle(pavadinimas)
    issaugoti(f"{rez}/kelio_metodas.png")
    return pd.Series(kelio_rez, name="eps").rename_axis("min_samples")


def main():
    erdves = visos_erdves(ikelti().pozymiai_nenormuoti)
    for erdve in ERDVES:
        rez = rez_katalogas(erdve)
        lentele = piesti_erdves_kelius(erdves[erdve], rez, ERDVIU_PAVADINIMAI[erdve])
        lentele.to_csv(f"{rez}/kelio_eps.csv")
        print(f"\n{ERDVIU_PAVADINIMAI[erdve]}:\n{lentele.round(3).to_string()}")


if __name__ == "__main__":
    main()
