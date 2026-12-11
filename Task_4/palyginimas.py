"""Grupės palyginimas: suvestinė lentelė ir visų metodų ROC bei PR kreivės."""

import protokolas as pr

if __name__ == "__main__":
   print(pr.grupes_palyginimas().to_string(index=False))
