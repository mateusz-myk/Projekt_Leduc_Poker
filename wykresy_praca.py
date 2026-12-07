import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


KATALOG = "wyniki_testow"


def srednia_kroczaca(wartosci, okno=100):
    wynik = []
    suma = 0.0
    for i, x in enumerate(wartosci):
        suma += x
        if i >= okno:
            suma -= wartosci[i - okno]
            wynik.append(suma / okno)
        else:
            wynik.append(suma / (i + 1))
    return wynik


def wczytaj_csv(sciezka):
    batche, entropia = [], []
    eval_b, eval_heur = [], []
    with open(sciezka, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            b = int(row["batch"])
            batche.append(b)
            entropia.append(float(row["entropia"]))
            if row["eval_2os_heur"] != "":
                eval_b.append(b)
                eval_heur.append(float(row["eval_2os_heur"]))
    return batche, entropia, eval_b, eval_heur


def wykres_exp3_skalowanie():
    iteracje = [100, 500, 1000, 2000]
    mcts_sr = [0.699, 0.731, 0.768, 0.684]
    mcts_ci = [0.187, 0.183, 0.178, 0.172]
    mcts_ms = [1.717, 8.811, 18.063, 36.875]
    reinf_sr = [0.883, 0.901, 0.872, 0.833]
    reinf_ci = [0.194, 0.191, 0.188, 0.186]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))

    ax1.errorbar(
        iteracje, mcts_sr, yerr=mcts_ci, fmt="-o", capsize=5,
        linewidth=2, markersize=6, color="#1f77b4", label="IS-MCTS (±95% CI)"
    )
    ax1.errorbar(
        iteracje, reinf_sr, yerr=reinf_ci, fmt="--s", capsize=5,
        linewidth=1.8, markersize=5, color="#2ca02c", label="REINFORCE bazowy (±95% CI)"
    )
    ax1.set_xticks(iteracje)
    ax1.set_xlabel("Liczba iteracji IS-MCTS na decyzję")
    ax1.set_ylabel("Średnia wypłata na rozdanie [żetony]")
    ax1.set_title("Skuteczność gry (turniej 3-os., 6000 rozdań)")
    ax1.set_ylim(0.35, 1.20)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower right")

    ax2.plot(iteracje, mcts_ms, "-o", linewidth=2, markersize=6, color="#d62728", label="IS-MCTS")
    for x, y in zip(iteracje, mcts_ms):
        ax2.annotate(f"{y:.1f} ms", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax2.axhline(0.074, color="#2ca02c", linestyle="--", linewidth=1.6, label="REINFORCE (~0,07 ms)")
    ax2.set_xticks(iteracje)
    ax2.set_xlabel("Liczba iteracji IS-MCTS na decyzję")
    ax2.set_ylabel("Średni czas jednej decyzji [ms]")
    ax2.set_title("Koszt obliczeniowy decyzji")
    ax2.set_ylim(0, 43)
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper left")

    fig.suptitle("Eksperyment 3: Wpływ budżetu iteracji IS-MCTS na jakość i czas gry", fontsize=12, fontweight="bold")
    plt.tight_layout()
    sciezka = os.path.join(KATALOG, "wykres_exp3_mcts_skalowanie.png")
    plt.savefig(sciezka, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Zapisano: {sciezka}")


def wykres_exp5_krzywe_uczenia():
    serie = [
        ("Self-play (bazowy)", os.path.join(KATALOG, "log_selfplay.csv"), "#1f77b4"),
        ("Etapowy (30% MCTS → 70% SP)", os.path.join(KATALOG, "log_mcts_sp.csv"), "#ff7f0e"),
        ("Pula mieszana (35% boty)", os.path.join(KATALOG, "log_mix.csv"), "#2ca02c"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

    for etykieta, plik, kolor in serie:
        b, ent, eb, eh = wczytaj_csv(plik)
        ax1.plot(b, srednia_kroczaca(ent, okno=100), label=etykieta, color=kolor, linewidth=2)
        ax2.plot(eb, eh, "-o", markersize=3.5, label=etykieta, color=kolor, linewidth=1.8)

    ax1.axvline(1500, color="gray", linestyle=":", linewidth=1.3, label="Przejście MCTS → SP (batch 1500)")
    ax1.set_xlabel("Numer paczki (batch)")
    ax1.set_ylabel("Entropia polityki H(π) [naty]")
    ax1.set_title("Ewolucja entropii polityki (średnia krocząca 100)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2.axhline(0.0, color="black", linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.axvline(1500, color="gray", linestyle=":", linewidth=1.3)
    ax2.set_xlabel("Numer paczki (batch)")
    ax2.set_ylabel("Średnia wypłata 2-os. [żetony]")
    ax2.set_title("Ewaluacja w trakcie nauki: 1 na 1 vs Heurystyczny (400 rozd.)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8.5, loc="lower right")

    fig.suptitle("Przebieg treningu trzech wariantów sieci REINFORCE (5000 paczek)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    sciezka = os.path.join(KATALOG, "wykres_exp5_krzywe_uczenia.png")
    plt.savefig(sciezka, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Zapisano: {sciezka}")


def wykres_exp5_porownanie_modeli():
    kategorie = [
        "2-os.:\nvs IS-MCTS",
        "2-os.:\nvs Heurystyczny",
        "2-os.:\nvs Losowy",
        "3-os.:\nwynik w turnieju",
    ]
    dane = {
        "Self-play (bazowy)":     ([-0.404, -0.094, 0.949, 0.872], [0.142, 0.119, 0.156, 0.188], "#1f77b4"),
        "Etapowy (MCTS → SP)":    ([-0.203,  0.078, 1.051, 0.586], [0.139, 0.130, 0.172, 0.208], "#ff7f0e"),
        "Pula mieszana (mix)":    ([ 0.157,  0.646, 0.977, 1.040], [0.115, 0.079, 0.138, 0.169], "#2ca02c"),
    }

    x = list(range(len(kategorie)))
    szer = 0.25

    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, (etykieta, (sr, ci, kolor)) in enumerate(dane.items()):
        poz = [p + (i - 1) * szer for p in x]
        slupki = ax.bar(poz, sr, width=szer, yerr=ci, capsize=4, label=etykieta, color=kolor, alpha=0.88)
        for s, val, err in zip(slupki, sr, ci):
            y_txt = val + err + 0.04 if val >= 0 else val - err - 0.09
            ax.text(
                s.get_x() + s.get_width() / 2, y_txt, f"{val:+.2f}",
                ha="center", va="bottom" if val >= 0 else "top", fontsize=8.5, fontweight="bold"
            )

    ax.axhline(0, color="black", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(kategorie, fontsize=10)
    ax.set_ylabel("Średnia wypłata sieci REINFORCE [żetony / rozdanie]")
    ax.set_title("Porównanie reżimów treningu REINFORCE (słupki błędów: ±95% CI)", fontsize=12, fontweight="bold")
    ax.set_ylim(-0.72, 1.45)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left")

    plt.tight_layout()
    sciezka = os.path.join(KATALOG, "wykres_exp5_porownanie_modeli.png")
    plt.savefig(sciezka, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Zapisano: {sciezka}")


if __name__ == "__main__":
    os.makedirs(KATALOG, exist_ok=True)
    wykres_exp3_skalowanie()
    wykres_exp5_krzywe_uczenia()
    wykres_exp5_porownanie_modeli()