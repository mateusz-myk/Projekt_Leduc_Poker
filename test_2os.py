import argparse
import math
import statistics
import time

from .engine import SilnikGry
from .agents import AgentLosowy, AgentHeurystyczny
from .agent_mcts import AgentMCTS
from .agent_reinforce import AgentReinforce

ZIARNO_BAZOWE_GIER = 2_000_000_000  # poza zakresem ziaren treningowych [0, 10^9)

DOMYSLNE_PARY = [
    ("reinforce", "mcts"),
    ("reinforce", "heurystyczny"),
    ("reinforce", "losowy"),
    ("mcts", "heurystyczny"),
    ("mcts", "losowy"),
    ("heurystyczny", "losowy"),
]


def stworz_agenta(nazwa, ziarno, iteracje_mcts, sciezka_modelu, zachlannie):
    if nazwa == "losowy":
        return AgentLosowy(ziarno)
    if nazwa == "heurystyczny":
        try:
            return AgentHeurystyczny(ziarno)
        except TypeError:
            return AgentHeurystyczny()
    if nazwa == "mcts":
        return AgentMCTS(ziarno, iteracje_mcts)
    if nazwa == "reinforce":
        return AgentReinforce(ziarno, sciezka_modelu, zachlannie)
    raise ValueError(f"Nieznany agent: {nazwa}")


def blad_standardowy(x):
    if len(x) < 2:
        return float("nan")
    return statistics.stdev(x) / math.sqrt(len(x))


def rozegraj_mecz(nazwa_a, agent_a, nazwa_b, agent_b, liczba_rozdan, ziarno):
    wyplaty_a, wyplaty_b = [], []
    czasy = {nazwa_a: 0.0, nazwa_b: 0.0}
    decyzje = {nazwa_a: 0, nazwa_b: 0}
    mapa = {nazwa_a: agent_a, nazwa_b: agent_b}
    t_start = time.time()
    krok_raportu = 500 if liczba_rozdan >= 500 else max(20, liczba_rozdan // 2)

    print(f"\n--- Mecz 2-os: {nazwa_a} vs {nazwa_b} ({liczba_rozdan} rozdan) ---")
    for r in range(liczba_rozdan):
        ustawienie = (nazwa_a, nazwa_b) if r % 2 == 0 else (nazwa_b, nazwa_a)
        gra = SilnikGry(ziarno + r, 2)

        while not gra.koniec:
            g = gra.gracz_na_ruchu()
            nazwa = ustawienie[g]
            obs = gra.obserwuj(g)
            leg = gra.legalne_akcje(g)

            t0 = time.perf_counter()
            akcja = mapa[nazwa].wybierz_akcje(obs, leg)
            dt = time.perf_counter() - t0
            if len(leg) > 1:
                czasy[nazwa] += dt
                decyzje[nazwa] += 1
            gra.wykonaj_ruch(akcja)

        idx_a = 0 if ustawienie[0] == nazwa_a else 1
        wyplaty_a.append(float(gra.wyplaty[idx_a]))
        wyplaty_b.append(float(gra.wyplaty[1 - idx_a]))

        if (r + 1) % krok_raportu == 0 or r + 1 == liczba_rozdan:
            uplynelo = time.time() - t_start
            sr_a = statistics.mean(wyplaty_a)
            print(f"  rozdanie {r + 1}/{liczba_rozdan} ({uplynelo:.0f}s)  {nazwa_a}: {sr_a:+.3f}  {nazwa_b}: {-sr_a:+.3f}")

    return wyplaty_a, wyplaty_b, czasy, decyzje


def rysuj_wykres_2os(historia_meczy, sciezka_png):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Brak matplotlib - pomijam wykres.")
        return

    plt.figure(figsize=(9, 5.5))
    for etykieta, w_a in historia_meczy:
        biezaca, suma = [], 0.0
        for i, x in enumerate(w_a, 1):
            suma += x
            biezaca.append(suma / i)
        plt.plot(range(1, len(w_a) + 1), biezaca, label=etykieta)
    plt.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    plt.xlabel("liczba rozdan")
    plt.ylabel("srednia wyplata pierwszego agenta (zetony)")
    plt.title("Pojedynki 2-osobowe (heads-up): zbieznosc srednich wyplat")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(sciezka_png, dpi=150)
    print(f"Wykres zapisany: {sciezka_png}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rozdan", type=int, default=4000)
    parser.add_argument("--mcts-iters", type=int, default=1000)
    parser.add_argument("--model", default="reinforce.pt")
    parser.add_argument("--zachlannie", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--para", nargs=2, default=None, help="np. --para reinforce mcts")
    parser.add_argument("--wykres", action="store_true")
    parser.add_argument("--wykres-plik", default="turniej_2os.png")
    args = parser.parse_args()

    liczba_rozdan = math.ceil(args.rozdan / 2) * 2
    pary = [tuple(args.para)] if args.para else DOMYSLNE_PARY

    print(f"Turniej 2-osobowy: {liczba_rozdan} rozdan na pare, MCTS {args.mcts_iters} iteracji, "
          f"REINFORCE {'zachlanny' if args.zachlannie else 'stochastyczny'}, model: {args.model}")

    podsumowanie = []
    historia_wykres = []

    for i, (a, b) in enumerate(pary):
        agent_a = stworz_agenta(a, args.seed + i * 10 + 1, args.mcts_iters, args.model, args.zachlannie)
        agent_b = stworz_agenta(b, args.seed + i * 10 + 2, args.mcts_iters, args.model, args.zachlannie)
        w_a, w_b, czasy, decyzje = rozegraj_mecz(a, agent_a, b, agent_b, liczba_rozdan, ZIARNO_BAZOWE_GIER)

        sr_a = statistics.mean(w_a)
        ci_a = 1.96 * blad_standardowy(w_a)
        zero_sum = statistics.mean(w_a) + statistics.mean(w_b)
        ms_a = 1000 * czasy[a] / decyzje[a] if decyzje[a] else float("nan")
        ms_b = 1000 * czasy[b] / decyzje[b] if decyzje[b] else float("nan")
        werdykt = f"{a} istotnie lepszy" if sr_a - ci_a > 0 else (
            f"{b} istotnie lepszy" if sr_a + ci_a < 0 else "brak istotnej roznicy"
        )
        podsumowanie.append((a, b, sr_a, ci_a, zero_sum, ms_a, ms_b, decyzje[a], decyzje[b], werdykt))
        historia_wykres.append((f"{a} vs {b}", w_a))

    print("\n" + "=" * 96)
    print(f"PODSUMOWANIE POJEDYNKOW 2-OSOBOWYCH ({liczba_rozdan} rozdan na pare, rotacja miejsc 50/50)")
    print("=" * 96)
    print(f"{'mecz (A vs B)':<26} {'sr. A':>8} {'+-95% CI':>9} {'ms A':>8} {'ms B':>8}  werdykt")
    for a, b, sr_a, ci_a, zero_sum, ms_a, ms_b, dec_a, dec_b, werdykt in podsumowanie:
        mecz = f"{a} vs {b}"
        print(f"{mecz:<26} {sr_a:>+8.3f} {ci_a:>9.3f} {ms_a:>8.3f} {ms_b:>8.3f}  {werdykt}")

    maks_blad_zero = max(abs(x[4]) for x in podsumowanie)
    print(f"\nKontrola zero-sumowosci (maks. odchylenie): {maks_blad_zero:.6f} (powinno byc 0)")

    for a, b, sr_a, ci_a, zero_sum, ms_a, ms_b, dec_a, dec_b, werdykt in podsumowanie:
        if {a, b} == {"reinforce", "mcts"}:
            ms_mcts = ms_b if b == "mcts" else ms_a
            ms_reinf = ms_a if a == "reinforce" else ms_b
            if ms_reinf > 0:
                print(f"Koszt decyzji (2-os): MCTS jest srednio ~{ms_mcts / ms_reinf:.0f}x wolniejszy od REINFORCE "
                      f"({ms_mcts:.3f} ms vs {ms_reinf:.3f} ms).")

    if args.wykres:
        rysuj_wykres_2os(historia_wykres, args.wykres_plik)


if __name__ == "__main__":
    main()