import argparse
import csv
import os
import random
import time

import torch
from torch.distributions import Categorical
from tqdm import tqdm

from .engine import SilnikGry, MIN_GRACZY, MAX_GRACZY, AKCJE, SKALA_WYPLAT
from .agent_reinforce import SiecPolitykiBaseline, koduj_obserwacje, maska
from .agents import AgentLosowy, AgentHeurystyczny
from .agent_mcts import AgentMCTS



ZIARNO_EWAL = 1_500_000_000

# Pula przeciwnikow dla mix
PULA_MIX_NAZWY = ["mcts", "heurystyczny", "losowy"]
PULA_MIX_WAGI = [0.50, 0.30, 0.20]


def stworz_heurystycznego(ziarno):
    try:
        return AgentHeurystyczny(ziarno)
    except TypeError:
        return AgentHeurystyczny()


def rozegraj_rozdanie_selfplay(siec, n, ziarno):
    """Rozdanie w czystym self-play: siec gra na wszystkich miejscach przy stole."""
    gra = SilnikGry(ziarno, n)
    kroki = [[] for _ in range(n)]
    while not gra.koniec:
        g = gra.gracz_na_ruchu()
        legalne = gra.legalne_akcje(g)
        if len(legalne) == 1:
            gra.wykonaj_ruch(legalne[0])
            continue
        x = koduj_obserwacje(gra.obserwuj(g), legalne)
        logity, v = siec(x, maska(legalne))
        dist = Categorical(logits=logity)
        a = dist.sample()
        kroki[g].append((dist.log_prob(a), dist.entropy(), v))
        gra.wykonaj_ruch(AKCJE[int(a)])
    zwroty = [float(w) / SKALA_WYPLAT for w in gra.wyplaty]
    return kroki, zwroty


def rozegraj_rozdanie_vs_boty(siec, n, ziarno, fotel_sieci, boty):
    """Rozdanie z siecia na jednym losowym fotelu i botami na pozostalych miejscach.
    Gradient liczony jest wylacznie z decyzji podjetych z fotela sieci.
    """
    gra = SilnikGry(ziarno, n)
    kroki_sieci = []
    while not gra.koniec:
        g = gra.gracz_na_ruchu()
        legalne = gra.legalne_akcje(g)
        if len(legalne) == 1:
            gra.wykonaj_ruch(legalne[0])
            continue
        obs = gra.obserwuj(g)
        if g == fotel_sieci:
            x = koduj_obserwacje(obs, legalne)
            logity, v = siec(x, maska(legalne))
            dist = Categorical(logits=logity)
            a = dist.sample()
            kroki_sieci.append((dist.log_prob(a), dist.entropy(), v))
            gra.wykonaj_ruch(AKCJE[int(a)])
        else:
            akcja = boty[g].wybierz_akcje(obs, legalne)
            gra.wykonaj_ruch(akcja)
    wyplata_zetony = float(gra.wyplaty[fotel_sieci])
    zwrot_skalowany = wyplata_zetony / SKALA_WYPLAT
    return kroki_sieci, zwrot_skalowany, wyplata_zetony


def ewaluuj_2os(siec, przeciwnik, liczba_rozdan=400, ziarno=ZIARNO_EWAL):
    """Szybki test 1 na 1 (bez gradientow), aby sledzic wzrost sily sieci w trakcie nauki."""
    rng_ewal = random.Random(ziarno + 999)
    suma_wyplat = 0.0
    siec.eval()
    with torch.no_grad():
        for r in range(liczba_rozdan):
            fotel_sieci = r % 2
            gra = SilnikGry(ziarno + r, 2)
            while not gra.koniec:
                g = gra.gracz_na_ruchu()
                legalne = gra.legalne_akcje(g)
                if len(legalne) == 1:
                    gra.wykonaj_ruch(legalne[0])
                    continue
                obs = gra.obserwuj(g)
                if g == fotel_sieci:
                    x = koduj_obserwacje(obs, legalne)
                    logity, _ = siec(x, maska(legalne))
                    prawd = torch.softmax(logity, dim=-1).tolist()
                    akcja = rng_ewal.choices(AKCJE, weights=prawd, k=1)[0]
                    gra.wykonaj_ruch(akcja)
                else:
                    gra.wykonaj_ruch(przeciwnik.wybierz_akcje(obs, legalne))
            suma_wyplat += float(gra.wyplaty[fotel_sieci])
    siec.train()
    return suma_wyplat / liczba_rozdan


def przygotuj_katalog(sciezka_pliku):
    katalog = os.path.dirname(sciezka_pliku)
    if katalog:
        os.makedirs(katalog, exist_ok=True)


def trenuj_wariant(
    tryb,
    sciezka_modelu,
    sciezka_csv,
    liczba_batchy=5000,
    rozdan_w_batchu=64,
    mcts_iters=100,
    p_mix=0.35,
    udzial_mcts=0.30,
    lr=1e-3,
    beta=0.01,
    ziarno=0,
    eval_co=250,
    eval_rozdan=400,
):
    rng = random.Random(ziarno)
    torch.manual_seed(ziarno)

    przygotuj_katalog(sciezka_modelu)
    przygotuj_katalog(sciezka_csv)

    # Rozmiar wektora wejsciowego 
    gra0 = SilnikGry(0, MAX_GRACZY)
    wymiar = len(koduj_obserwacje(gra0.obserwuj(0), gra0.legalne_akcje(0)))
    siec = SiecPolitykiBaseline(wymiar)
    opt = torch.optim.Adam(siec.parameters(), lr=lr)

    # pula botow raz przed petla 
    boty_mcts = [AgentMCTS(ziarno + 100 + i, mcts_iters) for i in range(MAX_GRACZY)]
    boty_los = [AgentLosowy(ziarno + 200 + i) for i in range(MAX_GRACZY)]
    bot_heur = stworz_heurystycznego(ziarno + 300)

    granica_mcts = int(round(liczba_batchy * udzial_mcts))
    t_start = time.time()

    print(
        f"Start treningu | tryb={tryb} | batchy={liczba_batchy} x {rozdan_w_batchu} rozdan | "
        f"MCTS={mcts_iters} iters | p_mix={p_mix} | udzial_mcts={udzial_mcts}"
    )
    print(f"Model: {sciezka_modelu} | Log CSV: {sciezka_csv}")

    kolumny = [
        "batch",
        "faza",
        "n_graczy",
        "strata_calkowita",
        "strata_polityki",
        "strata_wartosci",
        "entropia",
        "sr_wyplata_vs_boty",
        "eval_2os_heur",
        "eval_2os_losowy",
        "czas_s",
    ]

    krok_druku = 500 if liczba_batchy >= 500 else max(5, liczba_batchy // 4)

    with open(sciezka_csv, "w", newline="", encoding="utf-8") as plik_csv:
        writer = csv.writer(plik_csv)
        writer.writerow(kolumny)

        pasek = tqdm(range(1, liczba_batchy + 1), desc=f"Trening ({tryb})", unit="batch")
        for batch in pasek:
            n = rng.randint(MIN_GRACZY, MAX_GRACZY)

            if tryb == "selfplay":
                faza = "selfplay"
            elif tryb == "mix":
                faza = "mix"
            elif tryb == "mcts_sp":
                faza = "mcts" if batch <= granica_mcts else "selfplay"
            else:
                raise ValueError(f"Nieznany tryb: {tryb}")

            strata_pol, strata_wart, entropia = 0.0, 0.0, 0.0
            liczba_krokow = 0
            wyplaty_vs_boty = []

            for _ in range(rozdan_w_batchu):
                ziarno_rozdania = rng.randrange(10**9)

                # Decyzja, czy to rozdanie gramy w self-play czy przeciwko botom
                if faza == "selfplay":
                    gra_vs_boty = False
                elif faza == "mcts":
                    gra_vs_boty = True
                else:  # faza == "mix"
                    gra_vs_boty = rng.random() < p_mix

                if not gra_vs_boty:
                    kroki, zwroty = rozegraj_rozdanie_selfplay(siec, n, ziarno_rozdania)
                    for g in range(n):
                        G = zwroty[g]
                        for logp, ent, v in kroki[g]:
                            przewaga = G - v.detach()
                            strata_pol = strata_pol - logp * przewaga
                            strata_wart = strata_wart + (v - G) ** 2
                            entropia = entropia + ent
                            liczba_krokow += 1
                else:
                    fotel_sieci = rng.randrange(n)
                    boty_na_stole = [None] * n
                    for g in range(n):
                        if g == fotel_sieci:
                            continue
                        if faza == "mcts":
                            typ_bota = "mcts"
                        else:
                            typ_bota = rng.choices(PULA_MIX_NAZWY, weights=PULA_MIX_WAGI, k=1)[0]

                        if typ_bota == "mcts":
                            boty_na_stole[g] = boty_mcts[g]
                        elif typ_bota == "heurystyczny":
                            boty_na_stole[g] = bot_heur
                        else:
                            boty_na_stole[g] = boty_los[g]

                    kroki_sieci, G, wyplata_zet = rozegraj_rozdanie_vs_boty(
                        siec, n, ziarno_rozdania, fotel_sieci, boty_na_stole
                    )
                    wyplaty_vs_boty.append(wyplata_zet)
                    for logp, ent, v in kroki_sieci:
                        przewaga = G - v.detach()
                        strata_pol = strata_pol - logp * przewaga
                        strata_wart = strata_wart + (v - G) ** 2
                        entropia = entropia + ent
                        liczba_krokow += 1

            if liczba_krokow == 0:
                continue

            strata = (strata_pol + 0.5 * strata_wart - beta * entropia) / liczba_krokow
            opt.zero_grad()
            strata.backward()
            torch.nn.utils.clip_grad_norm_(siec.parameters(), 1.0)
            opt.step()

            s_calk = strata.detach().item()
            s_pol = strata_pol.detach().item() / liczba_krokow
            s_wart = strata_wart.detach().item() / liczba_krokow
            ent_sr = entropia.detach().item() / liczba_krokow
            sr_boty = (
                f"{sum(wyplaty_vs_boty) / len(wyplaty_vs_boty):.4f}"
                if wyplaty_vs_boty
                else ""
            )

            # okresowa szybka ewaluacja 2-os
            rob_eval = eval_co > 0 and (
                batch == 1 or batch % eval_co == 0 or batch == liczba_batchy
            )
            if rob_eval:
                ev_heur = ewaluuj_2os(
                    siec, stworz_heurystycznego(ZIARNO_EWAL + 1), eval_rozdan, ZIARNO_EWAL
                )
                ev_los = ewaluuj_2os(
                    siec, AgentLosowy(ZIARNO_EWAL + 2), eval_rozdan, ZIARNO_EWAL + 100_000
                )
                ev_heur_str = f"{ev_heur:.4f}"
                ev_los_str = f"{ev_los:.4f}"
            else:
                ev_heur_str = ""
                ev_los_str = ""

            czas_s = time.time() - t_start
            writer.writerow([
                batch,
                faza,
                n,
                f"{s_calk:.6f}",
                f"{s_pol:.6f}",
                f"{s_wart:.6f}",
                f"{ent_sr:.6f}",
                sr_boty,
                ev_heur_str,
                ev_los_str,
                f"{czas_s:.2f}",
            ])

            pasek.set_postfix(faza=faza, strata=f"{s_calk:.4f}", ent=f"{ent_sr:.3f}")

            if batch % 100 == 0:
                plik_csv.flush()
                torch.save({"wymiar": wymiar, "wagi": siec.state_dict()}, sciezka_modelu)

            if batch % krok_druku == 0 or batch == liczba_batchy:
                info_eval = (
                    f" | eval 2os vs heur={ev_heur:+.3f}, vs los={ev_los:+.3f}"
                    if rob_eval
                    else ""
                )
                info_boty = f" | vs_boty={float(sr_boty):+.3f}" if sr_boty else ""
                print(
                    f"  [batch {batch:>4}/{liczba_batchy}] ({czas_s:>6.1f}s) "
                    f"faza={faza:<8} strata={s_calk:+.4f} ent={ent_sr:.3f}{info_boty}{info_eval}"
                )

    torch.save({"wymiar": wymiar, "wagi": siec.state_dict()}, sciezka_modelu)
    caly_czas = time.time() - t_start
    print(f"\nZakonczono tryb '{tryb}' w {caly_czas:.1f} s ({caly_czas / 60:.2f} min).")
    print(f"Zapisano wagi: {sciezka_modelu}")
    print(f"Zapisano log:  {sciezka_csv}")
    if liczba_batchy < 5000:
        szac_min = (caly_czas / liczba_batchy) * 5000 / 60.0
        print(f"Szacowany czas pelnego treningu (5000 batchy) na tym komputerze: ~{szac_min:.1f} min.")


def main():
    parser = argparse.ArgumentParser(description="Trening wariantow REINFORCE z logowaniem CSV.")
    parser.add_argument(
        "--tryb",
        required=True,
        choices=["selfplay", "mix", "mcts_sp"],
        help="Rezim treningu: selfplay, mix (pula botow) lub mcts_sp (etapowy)",
    )
    parser.add_argument("--model", default=None, help="Sciezka zapisu wag .pt")
    parser.add_argument("--csv", default=None, help="Sciezka zapisu logu .csv")
    parser.add_argument("--batchy", type=int, default=5000)
    parser.add_argument("--rozdan-w-batchu", type=int, default=64)
    parser.add_argument("--mcts-iters", type=int, default=100)
    parser.add_argument("--p-mix", type=float, default=0.35)
    parser.add_argument("--udzial-mcts", type=float, default=0.30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-co", type=int, default=250)
    parser.add_argument("--eval-rozdan", type=int, default=400)
    args = parser.parse_args()

    sciezka_modelu = args.model or f"reinforce_{args.tryb}.pt"
    sciezka_csv = args.csv or f"wyniki_testow/log_{args.tryb}.csv"

    trenuj_wariant(
        tryb=args.tryb,
        sciezka_modelu=sciezka_modelu,
        sciezka_csv=sciezka_csv,
        liczba_batchy=args.batchy,
        rozdan_w_batchu=args.rozdan_w_batchu,
        mcts_iters=args.mcts_iters,
        p_mix=args.p_mix,
        udzial_mcts=args.udzial_mcts,
        lr=args.lr,
        beta=args.beta,
        ziarno=args.seed,
        eval_co=args.eval_co,
        eval_rozdan=args.eval_rozdan,
    )


if __name__ == "__main__":
    main()