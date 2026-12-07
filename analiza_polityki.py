import os
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .engine import Karta, Obserwacja, AKCJE, SKALA_WYPLAT
from .agent_reinforce import AgentReinforce, koduj_obserwacje, maska

RANGI = ["J", "Q", "K"]
MODELE = [
    ("Self-play (bazowy)", "reinforce.pt"),
    ("Etapowy (mcts_sp)", "reinforce_mcts_sp.pt"),
    ("Pula mieszana (mix)", "reinforce_mix.pt"),
]


def ocen_stan(agent, obs, legalne):
    with torch.no_grad():
        x = koduj_obserwacje(obs, legalne)
        logity, wartosc = agent.siec(x, maska(legalne))
        probs = torch.softmax(logity, dim=-1).tolist()
        v_zetony = float(wartosc.item()) * SKALA_WYPLAT
    return {a: probs[i] * 100.0 for i, a in enumerate(AKCJE)}, v_zetony


def obs_r1_otwarcie(ranga):
    obs = Obserwacja(
        id_gracza=0,
        karta_prywatna=Karta(ranga, 0),
        karta_wspolna=None,
        pula=2,
        wplaty=[1, 1],
        spasowali=[False, False],
        numer_rundy=1,
        historia=[],
        gracz_na_ruchu=0,
    )
    return obs, ["call", "raise"]


def obs_r1_po_podbiciu(ranga):
    obs = Obserwacja(
        id_gracza=1,
        karta_prywatna=Karta(ranga, 0),
        karta_wspolna=None,
        pula=4,
        wplaty=[3, 1],
        spasowali=[False, False],
        numer_rundy=1,
        historia=[(0, "raise", 1, 0)],
        gracz_na_ruchu=1,
    )
    return obs, ["fold", "call", "raise"]


def obs_r2_otwarcie(r_priv, r_wsp):
    obs = Obserwacja(
        id_gracza=0,
        karta_prywatna=Karta(r_priv, 0),
        karta_wspolna=Karta(r_wsp, 1),
        pula=2,
        wplaty=[1, 1],
        spasowali=[False, False],
        numer_rundy=2,
        historia=[(0, "call", 1, 0), (1, "call", 1, 0)],
        gracz_na_ruchu=0,
    )
    return obs, ["call", "raise"]


def main():
    os.makedirs("wyniki_testow", exist_ok=True)
    agenci = {nazwa: AgentReinforce(0, sciezka) for nazwa, sciezka in MODELE}

    # RUNDA 1
    r1_otw = {nazwa: [] for nazwa, _ in MODELE}
    r1_odp = {nazwa: [] for nazwa, _ in MODELE}

    print("=== RUNDA 1 (2 graczy): OTWARCIE GRACZA 0 ===")
    print(f"{'Model':<22} | {'Karta':<5} | {'P(call)%':>8} | {'P(raise)%':>9} | {'V [zet.]':>8}")
    print("-" * 64)
    for nazwa, _ in MODELE:
        for r in range(3):
            p, v = ocen_stan(agenci[nazwa], *obs_r1_otwarcie(r))
            r1_otw[nazwa].append((p, v))
            print(f"{nazwa:<22} | {RANGI[r]:<5} | {p['call']:8.1f} | {p['raise']:9.1f} | {v:+8.2f}")

    print("\n=== RUNDA 1 (2 graczy): REAKCJA GRACZA 1 PO PODBICIU ===")
    print(f"{'Model':<22} | {'Karta':<5} | {'P(fold)%':>8} | {'P(call)%':>8} | {'P(raise)%':>9} | {'V [zet.]':>8}")
    print("-" * 75)
    for nazwa, _ in MODELE:
        for r in range(3):
            p, v = ocen_stan(agenci[nazwa], *obs_r1_po_podbiciu(r))
            r1_odp[nazwa].append((p, v))
            print(f"{nazwa:<22} | {RANGI[r]:<5} | {p['fold']:8.1f} | {p['call']:8.1f} | {p['raise']:9.1f} | {v:+8.2f}")

    # WYKRES 1-  Runda 1
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))
    x = np.arange(len(RANGI))
    szer = 0.25
    kolory = ["#4C72B0", "#DD8452", "#55A868"]

    for idx, (nazwa, _) in enumerate(MODELE):
        vals_raise = [r1_otw[nazwa][r][0]["raise"] for r in range(3)]
        bars1 = ax1.bar(x + (idx - 1) * szer, vals_raise, width=szer, label=nazwa, color=kolory[idx])
        for b in bars1:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5)

        vals_fold = [r1_odp[nazwa][r][0]["fold"] for r in range(3)]
        bars2 = ax2.bar(x + (idx - 1) * szer, vals_fold, width=szer, label=nazwa, color=kolory[idx])
        for b in bars2:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5)

    for ax, tytul, ylabel in [
        (ax1, "Runda 1: otwarcie (Gracz 0)", "Prawdopodobieństwo podbicia P(raise) [%]"),
        (ax2, "Runda 1: reakcja na podbicie (Gracz 1)", "Prawdopodobieństwo spasowania P(fold) [%]"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(["Walet (J)", "Dama (Q)", "Król (K)"])
        ax.set_ylim(0, 112)
        ax.set_ylabel(ylabel)
        ax.set_title(tytul)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    sciezka1 = "wyniki_testow/wykres_polityka_r1.png"
    plt.savefig(sciezka1, dpi=180)
    plt.close(fig)

    # RUNDA 2 MIX
    mix_agent = agenci["Pula mieszana (mix)"]
    macierz_raise = np.zeros((3, 3))
    macierz_v = np.zeros((3, 3))

    print("\n=== RUNDA 2 (model MIX, otwarcie po check-check): P(raise)% i V [zet.] ===")
    for rp in range(3):
        for rw in range(3):
            p, v = ocen_stan(mix_agent, *obs_r2_otwarcie(rp, rw))
            macierz_raise[rp, rw] = p["raise"]
            macierz_v[rp, rw] = v
            print(f"Prywatna={RANGI[rp]}, Wspolna={RANGI[rw]} -> P(raise)={p['raise']:5.1f}%, V={v:+5.2f} zet.")

    # WYKRES 2 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.4))

    im1 = ax1.imshow(macierz_raise, cmap="YlGn", vmin=0, vmax=100)
    ax1.set_title("Aktor: P(raise) [%] w otwarciu Rundy 2")
    for rp in range(3):
        for rw in range(3):
            val = macierz_raise[rp, rw]
            kolor_txt = "white" if val > 62 else "black"
            ax1.text(rw, rp, f"{val:.1f}%", ha="center", va="center", color=kolor_txt, fontweight="bold", fontsize=10.5)
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="[%]")

    vmax = max(1.0, float(np.max(np.abs(macierz_v))))
    im2 = ax2.imshow(macierz_v, cmap="RdYlGn", vmin=-vmax, vmax=vmax)
    ax2.set_title("Krytyk: estymacja wypłaty $V_\\theta(s)$ [żet.]")
    for rp in range(3):
        for rw in range(3):
            val = macierz_v[rp, rw]
            kolor_txt = "white" if abs(val) > 0.72 * vmax else "black"
            ax2.text(rw, rp, f"{val:+.2f}", ha="center", va="center", color=kolor_txt, fontweight="bold", fontsize=10.5)
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label="[żetony]")

    for ax in (ax1, ax2):
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels([f"Wspólna {r}" for r in RANGI])
        ax.set_yticklabels([f"Prywatna {r}" for r in RANGI])

    plt.tight_layout()
    sciezka2 = "wyniki_testow/wykres_polityka_r2_mix.png"
    plt.savefig(sciezka2, dpi=180)
    plt.close(fig)

    print(f"\nZapisano:\n - {sciezka1}\n - {sciezka2}")


if __name__ == "__main__":
    main()

