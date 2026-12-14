import csv
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
FIG_DIR = BASE / "figures"

RHO = {
    "Al": 2.70,
    "Fe": 7.87,
    "Pb": 11.34,
}

NAMES_RU = {
    "Al": "Алюминий (Al)",
    "Fe": "Железо (Fe)",
    "Pb": "Свинец (Pb)",
}

# Таблица V.4 практикума МФТИ: E_gamma (МэВ) -> mu (см^-1)
TABLE_V4_E = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 5.0])
TABLE_V4_MU = {
    "Al": np.array([0.456, 0.329, 0.281, 0.250, 0.228, 0.210, 0.184, 0.166, 0.135, 0.117, 0.076]),
    "Fe": np.array([2.928, 1.149, 0.787, 0.740, 0.661, 0.605, 0.526, 0.471, 0.382, 0.337, 0.246]),
    "Pb": np.array([62.03, 10.68, 4.275, 2.495, 1.724, 1.349, 0.982, 0.798, 0.581, 0.518, 0.483]),
}


def load_data():
    rows = []
    with open(DATA_DIR / "raw_measurements.csv", "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({
                "material": r["material"],
                "plates": int(r["plates"]),
                "d_plate": float(r["thickness_per_plate_cm"]),
                "l": float(r["l_cm"]),
                "sigma_l": float(r["sigma_l_cm"]),
                "N": int(r["N"]),
                "t": float(r["t_s"]),
            })
    return rows


def wls_effective(x, y, sigma_y, sigma_x, n_iter=15):
    """Weighted linear regression y = a + b*x with effective variance sigma_y^2 + (b*sigma_x)^2."""
    w = 1.0 / (sigma_y ** 2)
    b = 0.0
    for _ in range(n_iter):
        w = 1.0 / (sigma_y ** 2 + (b * sigma_x) ** 2)
        S = np.sum(w)
        Sx = np.sum(w * x)
        Sy = np.sum(w * y)
        Sxx = np.sum(w * x * x)
        Sxy = np.sum(w * x * y)
        delta = S * Sxx - Sx * Sx
        a = (Sxx * Sy - Sx * Sxy) / delta
        b = (S * Sxy - Sx * Sy) / delta
    sigma_a = math.sqrt(Sxx / delta)
    sigma_b = math.sqrt(S / delta)
    chi2 = float(np.sum(w * (y - (a + b * x)) ** 2))
    ndof = len(x) - 2
    chi2_red = chi2 / ndof if ndof > 0 else 0.0
    return a, b, sigma_a, sigma_b, chi2, ndof, chi2_red


def estimate_energy(mat, mu_val, sigma_mu):
    """Estimate E_gamma from Table V.4 using log-log interpolation on [0.2, 2.0] MeV."""
    # Restrict to monotonic decreasing region [0.2, 2.0] MeV
    mask = (TABLE_V4_E >= 0.2) & (TABLE_V4_E <= 2.0)
    E_sub = TABLE_V4_E[mask]
    mu_sub = TABLE_V4_MU[mat][mask]
    # mu_sub is decreasing with E_sub; reverse for np.interp
    log_mu_rev = np.log(mu_sub[::-1])
    log_E_rev = np.log(E_sub[::-1])

    def E_from_mu(m):
        return float(np.exp(np.interp(np.log(m), log_mu_rev, log_E_rev)))

    E_c = E_from_mu(mu_val)
    E_hi = E_from_mu(max(mu_val - sigma_mu, mu_sub[-1]))
    E_lo = E_from_mu(min(mu_val + sigma_mu, mu_sub[0]))
    sigma_E = 0.5 * abs(E_hi - E_lo)
    return E_c, sigma_E


def main():
    rows = load_data()
    bg = [r for r in rows if r["material"] == "bg"][0]
    n_bg = bg["N"] / bg["t"]
    sigma_bg = math.sqrt(bg["N"]) / bg["t"]
    print(f"Background: N={bg['N']}, t={bg['t']} s -> n_bg = {n_bg:.2f} +/- {sigma_bg:.2f} s^-1")

    results = {}
    processed_rows = []
    for mat in ["Al", "Fe", "Pb"]:
        sub = [r for r in rows if r["material"] == mat]
        l_arr = np.array([r["l"] for r in sub])
        sl_arr = np.array([r["sigma_l"] for r in sub])
        n_arr = np.array([r["N"] / r["t"] - n_bg for r in sub])
        sn_arr = np.array([math.sqrt(r["N"] / (r["t"] ** 2) + bg["N"] / (bg["t"] ** 2)) for r in sub])
        y_arr = np.log(n_arr)
        sy_arr = sn_arr / n_arr

        for r, n_v, sn_v, y_v, sy_v in zip(sub, n_arr, sn_arr, y_arr, sy_arr):
            processed_rows.append({**r, "n": n_v, "sigma_n": sn_v, "ln_n": y_v, "sigma_ln_n": sy_v})

        a, b, sa, sb, chi2, ndof, chi2_red = wls_effective(l_arr, y_arr, sy_arr, sl_arr)
        mu = -b
        sigma_mu = sb
        mu_mass = mu / RHO[mat]
        sigma_mu_mass = sigma_mu / RHO[mat]
        d_half = math.log(2.0) / mu
        sigma_d_half = d_half * (sigma_mu / mu)
        n0_est = math.exp(a)
        sigma_n0_est = n0_est * sa
        E_est, sigma_E_est = estimate_energy(mat, mu, sigma_mu)

        results[mat] = {
            "l": l_arr, "sl": sl_arr, "n": n_arr, "sn": sn_arr, "y": y_arr, "sy": sy_arr,
            "a": a, "sa": sa, "mu": mu, "sigma_mu": sigma_mu,
            "mu_mass": mu_mass, "sigma_mu_mass": sigma_mu_mass,
            "d_half": d_half, "sigma_d_half": sigma_d_half,
            "n0": n0_est, "sigma_n0": sigma_n0_est,
            "chi2": chi2, "ndof": ndof, "chi2_red": chi2_red,
            "E": E_est, "sigma_E": sigma_E_est,
        }
        print(
            f"{mat}: mu = {mu:.4f} +/- {sigma_mu:.4f} cm^-1 | "
            f"mu/rho = {mu_mass:.4f} +/- {sigma_mu_mass:.4f} cm^2/g | "
            f"d_1/2 = {d_half:.3f} +/- {sigma_d_half:.3f} cm | "
            f"n0 = {n0_est:.0f} +/- {sigma_n0_est:.0f} s^-1 | "
            f"chi2/ndof = {chi2:.2f}/{ndof} ({chi2_red:.2f}) | "
            f"E = {E_est:.3f} +/- {sigma_E_est:.3f} MeV"
        )

    # Weighted mean of E_gamma
    Es = np.array([results[m]["E"] for m in ["Al", "Fe", "Pb"]])
    sEs = np.array([results[m]["sigma_E"] for m in ["Al", "Fe", "Pb"]])
    wE = 1.0 / (sEs ** 2)
    E_mean = float(np.sum(wE * Es) / np.sum(wE))
    sigma_E_mean = float(1.0 / math.sqrt(np.sum(wE)))
    print(f"Weighted mean E_gamma = {E_mean:.3f} +/- {sigma_E_mean:.3f} MeV")

    # Plotting: 1) Three-panel attenuation fit
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), dpi=300)
    colors = {"Al": "#1f77b4", "Fe": "#d62728", "Pb": "#2ca02c"}
    for ax, mat in zip(axes, ["Al", "Fe", "Pb"]):
        res = results[mat]
        x = res["l"]
        y = res["y"]
        sy_eff = np.sqrt(res["sy"] ** 2 + (res["mu"] * res["sl"]) ** 2)
        ax.errorbar(x, y, yerr=sy_eff, xerr=res["sl"], fmt="o", color=colors[mat],
                    markersize=4.5, capsize=3, elinewidth=1.0, label="Эксперимент")
        x_line = np.linspace(0.0, float(np.max(x)) * 1.06, 100)
        y_line = res["a"] - res["mu"] * x_line
        ax.plot(x_line, y_line, "-", color="black", linewidth=1.3,
                label=rf"$\mu = {res['mu']:.3f} \pm {res['sigma_mu']:.3f}\ \text{{см}}^{{-1}}$")
        ax.set_title(NAMES_RU[mat], fontsize=10.5, fontweight="bold")
        ax.set_xlabel(r"Толщина поглотителя $l$, см")
        if mat == "Al":
            ax.set_ylabel(r"$\ln(n,\ \text{имп/с})$")
        ax.legend(frameon=True, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "attenuation_fit.pdf")
    plt.close(fig)

    # Plotting: 2) Energy determination from Table V.4
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=300)
    E_grid = np.geomspace(0.2, 2.0, 200)
    for mat in ["Pb", "Fe", "Al"]:
        mask = (TABLE_V4_E >= 0.2) & (TABLE_V4_E <= 2.0)
        E_sub = TABLE_V4_E[mask]
        mu_sub = TABLE_V4_MU[mat][mask]
        mu_interp = np.exp(np.interp(np.log(E_grid), np.log(E_sub), np.log(mu_sub)))
        ax.plot(E_grid, mu_interp, "-", color=colors[mat], linewidth=1.6, label=f"{mat} (табл. V.4)")
        ax.plot(E_sub, mu_sub, "s", color=colors[mat], markersize=3.8, alpha=0.7)

        res = results[mat]
        ax.errorbar([res["E"]], [res["mu"]], xerr=[res["sigma_E"]], yerr=[res["sigma_mu"]],
                    fmt="o", color=colors[mat], markeredgecolor="black", markersize=6.5,
                    capsize=3.5, elinewidth=1.2, zorder=5)

    ax.axvline(0.6617, color="gray", linestyle=":", linewidth=1.2, label=r"$^{137}\mathrm{Cs}$ ($0{,}662$ МэВ)")
    ax.axvline(E_mean, color="black", linestyle="--", linewidth=1.1,
               label=rf"Средневзвеш. $E_\gamma = {E_mean:.3f} \pm {sigma_E_mean:.3f}$ МэВ")
    ax.set_yscale("log")
    ax.set_xlim(0.25, 1.6)
    ax.set_ylim(0.12, 6.0)
    ax.set_xlabel(r"Энергия $\gamma$-квантов $E_\gamma$, МэВ")
    ax.set_ylabel(r"Линейный коэффициент ослабления $\mu$, см$^{-1}$")
    ax.set_title(r"Определение энергии $\gamma$-излучения по таблице V.4", fontsize=10.5, fontweight="bold")
    ax.legend(frameon=True, fontsize=8.5, ncol=2, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "mu_vs_energy.pdf")
    plt.close(fig)

    # Save LaTeX numbers and tables
    def fmt_ru(val, dec):
        return f"{val:.{dec}f}".replace(".", "{,}")

    with open(DATA_DIR / "numbers.tex", "w", encoding="utf-8") as f:
        f.write(f"\\newcommand{{\\Nbg}}{{{bg['N']}}}\n")
        f.write(f"\\newcommand{{\\tbg}}{{{int(bg['t'])}}}\n")
        f.write(f"\\newcommand{{\\nbg}}{{{fmt_ru(n_bg, 2)}}}\n")
        f.write(f"\\newcommand{{\\snbg}}{{{fmt_ru(sigma_bg, 2)}}}\n")
        f.write(f"\\newcommand{{\\Emean}}{{{fmt_ru(E_mean, 3)}}}\n")
        f.write(f"\\newcommand{{\\sEmean}}{{{fmt_ru(sigma_E_mean, 3)}}}\n")
        for mat in ["Al", "Fe", "Pb"]:
            r = results[mat]
            f.write(f"\\newcommand{{\\mu{mat}}}{{{fmt_ru(r['mu'], 3)}}}\n")
            f.write(f"\\newcommand{{\\smu{mat}}}{{{fmt_ru(r['sigma_mu'], 3)}}}\n")
            f.write(f"\\newcommand{{\\mumass{mat}}}{{{fmt_ru(r['mu_mass'], 4)}}}\n")
            f.write(f"\\newcommand{{\\smumass{mat}}}{{{fmt_ru(r['sigma_mu_mass'], 4)}}}\n")
            f.write(f"\\newcommand{{\\dhalf{mat}}}{{{fmt_ru(r['d_half'], 3)}}}\n")
            f.write(f"\\newcommand{{\\sdhalf{mat}}}{{{fmt_ru(r['sigma_d_half'], 3)}}}\n")
            f.write(f"\\newcommand{{\\nzero{mat}}}{{{int(round(r['n0']))}}}\n")
            f.write(f"\\newcommand{{\\snzero{mat}}}{{{int(round(r['sigma_n0']))}}}\n")
            f.write(f"\\newcommand{{\\E{mat}}}{{{fmt_ru(r['E'], 3)}}}\n")
            f.write(f"\\newcommand{{\\sE{mat}}}{{{fmt_ru(r['sigma_E'], 3)}}}\n")
            f.write(f"\\newcommand{{\\chired{mat}}}{{{fmt_ru(r['chi2_red'], 2)}}}\n")

    # Table of raw & processed measurements
    with open(DATA_DIR / "measurements_table.tex", "w", encoding="utf-8") as f:
        for mat in ["Al", "Fe", "Pb"]:
            sub = [r for r in processed_rows if r["material"] == mat]
            for i, r in enumerate(sub):
                mat_cell = mat if i == 0 else ""
                f.write(
                    f"{mat_cell} & {r['plates']} & {fmt_ru(r['l'], 2)} & {fmt_ru(r['sigma_l'], 3)} & "
                    f"{r['N']} & {int(r['t'])} & {fmt_ru(r['n'], 1)} & {fmt_ru(r['sigma_n'], 1)} & "
                    f"{fmt_ru(r['ln_n'], 4)} & {fmt_ru(r['sigma_ln_n'], 4)} \\\\\n"
                )
            if mat != "Pb":
                f.write("\\midrule\n")

    # Summary table
    with open(DATA_DIR / "summary_table.tex", "w", encoding="utf-8") as f:
        for mat in ["Al", "Fe", "Pb"]:
            r = results[mat]
            f.write(
                f"{NAMES_RU[mat]} & {fmt_ru(RHO[mat], 2)} & "
                f"${fmt_ru(r['mu'], 3)} \\pm {fmt_ru(r['sigma_mu'], 3)}$ & "
                f"${fmt_ru(r['mu_mass'], 4)} \\pm {fmt_ru(r['sigma_mu_mass'], 4)}$ & "
                f"${fmt_ru(r['d_half'], 3)} \\pm {fmt_ru(r['sigma_d_half'], 3)}$ & "
                f"${int(round(r['n0']))} \\pm {int(round(r['sigma_n0']))}$ & "
                f"${fmt_ru(r['E'], 3)} \\pm {fmt_ru(r['sigma_E'], 3)}$ & "
                f"{fmt_ru(r['chi2_red'], 2)} \\\\\n"
            )


if __name__ == "__main__":
    main()
