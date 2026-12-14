import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
FIG_DIR = BASE / "figures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Первичные измерения: угол рассеяния (град) и положение фотопика (номер канала)
theta_deg = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120], dtype=float)
N = np.array([931, 918, 819, 784, 713, 608, 533, 471, 417, 382, 352, 319, 311], dtype=float)

# Погрешности: угол — половина цены деления лимба (1 град), канал — 1% (по описанию установки)
sigma_theta_deg = np.full_like(theta_deg, 1.0)
sigma_theta_rad = np.deg2rad(sigma_theta_deg)
sigma_N = np.round(0.01 * N)  # [9, 9, 8, 8, 7, 6, 5, 5, 4, 4, 4, 3, 3]

E_gamma = 661.66  # кэВ (137Cs)
mc2_tab = 511.00  # кэВ
hc_keV_pm = 1239.842  # кэВ * пм
lambda_C_tab = hc_keV_pm / mc2_tab  # 2.4263 пм

theta_rad = np.deg2rad(theta_deg)
x = 1.0 - np.cos(theta_rad)
sigma_x = np.sin(theta_rad) * sigma_theta_rad

y = 1.0 / N
sigma_y = sigma_N / (N ** 2)

# Метод наименьших квадратов (OLS) для y = A*x + B
n = len(x)
params, cov = np.polyfit(x, y, 1, cov=True)
A, B = params
sigma_A = np.sqrt(cov[0, 0])
sigma_B = np.sqrt(cov[1, 1])
cov_AB = cov[0, 1]

y_fit = A * x + B
residuals = y - y_fit
ss_res = np.sum(residuals ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r2 = 1.0 - ss_res / ss_tot

# Наилучшие значения каналов при 0 и 90 град
N0_best = 1.0 / B
sigma_N0_best = sigma_B / (B ** 2)

inv_N90 = A + B
sigma_inv_N90 = np.sqrt(cov[0, 0] + cov[1, 1] + 2.0 * cov_AB)
N90_best = 1.0 / inv_N90
sigma_N90_best = sigma_inv_N90 / (inv_N90 ** 2)

# Энергия покоя электрона: mc^2 = E_gamma * B / A
mc2_exp = E_gamma * (B / A)
d_A = -E_gamma * B / (A ** 2)
d_B = E_gamma / A
sigma_mc2 = np.sqrt((d_A ** 2) * cov[0, 0] + (d_B ** 2) * cov[1, 1] + 2.0 * d_A * d_B * cov_AB)

rel_diff_pct = (mc2_exp - mc2_tab) / mc2_tab * 100.0
z_score = abs(mc2_exp - mc2_tab) / sigma_mc2

# Комптоновская длина волны
lambda_C_exp = hc_keV_pm / mc2_exp
sigma_lambda_C = lambda_C_exp * (sigma_mc2 / mc2_exp)

# Энергетическая калибровка по N0_best -> E_gamma
k_cal = E_gamma / N0_best  # кэВ / канал
sigma_k_cal = k_cal * (sigma_N0_best / N0_best)
E_exp = k_cal * N
sigma_E_exp = E_exp * np.sqrt((sigma_N / N) ** 2 + (sigma_k_cal / k_cal) ** 2)
E_theor = E_gamma / (1.0 + (E_gamma / mc2_tab) * (1.0 - np.cos(theta_rad)))

# Сохранение сводки в JSON
summary = {
    "n_points": int(n),
    "A_1e3": float(A * 1e3),
    "sigma_A_1e3": float(sigma_A * 1e3),
    "B_1e3": float(B * 1e3),
    "sigma_B_1e3": float(sigma_B * 1e3),
    "R2": float(r2),
    "N0_best": float(N0_best),
    "sigma_N0_best": float(sigma_N0_best),
    "N90_best": float(N90_best),
    "sigma_N90_best": float(sigma_N90_best),
    "k_cal_keV_per_ch": float(k_cal),
    "sigma_k_cal": float(sigma_k_cal),
    "mc2_exp_keV": float(mc2_exp),
    "sigma_mc2_keV": float(sigma_mc2),
    "mc2_tab_keV": float(mc2_tab),
    "rel_diff_pct": float(rel_diff_pct),
    "z_score": float(z_score),
    "lambda_C_exp_pm": float(lambda_C_exp),
    "sigma_lambda_C_pm": float(sigma_lambda_C),
    "lambda_C_tab_pm": float(lambda_C_tab),
}
(DATA_DIR / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

def fmt_ru(val, dec=2):
    return f"{val:.{dec}f}".replace(".", "{,}")

# Макросы чисел для LaTeX
numbers_tex = "\n".join([
    f"\\newcommand{{\\FitA}}{{{fmt_ru(A*1e3, 3)}}}",
    f"\\newcommand{{\\FitAerr}}{{{fmt_ru(sigma_A*1e3, 3)}}}",
    f"\\newcommand{{\\FitB}}{{{fmt_ru(B*1e3, 3)}}}",
    f"\\newcommand{{\\FitBerr}}{{{fmt_ru(sigma_B*1e3, 3)}}}",
    f"\\newcommand{{\\FitRsq}}{{{fmt_ru(r2, 4)}}}",
    f"\\newcommand{{\\NzeroBest}}{{{N0_best:.0f}}}",
    f"\\newcommand{{\\NzeroErr}}{{{sigma_N0_best:.0f}}}",
    f"\\newcommand{{\\NninetyBest}}{{{N90_best:.0f}}}",
    f"\\newcommand{{\\NninetyErr}}{{{sigma_N90_best:.0f}}}",
    f"\\newcommand{{\\Kcal}}{{{fmt_ru(k_cal, 3)}}}",
    f"\\newcommand{{\\KcalErr}}{{{fmt_ru(sigma_k_cal, 3)}}}",
    f"\\newcommand{{\\McExp}}{{{mc2_exp:.0f}}}",
    f"\\newcommand{{\\McErr}}{{{sigma_mc2:.0f}}}",
    f"\\newcommand{{\\McDiffPct}}{{{fmt_ru(abs(rel_diff_pct), 1)}}}",
    f"\\newcommand{{\\McZscore}}{{{fmt_ru(z_score, 1)}}}",
    f"\\newcommand{{\\LamExp}}{{{fmt_ru(lambda_C_exp, 2)}}}",
    f"\\newcommand{{\\LamErr}}{{{fmt_ru(sigma_lambda_C, 2)}}}",
    f"\\newcommand{{\\LamTab}}{{{fmt_ru(lambda_C_tab, 2)}}}",
])
(DATA_DIR / "numbers.tex").write_text(numbers_tex + "\n", encoding="utf-8")

# Строки таблицы данных
rows = []
for i in range(n):
    rows.append(
        f"{int(theta_deg[i])} & {int(N[i])} & {int(sigma_N[i])} & "
        f"{fmt_ru(x[i], 3)} & {fmt_ru(y[i]*1e3, 3)} & {fmt_ru(sigma_y[i]*1e3, 3)} & "
        f"{fmt_ru(E_exp[i], 1)} & {fmt_ru(E_theor[i], 1)} \\\\"
    )
(DATA_DIR / "table.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

# Настройка шрифтов и стиля графиков
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
})

# График 1: 1/N(theta) от (1 - cos theta) + невязки
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(6.8, 5.4), sharex=True,
    gridspec_kw={"height_ratios": [3.2, 1.1], "hspace": 0.08}
)

x_grid = np.linspace(-0.04, 1.56, 200)
y_grid = A * x_grid + B
# Доверительный интервал 1 sigma для прямой
sy_band = np.sqrt((x_grid ** 2) * cov[0, 0] + cov[1, 1] + 2.0 * x_grid * cov_AB)

ax1.fill_between(x_grid, (y_grid - sy_band) * 1e3, (y_grid + sy_band) * 1e3,
                 color="#2b5c8f", alpha=0.16, label=r"Доверительная полоса $\pm 1\sigma$")
ax1.plot(x_grid, y_grid * 1e3, color="#1f4e79", lw=1.6,
         label=rf"МНК: $1/N = ({A*1e3:.3f}\,(1-\cos\theta) + {B*1e3:.3f})\cdot 10^{{-3}}$")
ax1.errorbar(x, y * 1e3, xerr=sigma_x, yerr=sigma_y * 1e3, fmt="o",
             color="#b22222", ecolor="#555555", elinewidth=0.9, capsize=2.5,
             markersize=4.5, zorder=5, label="Экспериментальные точки")

# Отметка при theta = 90 град (1 - cos theta = 1)
ax1.axvline(1.0, color="#888888", ls="--", lw=0.8)
ax1.scatter([0.0, 1.0], [B * 1e3, (A + B) * 1e3], color="#1f4e79", s=28, zorder=6)

ax1.set_ylabel(r"$1/N(\theta),\; 10^{-3}\;\mathrm{кан}^{-1}$")
ax1.grid(True, ls=":", lw=0.6, alpha=0.6)
ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.8)
ax1.text(0.97, 0.08, rf"$R^2 = {r2:.4f}$", transform=ax1.transAxes,
         ha="right", va="bottom", fontsize=9.5,
         bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", lw=0.7))

ax2.axhline(0.0, color="#1f4e79", lw=1.0, ls="-")
ax2.errorbar(x, residuals * 1e3, yerr=sigma_y * 1e3, fmt="s",
             color="#b22222", ecolor="#555555", elinewidth=0.8, capsize=2.0, markersize=3.8)
ax2.set_xlabel(r"$1 - \cos\theta$")
ax2.set_ylabel(r"$\Delta(1/N),\; 10^{-3}$")
ax2.set_xlim(-0.04, 1.56)
ax2.grid(True, ls=":", lw=0.6, alpha=0.6)

fig.tight_layout()
fig.savefig(FIG_DIR / "compton_linear.pdf", bbox_inches="tight")
plt.close(fig)

# График 2: E(theta) от угла рассеяния theta
fig, ax = plt.subplots(figsize=(6.8, 4.0))
th_grid = np.linspace(0, 125, 250)
E_th_grid = E_gamma / (1.0 + (E_gamma / mc2_tab) * (1.0 - np.cos(np.deg2rad(th_grid))))
E_fit_grid = E_gamma / (1.0 + (E_gamma / mc2_exp) * (1.0 - np.cos(np.deg2rad(th_grid))))

ax.plot(th_grid, E_th_grid, color="#2b5c8f", lw=1.6, ls="-",
        label=rf"Теория Комптона ($m_e c^2 = {mc2_tab:.0f}$ кэВ)")
ax.plot(th_grid, E_fit_grid, color="#2e7d32", lw=1.3, ls="--",
        label=rf"Аппроксимация ($m_e c^2 = {mc2_exp:.0f}$ кэВ)")
ax.errorbar(theta_deg, E_exp, xerr=sigma_theta_deg, yerr=sigma_E_exp, fmt="o",
            color="#b22222", ecolor="#555555", elinewidth=0.9, capsize=2.5,
            markersize=4.5, zorder=5, label=r"Эксперимент ($E = k N$)")

ax.set_xlabel(r"Угол рассеяния $\theta$, град")
ax.set_ylabel(r"Энергия рассеянного кванта $E(\theta)$, кэВ")
ax.set_xlim(-4, 126)
ax.set_ylim(180, 710)
ax.grid(True, ls=":", lw=0.6, alpha=0.6)
ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=9)

fig.tight_layout()
fig.savefig(FIG_DIR / "energy_angle.pdf", bbox_inches="tight")
plt.close(fig)

print(json.dumps(summary, indent=2, ensure_ascii=False))
