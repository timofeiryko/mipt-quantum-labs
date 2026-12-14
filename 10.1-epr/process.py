import math
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Пути
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(BASE_DIR, 'figures')
DATA_DIR = os.path.join(BASE_DIR, 'data')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


# Фундаментальные константы (CODATA)
h = 6.62607015e-34        # Дж*с
mu_B = 9.2740100783e-24   # Дж/Тл
mu_0 = 4.0 * math.pi * 1e-7  # Гн/м

# ==============================================================================
# 1. Первичные экспериментальные данные
# ==============================================================================

# Параметры катушек
N_main = 5500
D_main = 0.25            # м
s_D_main = 0.01          # м
R_coil = D_main / 2.0    # м
s_R_coil = s_D_main / 2.0

N_mod = 1500
D_mod = 0.30             # м
s_D_mod = 0.01           # м

N_probe = 49
d_probe = 14.9e-3        # м (14.9 мм)
s_d_probe = 0.1e-3       # м (0.1 мм)

R_shunt = 0.75           # Ом (резистор в цепи основных катушек)
nu_mod = 50.0            # Гц (частота модуляции / сети)

# Настройка ВЧ-контура и добротность
nu_0 = 125.3             # МГц
s_nu_0 = 0.2             # МГц
nu_minus = 124.6         # МГц
nu_plus = 125.9          # МГц
s_nu_half = 0.2          # МГц

dnu_Q = nu_plus - nu_minus
s_dnu_Q = math.sqrt(s_nu_half**2 + s_nu_half**2)
Q = nu_0 / dnu_Q
s_Q = Q * math.sqrt((s_nu_0 / nu_0)**2 + (s_dnu_Q / dnu_Q)**2)

# Резонансное напряжение на резисторе R
U_R_res = 93.3           # мВ
s_U_R_res = 0.7          # мВ

# Калибровочные измерения (U_R в мВ, ЭДС пробной катушки в мВ)
U_R_cal = np.array([3.52, 5.35, 7.14, 8.90, 10.53])     # мВ
E_front = np.array([0.46, 0.61, 0.83, 1.06, 1.25])      # мВ
E_back  = np.array([0.42, 0.69, 0.87, 1.08, 1.26])      # мВ
E_mean  = 0.5 * (E_front + E_back)                      # мВ

# Коэффициент перевода действующей ЭДС (в В) в действующее поле B_rms (в Тл):
# E_rms = (pi^2 / 2) * d^2 * N_probe * nu_mod * B_rms
C_probe = 2.0 / (math.pi**2 * d_probe**2 * N_probe * nu_mod)  # Тл / В = мТ / мВ
B_cal = C_probe * E_mean                                       # мТ

# Погрешность точек калибровки (случайный разброс перед/зад + приборная 0.02 мВ)
s_E_cal = np.maximum(0.5 * np.abs(E_front - E_back), 0.02)
s_B_cal = C_probe * s_E_cal

# ==============================================================================
# 2. Обработка калибровки (МНК через начало координат)
# ==============================================================================

n_cal = len(U_R_cal)
# ЭДС(U_R) = alpha * U_R
alpha = np.mean(E_mean * U_R_cal) / np.mean(U_R_cal**2)
s_alpha = math.sqrt((np.mean(E_mean**2) / np.mean(U_R_cal**2) - alpha**2) / n_cal)

# B(U_R) = k * U_R, где k в мТ/мВ
k_cal = np.mean(B_cal * U_R_cal) / np.mean(U_R_cal**2)
s_k_stat = math.sqrt((np.mean(B_cal**2) / np.mean(U_R_cal**2) - k_cal**2) / n_cal)
# Систематическая погрешность калибровки от диаметра пробной катушки (2 * s_d / d)
s_k_syst = k_cal * (2.0 * s_d_probe / d_probe)
s_k_tot = math.sqrt(s_k_stat**2 + s_k_syst**2)

k_uT = k_cal * 1000.0        # мкТ/мВ
s_k_stat_uT = s_k_stat * 1000.0
s_k_tot_uT = s_k_tot * 1000.0

# Проверка двухпараметрической линейной регрессии B = k2 * U_R + b2
k2, b2 = np.polyfit(U_R_cal, B_cal, 1)
resid_cal = B_cal - k_cal * U_R_cal
rms_cal = math.sqrt(np.mean(resid_cal**2))

# ==============================================================================
# 3. Определение B_0, g-фактора и сравнение с полем катушек
# ==============================================================================

B_0 = k_cal * U_R_res  # мТ
s_B0 = B_0 * math.sqrt((s_k_tot / k_cal)**2 + (s_U_R_res / U_R_res)**2)

# Расчётное поле катушек Гельмгольца при резонансном токе
I_res = (U_R_res * 1e-3) / R_shunt  # А
s_I_res = (s_U_R_res * 1e-3) / R_shunt
k_helm = ((4.0 / 5.0)**1.5) * mu_0 * N_main / R_coil  # Тл / А
B_helm = k_helm * I_res * 1e3  # мТ
s_B_helm = B_helm * math.sqrt((s_R_coil / R_coil)**2 + (s_I_res / I_res)**2)

# g-фактор
g_exp = (h * (nu_0 * 1e6)) / (mu_B * (B_0 * 1e-3))
s_g_exp = g_exp * math.sqrt((s_nu_0 / nu_0)**2 + (s_B0 / B_0)**2)
g_free = 2.0023
g_dpph = 2.0036
rel_diff_dpph = abs(g_exp - g_dpph) / g_dpph * 100.0

# ==============================================================================
# 4. Ширина линии ЭПР
# ==============================================================================

E_mod = 0.90             # мВ (действующая ЭДС на пробной катушке от модуляции)
s_E_mod = 0.04           # мВ
A_full = 7.0             # дел (полный размах развёртки = 2 * B_mod)
s_A_full = 0.2           # дел
A_half = 1.6             # дел (ширина линии на полувысоте)
s_A_half = 0.2           # дел

# Амплитудное значение модулирующего поля B_mod = sqrt(2) * B_rms
B_mod = math.sqrt(2.0) * C_probe * E_mod  # мТ
s_B_mod = B_mod * math.sqrt((s_E_mod / E_mod)**2 + (2.0 * s_d_probe / d_probe)**2)

# Полная ширина линии на полувысоте: Delta B = (A_half / A_full) * 2 * B_mod
Delta_B = (A_half / A_full) * (2.0 * B_mod)  # мТ
s_Delta_B = Delta_B * math.sqrt((s_A_half / A_half)**2 + (s_A_full / A_full)**2 + (s_B_mod / B_mod)**2)

Delta_B_Gs = Delta_B * 10.0
s_Delta_B_Gs = s_Delta_B * 10.0

# Ширина в единицах частоты: dnu = (g * mu_B / h) * Delta_B
dnu_line = (g_exp * mu_B / h) * (Delta_B * 1e-3) * 1e-6  # МГц
s_dnu_line = dnu_line * math.sqrt((s_Delta_B / Delta_B)**2 + (s_g_exp / g_exp)**2)

# Печать сводки
print(f"Q = {Q:.1f} +- {s_Q:.1f}")
print(f"alpha = {alpha:.5f} +- {s_alpha:.5f}")
print(f"k = {k_cal:.5f} +- {s_k_stat:.5f} (stat) +- {s_k_tot:.5f} (tot) mT/mV")
print(f"k = {k_uT:.2f} +- {s_k_tot_uT:.2f} uT/mV")
print(f"2-param fit: k'={k2:.5f} mT/mV, b'={b2:.4f} mT, rms={rms_cal:.4f} mT")
print(f"B_0 = {B_0:.3f} +- {s_B0:.3f} mT")
print(f"I_res = {I_res*1e3:.1f} mA, B_helm = {B_helm:.2f} +- {s_B_helm:.2f} mT")
print(f"g = {g_exp:.3f} +- {s_g_exp:.3f} (diff from 2.0036: {rel_diff_dpph:.1f}%)")
print(f"B_mod = {B_mod:.3f} +- {s_B_mod:.3f} mT")
print(f"Delta_B = {Delta_B:.3f} +- {s_Delta_B:.3f} mT ({Delta_B_Gs:.2f} +- {s_Delta_B_Gs:.2f} Gs)")
print(f"dnu_line = {dnu_line:.1f} +- {s_dnu_line:.1f} MHz")

# ==============================================================================
# 5. Запись data/numbers.tex и data/calib_table.tex
# ==============================================================================

def fmt_ru(val, prec=2):
    return f"{val:.{prec}f}".replace('.', '{,}')

numbers_tex = f"""% Автоматически сгенерировано process.py
\\newcommand{{\\NuZero}}{{{fmt_ru(nu_0, 1)}}}
\\newcommand{{\\NuZeroErr}}{{{fmt_ru(s_nu_0, 1)}}}
\\newcommand{{\\NuMinus}}{{{fmt_ru(nu_minus, 1)}}}
\\newcommand{{\\NuPlus}}{{{fmt_ru(nu_plus, 1)}}}
\\newcommand{{\\QVal}}{{{Q:.0f}}}
\\newcommand{{\\QErr}}{{{s_Q:.0f}}}
\\newcommand{{\\URRes}}{{{fmt_ru(U_R_res, 1)}}}
\\newcommand{{\\URResErr}}{{{fmt_ru(s_U_R_res, 1)}}}
\\newcommand{{\\IResMA}}{{{fmt_ru(I_res*1e3, 1)}}}
\\newcommand{{\\AlphaVal}}{{{fmt_ru(alpha, 4)}}}
\\newcommand{{\\AlphaErr}}{{{fmt_ru(s_alpha, 4)}}}
\\newcommand{{\\KVal}}{{{fmt_ru(k_cal, 4)}}}
\\newcommand{{\\KStatErr}}{{{fmt_ru(s_k_stat, 4)}}}
\\newcommand{{\\KTotErr}}{{{fmt_ru(s_k_tot, 4)}}}
\\newcommand{{\\KuTVal}}{{{fmt_ru(k_uT, 1)}}}
\\newcommand{{\\KuTErr}}{{{fmt_ru(s_k_tot_uT, 1)}}}
\\newcommand{{\\CalRms}}{{{fmt_ru(rms_cal, 4)}}}
\\newcommand{{\\BZero}}{{{fmt_ru(B_0, 2)}}}
\\newcommand{{\\BZeroErr}}{{{fmt_ru(s_B0, 2)}}}
\\newcommand{{\\BHelm}}{{{fmt_ru(B_helm, 2)}}}
\\newcommand{{\\BHelmErr}}{{{fmt_ru(s_B_helm, 2)}}}
\\newcommand{{\\GVal}}{{{fmt_ru(g_exp, 2)}}}
\\newcommand{{\\GErr}}{{{fmt_ru(s_g_exp, 2)}}}
\\newcommand{{\\GDiffPct}}{{{fmt_ru(rel_diff_dpph, 1)}}}
\\newcommand{{\\EMod}}{{{fmt_ru(E_mod, 2)}}}
\\newcommand{{\\EModErr}}{{{fmt_ru(s_E_mod, 2)}}}
\\newcommand{{\\AFull}}{{{fmt_ru(A_full, 1)}}}
\\newcommand{{\\AFullErr}}{{{fmt_ru(s_A_full, 1)}}}
\\newcommand{{\\AHalf}}{{{fmt_ru(A_half, 1)}}}
\\newcommand{{\\AHalfErr}}{{{fmt_ru(s_A_half, 1)}}}
\\newcommand{{\\BMod}}{{{fmt_ru(B_mod, 3)}}}
\\newcommand{{\\BModErr}}{{{fmt_ru(s_B_mod, 3)}}}
\\newcommand{{\\DeltaB}}{{{fmt_ru(Delta_B, 3)}}}
\\newcommand{{\\DeltaBErr}}{{{fmt_ru(s_Delta_B, 3)}}}
\\newcommand{{\\DeltaBGs}}{{{fmt_ru(Delta_B_Gs, 2)}}}
\\newcommand{{\\DeltaBGsErr}}{{{fmt_ru(s_Delta_B_Gs, 2)}}}
\\newcommand{{\\DnuLine}}{{{fmt_ru(dnu_line, 1)}}}
\\newcommand{{\\DnuLineErr}}{{{fmt_ru(s_dnu_line, 1)}}}
"""

with open(os.path.join(DATA_DIR, 'numbers.tex'), 'w', encoding='utf-8') as f:
    f.write(numbers_tex)

calib_rows = []
for i in range(n_cal):
    row = (f"{i+1} & {fmt_ru(U_R_cal[i], 2)} & {fmt_ru(E_front[i], 2)} & "
           f"{fmt_ru(E_back[i], 2)} & {fmt_ru(E_mean[i], 3)} & "
           f"{fmt_ru(B_cal[i], 3)} \\\\")
    calib_rows.append(row)

with open(os.path.join(DATA_DIR, 'calib_table.tex'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(calib_rows) + '\n')

# ==============================================================================
# 6. Построение графиков (Times New Roman / DejaVu Serif, векторный PDF)
# ==============================================================================

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 11,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})

# --- График 1: Калибровка B(U_R) + невязки ---
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(6.5, 5.2), sharex=True,
    gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.08}
)

U_line = np.linspace(0, 11.5, 200)
B_line = k_cal * U_line

ax1.plot(U_line, B_line, '-', color='#1f4e79', linewidth=1.6,
         label=f'МНК: $B = ({k_cal:.4f} \\pm {s_k_stat:.4f})\\,U_R$')
ax1.errorbar(U_R_cal, B_cal, yerr=s_B_cal, fmt='o', color='#c00000',
             ecolor='#c00000', elinewidth=1.1, capsize=3, markersize=5.5,
             label='Экспериментальные точки')
ax1.set_ylabel('$B$, мТ')
ax1.set_ylim(0, 0.55)
ax1.legend(loc='upper left', frameon=True, framealpha=0.95)

ax2.axhline(0, color='#1f4e79', linewidth=1.0, linestyle='-')
ax2.errorbar(U_R_cal, resid_cal * 1000.0, yerr=s_B_cal * 1000.0, fmt='o',
             color='#c00000', ecolor='#c00000', elinewidth=1.0, capsize=3, markersize=4.5)
ax2.set_xlabel('$U_R$, мВ')
ax2.set_ylabel('$\\Delta B$, мкТ')
ax2.set_xlim(0, 11.5)
ax2.set_ylim(-18, 18)

fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'calibration.pdf'), bbox_inches='tight')
plt.close(fig)

# --- График 2: Зеемановское расщепление ---
fig, ax = plt.subplots(figsize=(6.2, 4.0))
B_arr = np.linspace(0, 6.0, 200)
# Переводим энергию в условные единицы частоты nu = E / h (в МГц) при g = 2.0036
conv = (g_dpph * mu_B / h) * 1e-3 * 1e-6  # МГц / мТ
E_up = 0.5 * conv * B_arr
E_dn = -0.5 * conv * B_arr

ax.plot(B_arr, E_up, '-', color='#1f4e79', linewidth=1.8, label='$m_s = +1/2$')
ax.plot(B_arr, E_dn, '--', color='#2e75b6', linewidth=1.8, label='$m_s = -1/2$')

B_res_plot = B_0
E_up_res = 0.5 * conv * B_res_plot
E_dn_res = -0.5 * conv * B_res_plot

ax.annotate('', xy=(B_res_plot, E_up_res), xytext=(B_res_plot, E_dn_res),
            arrowprops=dict(arrowstyle='<->', color='#c00000', lw=1.6))
ax.axvline(B_res_plot, color='#c00000', linestyle=':', linewidth=1.0, alpha=0.7)
ax.text(B_res_plot + 0.15, 0.0, f'$h\\nu_0 = g\\mu_B B_0$\n$\\nu_0 = {nu_0:.1f}$ МГц\n$B_0 = {B_0:.2f}$ мТ',
        color='#c00000', fontsize=10, va='center')

ax.set_xlabel('Магнитная индукция $B$, мТ')
ax.set_ylabel('Энергия уровня $E/h$, МГц')
ax.set_xlim(0, 6.0)
ax.set_ylim(-95, 95)
ax.legend(loc='upper left', frameon=True, framealpha=0.95)

fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'levels.pdf'), bbox_inches='tight')
plt.close(fig)

# --- График 3: Форма линии поглощения (лоренциан) и её производная ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.2, 4.6), sharex=True,
                               gridspec_kw={'hspace': 0.12})

x = np.linspace(-0.6, 0.6, 500)  # B - B_0, мТ
gamma_hw = Delta_B / 2.0          # полуширина на полувысоте, мТ
L = (gamma_hw**2) / (x**2 + gamma_hw**2)
dL = -2.0 * x * (gamma_hw**2) / (x**2 + gamma_hw**2)**2
dL_norm = dL / np.max(np.abs(dL))

ax1.plot(x, L, '-', color='#1f4e79', linewidth=1.8)
ax1.hlines(0.5, -gamma_hw, gamma_hw, colors='#c00000', linestyles='--', linewidth=1.3)
ax1.annotate('', xy=(gamma_hw, 0.5), xytext=(-gamma_hw, 0.5),
             arrowprops=dict(arrowstyle='<->', color='#c00000', lw=1.3))
ax1.text(0, 0.34, f'$\\Delta B = {Delta_B:.3f}$ мТ', ha='center', color='#c00000', fontsize=10,
         bbox=dict(facecolor='white', edgecolor='none', pad=1.2, alpha=0.85))
ax1.set_ylabel('Поглощение $P / P_{\\max}$')
ax1.set_ylim(-0.05, 1.12)

ax2.plot(x, dL_norm, '-', color='#2e75b6', linewidth=1.8)
ax2.axhline(0, color='black', linewidth=0.7, alpha=0.5)
ax2.set_xlabel('Отстройка поля $B - B_0$, мТ')
ax2.set_ylabel('Производная $dP/dB$ (норм.)')
ax2.set_xlim(-0.6, 0.6)
ax2.set_ylim(-1.15, 1.15)

fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, 'lineshape.pdf'), bbox_inches='tight')
plt.close(fig)
print("Figures and data generated successfully.")
