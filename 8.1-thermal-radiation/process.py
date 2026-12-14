"""Обработка данных лабораторной работы 8.1 (тепловое излучение)."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress, t as student

ROOT = Path(__file__).resolve().parent
for folder in ("data", "figures"):
    (ROOT / folder).mkdir(parents=True, exist_ok=True)
a = np.genfromtxt(ROOT / "data/input.csv", delimiter=",", names=True)
T, P, eps = (a[k] for k in ("true_temperature_K", "power_W", "emissivity"))
S, k, c = 3.6e-5, 1.380649e-23, 299792458.
sigma_ref, h_ref = 5.670374419e-8, 6.62607015e-34
assert len(T) == 15 and np.all(np.diff(T) > 0)
assert np.all(P > 0) and np.all((eps > 0) & (eps < 1))
assert np.allclose(T, 1 / (1 / a["brightness_K"] + 650e-9 / .01438777 * np.log(.44)))
assert np.allclose(eps, .133 + (T - 1200) * .000145)
x, y = np.log(T), np.log(P / eps)
sig = P / (eps * S * T**4)
h = (2 * np.pi**5 * k**4 / (15 * c**2 * sig)) ** (1 / 3)
hi = T > 1700
fits = {}
for label, mask in (("all", T > 0), ("high", hi), ("above1900", T > 1900)):
    f = linregress(x[mask], y[mask])
    fits[label] = dict(n=int(mask.sum()), slope=float(f.slope),
                       slope_se=float(f.stderr), intercept=float(f.intercept),
                       r2=float(f.rvalue**2),
                       ci95_half=float(student.ppf(.975, mask.sum()-2)*f.stderr))
mean = float(sig[hi].mean())
sem = float(sig[hi].std(ddof=1) / np.sqrt(hi.sum()))
h_mean = float((2*np.pi**5*k**4/(15*c**2*mean))**(1/3))
h_sem = h_mean*sem/mean/3
tt = np.arange(800., 2001., 100.)
ee = np.array([.067,.081,.105,.119,.133,.144,.164,.179,.195,.209,.223,.236,.249])
within = (T > 1700) & (T <= 2000)
sig_tab = P[within] / (np.interp(T[within], tt, ee) * S * T[within]**4)
stats = dict(fits=fits, sigma_mean=mean, sigma_sem=sem,
             sigma_ci95_half=float(student.ppf(.975, hi.sum()-1)*sem),
             h_from_mean_sigma=h_mean, h_sem=h_sem,
             sigma_deviation_percent=(mean/sigma_ref-1)*100,
             h_deviation_percent=(h_mean/h_ref-1)*100,
             sigma_table_subset=float(sig_tab.mean()),
             sigma_linear_subset=float(sig[within].mean()),
             thermocouple_delta_C=46.38/.041)
(ROOT / "data/results.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
np.savetxt(ROOT / "data/processed.csv",
           np.column_stack((np.arange(1,16), a["brightness_C"], T, eps, P, x, y, sig, h)),
           delimiter=",", comments="",
           header="point,brightness_C,T_K,epsilon,P_W,ln_T,ln_P_over_epsilon,sigma_W_m2_K4,h_J_s")
def ru(value, digits=2):
    return f"{value:.{digits}f}".replace(".", "{,}")
rows = [f"{i+1} & {a['brightness_C'][i]:.0f} & {ru(T[i],1)} & {ru(eps[i],4)} & {ru(P[i],3)} & {ru(x[i],4)} & {ru(y[i],4)} \\\\" for i in range(15)]
(ROOT / "data/table.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")
rows = [f"{i+1} & {ru(T[i],1)} & {ru(sig[i]/1e-8,3)} & {ru(h[i]/1e-34,3)} \\\\" for i in np.flatnonzero(hi)]
(ROOT / "data/constants.tex").write_text("\n".join(rows) + "\n\\bottomrule\n", encoding="utf-8")
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,
                     "axes.spines.right":False,"savefig.bbox":"tight"})
def save(name):
    plt.savefig(ROOT / f"figures/{name}.pdf")
    plt.savefig(ROOT / f"figures/{name}.png", dpi=180)
    plt.close()
grid = np.linspace(T.min(), T.max(), 250)
eg = .133 + (grid-1200)*.000145
fig, ax = plt.subplots(figsize=(7.3,4.3))
ax.scatter(T[~hi],P[~hi],color="#777777",label="T ≤ 1700 К",s=30)
ax.scatter(T[hi],P[hi],color="#155d88",label="T > 1700 К",s=34)
ax.plot(grid,eg*S*sigma_ref*grid**4,color="#b34930",label=r"$P=\varepsilon(T)S\sigma_{\rm ref}T^4$")
ax.set(xlabel="Термодинамическая температура T, К",ylabel="Мощность P, Вт")
ax.grid(alpha=.2); ax.legend(); save("power")
fig, ax = plt.subplots(figsize=(7.3,4.3))
ax.scatter(x[~hi],y[~hi],color="#777777",s=30,label="T ≤ 1700 К")
ax.scatter(x[hi],y[hi],color="#155d88",s=34,label="T > 1700 К")
f=fits["all"]; ax.plot(x,f["slope"]*x+f["intercept"],color="#777777",ls="--",label="МНК: все точки")
f=fits["high"]; ax.plot(x[hi],f["slope"]*x[hi]+f["intercept"],color="#155d88",label="МНК: T > 1700 К")
intercept4=float(np.mean(y[hi]-4*x[hi]))
ax.plot(x[hi],4*x[hi]+intercept4,color="#b34930",ls=":",label="Наклон 4, подобранный уровень")
ax.set(xlabel=r"$\ln(T / 1\,{\rm K})$",ylabel=r"$\ln[P / (\varepsilon\cdot 1\,{\rm W})]$")
ax.grid(alpha=.2); ax.legend(fontsize=9); save("log_fit")
fig, ax = plt.subplots(figsize=(7.3,4.1))
ax.scatter(T[~hi],sig[~hi]/1e-8,color="#777777",s=30,label="T ≤ 1700 К")
ax.scatter(T[hi],sig[hi]/1e-8,color="#155d88",s=34,label="T > 1700 К")
ax.axhline(sigma_ref/1e-8,color="#b34930",ls="--",label="Справочное значение")
ax.hlines(mean/1e-8,T[hi].min(),T.max(),color="#155d88",label="Среднее при T > 1700 К")
ax.fill_between([T[hi].min(),T.max()],(mean-sem)/1e-8,(mean+sem)/1e-8,
                color="#155d88",alpha=.13,label="± стандартная ошибка среднего")
ax.set(xlabel="Термодинамическая температура T, К",
       ylabel=r"$\sigma_i,\ 10^{-8}\ {\rm W}/({\rm m}^2\,{\rm K}^4)$")
ax.grid(alpha=.2); ax.legend(fontsize=9); save("sigma")
print(json.dumps(stats,ensure_ascii=False,indent=2))
