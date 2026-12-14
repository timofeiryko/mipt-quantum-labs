"""Обработка данных лабораторной работы 4.2 (бета-спектр Cs-137)."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
for folder in ("data", "figures"):
    (ROOT / folder).mkdir(parents=True, exist_ok=True)
a = np.genfromtxt(ROOT / "data/input.csv", delimiter=",", names=True)
I, N = a["I"], a["N"]
assert len(I) == 25 and np.all(np.diff(I) > 0)
assert np.all(N > 0)
peak_polynomial = np.polyfit(I[-3:] - 4.3, N[-3:], 2)
I_peak = float(4.3 - peak_polynomial[1] / (2 * peak_polynomial[0]))
Q_CONV, MC2 = 1013.5, 511.
B = float(N[0])
alpha = Q_CONV / I_peak
q = alpha * I
E = np.sqrt(q**2 + MC2**2) - MC2
R = N - B
K = np.full(len(I), np.nan)
valid = (I > 0) & (R > 0)
K[valid] = np.sqrt(R[valid] / I[valid]**3)

def fit(lo=2.6, hi=3.6, background=B, peak=I_peak):
    mask = (I >= lo - 1e-9) & (I <= hi + 1e-9)
    e = np.sqrt((Q_CONV * I[mask] / peak)**2 + MC2**2) - MC2
    y = np.sqrt((N[mask] - background) / I[mask]**3)
    (slope, intercept), cov = np.polyfit(e, y, 1, cov=True)
    endpoint = -intercept / slope
    gradient = np.array([intercept / slope**2, -1 / slope])
    se = np.sqrt(gradient @ cov @ gradient)
    predicted = slope * e + intercept
    r2 = 1 - np.sum((y-predicted)**2) / np.sum((y-y.mean())**2)
    return dict(lo=lo, hi=hi, points=int(mask.sum()), background=background,
                peak=peak, slope=float(slope), intercept=float(intercept),
                covariance=cov.tolist(), endpoint=float(endpoint),
                endpoint_se=float(se), r2=float(r2))

main = fit()
T_INFERRED = 80.03
uN = np.sqrt(N / T_INFERRED)
uK = np.full(len(I), np.nan)
uK[valid] = np.sqrt((N[valid]+B)/T_INFERRED) / (2 * I[valid]**1.5 * np.sqrt(R[valid]))

def endpoint_from_rates(rates):
    co = np.polyfit(I[-3:]-4.3, rates[-3:], 2)
    ip = 4.3 - co[1]/(2*co[0])
    m = (I>=2.6)&(I<=3.6)
    energy = np.sqrt((Q_CONV*I[m]/ip)**2+MC2**2)-MC2
    ordinate = np.sqrt((rates[m]-rates[0])/I[m]**3)
    slope,intercept = np.polyfit(energy,ordinate,1)
    return -intercept/slope

def endpoint_gradient(step):
    out=[]
    for j in range(len(N)):
        delta=np.zeros(len(N)); delta[j]=step
        out.append((endpoint_from_rates(N+delta)-endpoint_from_rates(N-delta))/(2*step))
    return np.array(out)
gradient = endpoint_gradient(1e-5)
assert np.allclose(gradient, endpoint_gradient(2e-5), atol=1e-5)
variance_terms = gradient**2 * uN**2
poisson_se = float(np.sqrt(variance_terms.sum()))
inferred_counts = np.rint(N*T_INFERRED)
count_agreement = int(np.sum(np.abs(N-inferred_counts/T_INFERRED)<.0006))
variants = [
    ("Основной интервал", fit()),
    ("Расширение влево", fit(2.4, 3.6)),
    ("Сужение слева", fit(2.8, 3.6)),
    ("Добавлена точка 3,8 А", fit(2.6, 3.8)),
    ("Средний низкотоковый фон", fit(background=float(N[:4].mean()))),
    ("Калибровка по 4,30 А", fit(peak=4.3)),
]
calibration_low, calibration_high = fit(peak=I_peak+.05), fit(peak=I_peak-.05)
result = dict(peak_current=I_peak, peak_polynomial=peak_polynomial.tolist(),
              calibration_keV_per_A=alpha,
              conversion_energy_keV=float(np.sqrt(Q_CONV**2+MC2**2)-MC2),
              low_current_mean=float(N[:4].mean()),
              background=B, main=main,
              calibration_sensitivity_keV=[calibration_low["endpoint"], calibration_high["endpoint"]],
              deviation_percent=(main["endpoint"]/513.97-1)*100,
              inferred_time_s=T_INFERRED,
              inferred_integer_count_agreement_within_0_0006=count_agreement,
              conditional_poisson_se_keV=poisson_se,
              poisson_bg_contribution_keV=float(np.sqrt(variance_terms[0])),
              poisson_peak_contribution_keV=float(np.sqrt(variance_terms[-3:].sum())),
              poisson_continuum_contribution_keV=float(np.sqrt(variance_terms[1:-3].sum())),
              variants=[dict(label=label, **f) for label,f in variants])
(ROOT / "data/results.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
np.savetxt(ROOT / "data/processed.csv",
           np.column_stack((I,N,R,q,E,K,uN,uK)), delimiter=",",comments="",
           header="I_A,rate_per_s,rate_minus_background,pc_keV,E_keV,K_sqrt_rate_over_I3,u_rate_assuming_80_03_s,u_K_assuming_80_03_s")

def ru(v, decimals=3):
    return f"{v:.{decimals}f}".replace(".", "{,}")
rows=[]
for j in range(len(I)):
    kval=ru(K[j],4) if np.isfinite(K[j]) else "---"
    rows.append(f"{j+1} & {ru(I[j],1)} & {ru(N[j])} & {ru(R[j])} & {ru(q[j],1)} & {ru(E[j],1)} & {kval} \\\\")
(ROOT / "data/table.tex").write_text("\n".join(rows),encoding="utf-8")
rows=[f"{label} & {ru(f['lo'],1)}--{ru(f['hi'],1)} & {ru(f['background'],4)} & {ru(f['endpoint'],1)} \\\\" for label,f in variants]
(ROOT / "data/sensitivity.tex").write_text("\n".join(rows),encoding="utf-8")
macros={"Peak":ru(I_peak,3),"Alpha":ru(alpha,2),"Endpoint":ru(main["endpoint"],1),
        "FitError":ru(main["endpoint_se"],1),"Slope":ru(-main["slope"]*1e3,4),
        "PoissonError":ru(poisson_se,1),
        "Intercept":ru(main["intercept"],4),"Rsquared":ru(main["r2"],5),
        "Deviation":ru(result["deviation_percent"],1),
        "CalLow":ru(calibration_low["endpoint"],1),"CalHigh":ru(calibration_high["endpoint"],1)}
(ROOT / "data/numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k,v in macros.items()),encoding="utf-8")

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "savefig.bbox":"tight"})
def save(name):
    plt.savefig(ROOT / f"figures/{name}.pdf")
    plt.savefig(ROOT / f"figures/{name}.png", dpi=180)
    plt.close()
fig, (ax, zoom) = plt.subplots(2,1,figsize=(7.0,7.1),gridspec_kw={"height_ratios":[1.05,1]})
ax.errorbar(I,N,yerr=uN,fmt="o-",color="#155d88",ms=4,lw=1,capsize=2,label="Измерения; ошибки при t ≈ 80 с")
ax.axhline(B,color="#777777",ls="--",lw=1,label="Принятый фон: N(0) = 0,450")
ax.annotate("Непрерывная часть",xy=(2.6,4.998),xytext=(1.25,6.4),
            arrowprops={"arrowstyle":"->","color":"#444444"})
ax.annotate("Конверсионный пик",xy=(4.3,8.284),xytext=(2.2,8.2),
            arrowprops={"arrowstyle":"->","color":"#444444"})
ax.set(xlabel="Ток линзы I, А",ylabel="Скорость счёта N, имп/с",ylim=(0,9.3))
ax.grid(alpha=.2); ax.legend(loc="upper left",fontsize=8)
mask=I>=3.8; zoom.errorbar(I[mask],N[mask],yerr=uN[mask],fmt="o",color="#155d88",capsize=2,label="Измерения")
ig=np.linspace(4.15,4.4,150)
zoom.plot(ig,np.polyval(peak_polynomial,ig-4.3),color="#b34930",label="Парабола по 4,2; 4,3; 4,4 А")
zoom.axvline(I_peak,color="#777777",ls="--",label=f"Вершина: {I_peak:.3f} А")
zoom.set(xlabel="Ток линзы I, А",ylabel="Скорость счёта N, имп/с",ylim=(0,10))
zoom.grid(alpha=.2);zoom.legend(fontsize=8,loc="upper left")
fig.tight_layout(pad=1.5);save("spectrum")

fig,(ax,res)=plt.subplots(2,1,figsize=(7.1,6.3),gridspec_kw={"height_ratios":[3,1]},sharex=True)
continuum=(I>=1.6)&(I<=3.8); fitted=(I>=2.6)&(I<=3.6)
ax.scatter(E[continuum & ~fitted],K[continuum & ~fitted],color="#999999",s=30,label="Контрольные точки")
ax.errorbar(E[fitted],K[fitted],yerr=uK[fitted],fmt="o",color="#155d88",ms=5,capsize=2,label="МНК: 2,6–3,6 А")
eg=np.linspace(E[fitted].min()-15,main["endpoint"],200)
ax.plot(eg,main["slope"]*eg+main["intercept"],color="#155d88",label="Линейная аппроксимация")
ax.axvline(513.97,color="#777777",ls=":",label="Справочная граница основной ветви")
ax.scatter([main["endpoint"]],[0],marker="x",color="#b34930",s=50,label="Экстраполяция до K = 0")
ax.axhline(0,color="#444444",lw=.6);ax.set(ylabel=r"$K=\sqrt{(N-B)/I^3}$, отн. ед.")
ax.legend(fontsize=8);ax.grid(alpha=.2)
res.scatter(E[fitted],K[fitted]-(main["slope"]*E[fitted]+main["intercept"]),color="#155d88",s=22)
res.axhline(0,color="#444444",lw=.7)
res.set(xlabel="Кинетическая энергия E, кэВ",ylabel="Остаток")
res.grid(alpha=.2);fig.tight_layout();save("kurie")

fig,ax=plt.subplots(figsize=(7.0,3.9))
mask=I>=.8
ax.plot(E[mask],R[mask],"o-",color="#155d88",ms=4,lw=1)
ax.axvline(513.97,color="#777777",ls=":",label="513,97 кэВ: основная β-ветвь")
ax.axvline(result["conversion_energy_keV"],color="#b34930",ls="--",label="Калибровочная линия")
ax.set(xlabel="Кинетическая энергия E, кэВ",ylabel="N − B, имп/с")
ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();save("energy_scan")

assert abs(np.polyval([main["slope"],main["intercept"]],main["endpoint"])) < 1e-12
assert np.allclose(q, np.sqrt(E*(E+2*MC2)))
assert 4.2 < I_peak < 4.3
print(json.dumps(result,ensure_ascii=False,indent=2))
