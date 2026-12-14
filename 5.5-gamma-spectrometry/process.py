"""Обработка спектров лабораторной 5.5 (сцинтилляционная gamma-спектрометрия).

Формат .spc: текстовый заголовок переменной длины, далее 2048 каналов uint32 LE.
Заголовок занимает ровно len(file) - 8192 байт.
"""
import json
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, LogLocator, NullFormatter
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 9,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
})

HERE = Path(__file__).resolve().parent
DATA_SRC = HERE / "data" / "spectra"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
NUM = HERE / "data"
NUM.mkdir(exist_ok=True)

SOURCES = [
    # файл, изотоп, подпись, линии (кэВ)
    ("item6_Cs.spc", r"$^{137}$Cs", "Cs-137", [661.66]),
    ("item6_Co.spc", r"$^{60}$Co", "Co-60", [1173.23, 1332.49]),
    ("item4_Co.spc", r"$^{60}$Co", "Co-60 (короткий набор)", [1173.23, 1332.49]),
    ("item6_Na.spc", r"$^{22}$Na", "Na-22", [511.00, 1274.54]),
    ("item6_Am.spc", r"$^{241}$Am", "Am-241", [59.54]),
    ("iterm6_Eu.spc", r"$^{152}$Eu", "Eu-152", [121.78, 244.70, 344.28, 778.90,
                                                 964.08, 1408.01]),
]
BG_FILE = "iterm5_background.spc"
CAL_LINES = [(661.66, "item6_Cs.spc"), (1173.23, "item6_Co.spc"), (1332.49, "item6_Co.spc"),
             (511.00, "item6_Na.spc"), (244.70, "iterm6_Eu.spc"), (344.28, "iterm6_Eu.spc"),
             (778.90, "iterm6_Eu.spc"), (964.08, "iterm6_Eu.spc"), (1408.01, "iterm6_Eu.spc")]


def load(path):
    raw = path.read_bytes()
    header = raw[:len(raw) - 8192].decode("cp1251", "replace")
    lt = float(re.search(r"LTime=([\d.]+)", header).group(1))
    counts = np.frombuffer(raw[-8192:], dtype="<u4").astype(float)
    return counts, lt


def gauss_bg(x, A, mu, sig, c0, c1):
    return A * np.exp(-0.5 * ((x - mu) / sig) ** 2) + c0 + c1 * (x - mu)


def resolution_model(energy):
    """Грубая модель R(E) для задания ширины окна поиска (E в кэВ)."""
    return 0.07 * np.sqrt(662.0 / energy)


def fit_peak(counts, channel, energy_guess, a, b, half=None):
    x = np.arange(counts.size)
    fwhm = resolution_model(energy_guess) * energy_guess / a
    if half is None:
        half = max(12.0, 1.8 * fwhm)
    m = (x > channel - half) & (x < channel + half)
    xs, ys = x[m], counts[m]
    p0 = [ys.max() - np.median(ys), channel, max(3.0, fwhm / 2.355), np.median(ys), 0.0]
    lo = [0, channel - half / 2, 2.0, -np.inf, -np.inf]
    hi = [np.inf, channel + half / 2, half, np.inf, np.inf]
    try:
        popt, pcov = curve_fit(gauss_bg, xs, ys, p0=p0, bounds=(lo, hi),
                               sigma=np.sqrt(np.maximum(ys, 1.0)), absolute_sigma=True,
                               maxfev=40000)
    except Exception:
        return None
    perr = np.sqrt(np.diag(pcov))
    if popt[0] <= 0 or popt[0] / max(perr[0], 1e-9) < 3:
        return None
    area = popt[0] * popt[2] * np.sqrt(2 * np.pi)
    return dict(A=popt[0], A_err=perr[0], mu=popt[1], mu_err=perr[1], sig=popt[2],
                sig_err=perr[2], fwhm=2.355 * popt[2], fwhm_err=2.355 * perr[2], area=area)


def calibrate(data):
    a, b = 0.71864, -7.106
    for _ in range(2):
        rows = []
        for energy, fname in CAL_LINES:
            counts = data[fname]["counts"]
            ch = (energy - b) / a
            fit = fit_peak(counts, ch, energy, a, b)
            if fit:
                rows.append((energy, fit["mu"], fit["mu_err"]))
        E = np.array([r[0] for r in rows])
        N = np.array([r[1] for r in rows])
        s = np.array([max(r[2], 0.05) for r in rows])
        W = np.diag(1 / s ** 2)
        M = np.vstack([N, np.ones_like(N)]).T
        a, b = np.linalg.solve(M.T @ W @ M, M.T @ W @ E)
    resid = E - (a * N + b)
    chi2 = float(np.sum((resid / s) ** 2))
    u = np.linalg.inv(M.T @ W @ M)
    return dict(a=float(a), b=float(b), a_err=float(np.sqrt(u[0, 0])), b_err=float(np.sqrt(u[1, 1])),
                chi2=chi2, dof=len(E) - 2, rms=float(np.std(resid)),
                rows=[(float(e), float(n), float(nn), float(r)) for e, n, nn, r in zip(E, N, s, resid)])


def compton_edge(counts, lt, bg, bg_lt, energy, a, b):
    y = counts / lt - bg / bg_lt
    x = np.arange(y.size)
    ys = savgol_filter(y, 31, 3)
    alpha = energy / 511.0
    t_max = energy * 2 * alpha / (1 + 2 * alpha)
    pred = (t_max - b) / a
    lo, hi = int(pred - 70), int(pred + 70)
    der = np.gradient(ys[lo:hi])
    i = int(np.argmin(der))
    ch = lo + i + 0.5
    spread = []
    for w in (50, 70, 90):
        d2 = np.gradient(ys[int(pred - w):int(pred + w)])
        spread.append(int(pred - w) + int(np.argmin(d2)) + 0.5)
    unc = float(np.std(spread) + 2.0)
    err = max(unc * a, 0.03 * t_max)
    return dict(theory=float(t_max), channel=float(ch), energy=float(a * ch + b), energy_err=float(err))


def backscatter_peak(counts, lt, bg, bg_lt, energy, a, b):
    """Положение широкого максимума обратного рассеяния по сглаженному спектру."""
    y = counts / lt - bg / bg_lt
    e_bs = energy / (1 + 2 * energy / 511.0)
    ch0 = (e_bs - b) / a
    x = np.arange(y.size)
    m = (x > ch0 - 70) & (x < ch0 + 70)
    sm = savgol_filter(y, 51, 3)
    i = int(np.argmax(sm[m]))
    ch = x[m][i]
    noise = np.std(np.diff(y[m])) / np.sqrt(2)
    contrast = sm[m].max() - np.median(sm[m])
    if contrast < 2 * noise:
        return None
    return dict(theory=float(e_bs), mu=float(ch), mu_err=14.0, energy=float(a * ch + b), amp=float(contrast))


def main():
    data = {}
    for fname, label, name, lines in SOURCES + [(BG_FILE, "фон", "Bg", [])]:
        counts, lt = load(DATA_SRC / fname)
        data[fname] = dict(counts=counts, lt=lt, label=label, name=name, lines=lines)
    bg = data[BG_FILE]["counts"]
    bg_lt = data[BG_FILE]["lt"]

    cal = calibrate(data)
    a, b = cal["a"], cal["b"]
    print(f"calibration: E = {a:.5f} N {b:+.3f} keV, chi2/dof={cal['chi2']:.1f}/{cal['dof']}, rms={cal['rms']:.2f} keV")

    # ---- таблица фотопиков ----
    peaks = []
    for fname, _, name, lines in SOURCES:
        for energy in lines:
            ch = (energy - b) / a
            fit = fit_peak(data[fname]["counts"], ch, energy, a, b)
            if not fit:
                print("  peak not found:", name, energy)
                continue
            e_meas = a * fit["mu"] + b
            res = fit["fwhm"] * a / e_meas if e_meas > 0 else np.nan
            peaks.append(dict(file=fname, name=name, e_tab=energy, mu=fit["mu"], mu_err=fit["mu_err"],
                              e_meas=e_meas, e_err=max(fit["mu_err"] * a, 0.1), fwhm=fit["fwhm"] * a,
                              fwhm_err=fit["fwhm_err"] * a, res=res, area=fit["area"],
                              area_err=fit["A_err"] * fit["sig"] * np.sqrt(2 * np.pi)))
    for p in peaks:
        print(f"  {p['name']:10s} E_tab={p['e_tab']:7.2f} E_meas={p['e_meas']:8.2f}+-{p['e_err']:.2f} "
              f"FWHM={p['fwhm']:5.1f} keV R={100*p['res']:4.1f}%")

    # ---- края Комптона и обратное рассеяние ----
    edges = []
    for fname, energy in [("item6_Cs.spc", 661.66), ("item6_Na.spc", 511.00),
                          ("item6_Co.spc", 1173.23), ("item6_Co.spc", 1332.49)]:
        e = compton_edge(data[fname]["counts"], data[fname]["lt"], bg, bg_lt, energy, a, b)
        e.update(name=data[fname]["name"], e_gamma=energy)
        edges.append(e)
        print(f"  edge {data[fname]['name']:8s} E={energy:7.2f}: theory={e['theory']:7.1f} meas={e['energy']:7.1f}+-{e['energy_err']:.1f}")

    back = []
    for fname, energy in [("item6_Cs.spc", 661.66), ("item6_Co.spc", 1332.49), ("item6_Na.spc", 511.00)]:
        p = backscatter_peak(data[fname]["counts"], data[fname]["lt"], bg, bg_lt, energy, a, b)
        if p:
            p.update(name=data[fname]["name"], e_gamma=energy)
            back.append(p)
            print(f"  back {p['name']:8s} E={energy:7.2f}: theory={p['theory']:6.1f} meas={p['energy']:6.1f}")

    # ---- характеристическое излучение свинца в фоне ----
    pb_fit = fit_peak(bg, (77.0 - b) / a, 77.0, a, b, half=45)
    pb = dict(e=a * pb_fit["mu"] + b, fwhm=pb_fit["fwhm"] * a, err=pb_fit["mu_err"] * a) if pb_fit else None

    # ---- разрешение: R^2 от 1/E ----
    sel = [p for p in peaks if p["fwhm"] > 8 and p["e_meas"] > 150]
    inv_e = np.array([1 / p["e_meas"] for p in sel])
    r2 = np.array([p["res"] ** 2 for p in sel])
    M = np.vstack([inv_e, np.ones_like(inv_e)]).T
    k_res, c_res = np.linalg.lstsq(M, r2, rcond=None)[0]
    pred = M @ np.array([k_res, c_res])
    ss_res = np.sum((r2 - pred) ** 2)
    ss_tot = np.sum((r2 - r2.mean()) ** 2)
    r2_fit = 1 - ss_res / ss_tot
    print(f"R^2 = {k_res:.4f}/E + {c_res:+.5f}, R2={r2_fit:.3f}")

    # ---------- рисунки ----------
    figures(data, cal, peaks, edges, back, k_res, c_res, r2_fit, bg, bg_lt)

    # ---------- числа для LaTeX ----------
    num = dict(cal_a=a, cal_b=b, cal_a_err=cal["a_err"], cal_b_err=cal["b_err"],
               cal_rms=cal["rms"], cal_chi2=cal["chi2"], cal_dof=cal["dof"],
               res_k=k_res, res_c=c_res, res_r2=r2_fit,
               pb_e=pb["e"] if pb else None, pb_fwhm=pb["fwhm"] if pb else None,
               pb_err=pb["err"] if pb else None)
    (NUM / "numbers.json").write_text(json.dumps(dict(numbers=num, peaks=peaks, edges=edges,
                                                       back=back, cal_rows=cal["rows"]),
                                                  ensure_ascii=False, indent=1), encoding="utf-8")
    write_macros(num)
    write_tables(peaks, edges, back, cal, data)
    return num


def figures(data, cal, peaks, edges, back, k_res, c_res, r2_fit, bg, bg_lt):
    a, b = cal["a"], cal["b"]
    # --- обзорные спектры (6 панелей) ---
    order = [("item6_Cs.spc", "Cs-137"), ("item6_Co.spc", "Co-60"), ("item6_Na.spc", "Na-22"),
             ("item6_Am.spc", "Am-241"), ("iterm6_Eu.spc", "Eu-152"), (BG_FILE, "фон")]
    fig, axes = plt.subplots(3, 2, figsize=(7.4, 7.4))
    for ax, (fname, title) in zip(axes.ravel(), order):
        d = data[fname]
        energy = a * np.arange(d["counts"].size) + b
        rate = d["counts"] / d["lt"]
        ax.plot(energy, rate, lw=0.6, color="#173952")
        ax.set_yscale("log")
        ax.set_xlim(0, 1500)
        ax.set_ylim(1e-2 if fname == BG_FILE else 1e-2, None)
        ax.set_title(title, fontsize=9)
        ax.grid(True, which="major", ls=":", lw=0.4, color="0.7")
        if fname != BG_FILE:
            for p in peaks:
                if p["file"] == fname:
                    ax.axvline(p["e_meas"], color="#A33A2A", lw=0.6, ls="--", alpha=0.7)
                    ax.text(p["e_meas"] + 8, ax.get_ylim()[1] * 0.25,
                            f"{p['e_meas']:.0f}", rotation=90, fontsize=6, color="#A33A2A")
        ax.set_ylabel("имп/с·канал", fontsize=7)
        ax.set_xlabel("$E$, кэВ", fontsize=7)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "spectra.pdf")
    plt.close(fig)

    # --- калибровка ---
    N = np.array([r[1] for r in cal["rows"]]); E = np.array([r[0] for r in cal["rows"]])
    resid = np.array([r[3] for r in cal["rows"]])
    err = np.array([r[2] for r in cal["rows"]])
    low = [p for p in peaks if p["e_tab"] < 200]
    Nl = np.array([p["mu"] for p in low]); El = np.array([p["e_tab"] for p in low])
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(4.4, 4.2), sharex=True,
                                   gridspec_kw=dict(height_ratios=[2.4, 1]))
    ch_line = np.linspace(0, 2000, 10)
    ax1.plot(ch_line, a * ch_line + b, color="#A33A2A", lw=1.2, label="МНК")
    ax1.errorbar(N, E, xerr=err, fmt="o", ms=3.4, color="#173952", capsize=2, lw=0.9)
    ax1.set_ylabel("$E$, кэВ")
    ax1.grid(True, ls=":", lw=0.4, color="0.7")
    ax1.legend(frameon=False, fontsize=8, loc="upper left")
    ax2.axhline(0, color="0.4", lw=0.6)
    ax2.errorbar(N, resid, yerr=err, fmt="o", ms=3.2, color="#173952", capsize=2, lw=0.9)
    ax2.plot(Nl, El - (a * Nl + b), "s", ms=3.6, mfc="none", mec="#A33A2A", mew=0.9,
             label="вне калибровки")
    ax2.legend(frameon=False, fontsize=7, loc="lower left")
    ax2.set_xlabel("номер канала $N$")
    ax2.set_ylabel("невязка, кэВ", fontsize=8)
    ax2.grid(True, ls=":", lw=0.4, color="0.7")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "calibration.pdf")
    plt.close(fig)

    # --- разрешение: R^2 от 1/E ---
    sel = [p for p in peaks if p["fwhm"] > 8 and p["e_meas"] > 150]
    inv_e = np.array([1 / p["e_meas"] for p in sel])
    r2 = np.array([p["res"] ** 2 for p in sel])
    r2_err = np.array([2 * p["res"] * (p["fwhm_err"] * a / p["e_meas"]) for p in sel])
    xx = np.linspace(0, inv_e.max() * 1.08, 50)
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.plot(xx * 1e3, (k_res * xx + c_res) * 1e3, color="#A33A2A", lw=1.2,
            label=r"$R^2 = k/E + c$, $R^2_{\mathrm{фит}}=%.3f$" % r2_fit)
    ax.errorbar(inv_e * 1e3, r2 * 1e3, yerr=r2_err * 1e3,
                fmt="o", ms=3.6, color="#173952", capsize=2, lw=0.9)
    ax.set_xlabel(r"$1/E$, $10^{-3}\ \text{кэВ}^{-1}$")
    ax.set_ylabel(r"$R^2$, $10^{-3}$")
    ax.grid(True, ls=":", lw=0.4, color="0.7")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_xlim(0, inv_e.max() * 1.08 * 1e3)
    ax.set_ylim(0, None)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "resolution.pdf")
    plt.close(fig)

    # --- край Комптона: Cs, Co и корреляция T_max(эксп) от T_max(теор) ---
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.7))
    for ax, (fname, eg) in zip(axes[:2], [("item6_Cs.spc", 661.66), ("item6_Co.spc", 1332.49)]):
        d = data[fname]
        y = (d["counts"] / d["lt"] - bg / bg_lt)
        energy = a * np.arange(y.size) + b
        ax.plot(energy, y, lw=0.6, color="#173952")
        row = [e for e in edges if e["name"] == d["name"] and abs(e["e_gamma"] - eg) < 0.1][0]
        ax.axvline(row["theory"], color="#1e8449", lw=1.0, ls="--", label="теория")
        ax.axvline(row["energy"], color="#A33A2A", lw=1.0, ls=":", label="эксперимент")
        ax.set_xlim(row["theory"] - 260, row["theory"] + 160)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("$E$, кэВ")
        ax.set_ylabel("имп/с·канал")
        ax.set_title(d["label"], fontsize=9)
        ax.grid(True, ls=":", lw=0.4, color="0.7")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")

    ax_c = axes[2]
    t_th = np.array([e["theory"] for e in edges])
    t_ex = np.array([e["energy"] for e in edges])
    t_er = np.array([e["energy_err"] for e in edges])
    t_lim = np.linspace(280, 1200, 10)
    ax_c.plot(t_lim, t_lim, color="#A33A2A", lw=1.0, ls="--", label=r"$T_{\mathrm{эксп}}=T_{\mathrm{теор}}$")
    ax_c.errorbar(t_th, t_ex, yerr=t_er, fmt="o", ms=3.5, color="#173952", capsize=2, lw=0.9)
    ax_c.set_xlabel(r"$T_{\max}^{\mathrm{теор}}$, кэВ")
    ax_c.set_ylabel(r"$T_{\max}^{\mathrm{эксп}}$, кэВ")
    ax_c.set_title("Сравнение с теорией", fontsize=9)
    ax_c.grid(True, ls=":", lw=0.4, color="0.7")
    ax_c.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "compton.pdf")
    plt.close(fig)

    # --- пик обратного рассеяния: E_обр от E_gamma ---
    eg_grid = np.linspace(200, 1500, 200)
    eb_grid = eg_grid / (1 + 2 * eg_grid / 511.0)
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.plot(eg_grid, eb_grid, color="#A33A2A", lw=1.2,
            label=r"$E_{\mathrm{обр}} = \frac{E_\gamma}{1 + 2E_\gamma/m_e c^2}$")
    ax.errorbar([p["e_gamma"] for p in back], [p["energy"] for p in back],
                yerr=[p["mu_err"] * a for p in back],
                fmt="o", ms=3.8, color="#173952", capsize=2.5, lw=0.9, label="эксперимент")
    for p in back:
        ax.annotate(p["name"], (p["e_gamma"], p["energy"]),
                    textcoords="offset points", xytext=(5, 4), fontsize=7.5, color="#173952")
    ax.set_xlabel(r"$E_\gamma$, кэВ")
    ax.set_ylabel(r"$E_{\mathrm{обр}}$, кэВ")
    ax.set_xlim(200, 1500)
    ax.set_ylim(100, 260)
    ax.grid(True, ls=":", lw=0.4, color="0.7")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "backscatter.pdf")
    plt.close(fig)


def fmt(x, nd=2):
    return ("%.*f" % (nd, x)).replace(".", ",")


def write_macros(num):
    def f(x, nd=2):
        return ("%.*f" % (nd, x)).replace(".", ",")
    macros = {
        "CalA": f(num["cal_a"], 4), "CalB": f(abs(num["cal_b"]), 2),
        "CalAerr": f(num["cal_a_err"], 4), "CalBerr": f(num["cal_b_err"], 2),
        "CalRms": f(num["cal_rms"], 2),
        "ResK": f(num["res_k"], 2), "ResC": f(num["res_c"], 4),
        "ResRtwo": f(num["res_r2"], 3),
    }
    if num.get("pb_e"):
        macros.update({"PbE": f(num["pb_e"], 1), "PbFwhm": f(num["pb_fwhm"], 1),
                       "PbErr": f(num["pb_err"], 1)})
    body = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items())
    (NUM / "numbers.tex").write_text(body + "\n", encoding="utf-8")


def write_tables(peaks, edges, back, cal, data):
    lines = []
    for p in peaks:
        fwhm_ch = p["fwhm"] / cal["a"]
        lines.append(f"{p['name']} & {fmt(p['mu'],1)} & {fmt(fwhm_ch,1)} & {fmt(p['e_tab'])} & "
                     f"{fmt(p['e_meas'])} $\\pm$ {fmt(p['e_err'])} & {fmt(p['fwhm'],1)} & {fmt(100*p['res'],1)} \\\\")
    (NUM / "peaks.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    rows = []
    for e in edges:
        rows.append(f"{e['name']} & {fmt(e['e_gamma'])} & {fmt(e['theory'],0)} & "
                    f"{fmt(e['energy'],0)} $\\pm$ {fmt(e['energy_err'],0)} \\\\")
    (NUM / "compton.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    rows = []
    for p in back:
        rows.append(f"{p['name']} & {fmt(p['theory'],0)} & {fmt(p['energy'],0)} \\\\")
    (NUM / "backscatter.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    rows = []
    for fname, label, name, _ in [(s[0], s[1], s[2], s[3]) for s in SOURCES] + [(BG_FILE, "--", "фон", [])]:
        d = data[fname]
        rows.append(f"{name} & {fmt(d['lt']/60,1)} & {int(d['counts'].sum())} & "
                    f"{fmt(d['counts'].sum()/d['lt'],1)} \\\\")
    (NUM / "measurements.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    rows = []
    for e, n, s, r in cal["rows"]:
        rows.append(f"{fmt(e)} & {fmt(n)} & {fmt(r,2)} \\\\")
    (NUM / "calibration.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
