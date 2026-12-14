import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Intentar importar scipy para el valor p exacto de la prueba t
try:
    from scipy import stats
    TIENE_SCIPY = True
except ImportError:
    TIENE_SCIPY = False

# ==============================================================================
# 1. CARGA Y PREPARACIÓN DE DATOS
# ==============================================================================
ESCALA = 20  # 1 agente en NetLogo = 20 habitantes de La Paz

# Datos reales del Municipio de La Paz
real_df = pd.read_csv("mun_covid_se30.csv")
lp_real = real_df[real_df["MUNICIPIO"] == "LA PAZ"].sort_values("SE").copy()
lp_real["DIA"] = (lp_real["SE"] - 20) * 7  # SE 20 -> día 0 ... SE 30 -> día 70

# Datos simulados exportados desde BehaviorSpace (formato Table)
sim = pd.read_csv("resultados_lapaz.csv", skiprows=6)

# Etiquetar los 4 escenarios
def clasificar_escenario(fila):
    bio = fila["reduccion_bioseguridad"]
    ais = fila["tasa_aislamiento"]
    if bio == 0 and ais == 0:
        return "0. Base (Realidad)"
    elif bio > 0 and ais == 0:
        return "1. Solo Bioseguridad (30%)"
    elif bio == 0 and ais > 0:
        return "2. Solo Aislamiento (50%)"
    else:
        return "3. Combinada (Bio 30% + Ais 50%)"

sim["Escenario"] = sim.apply(clasificar_escenario, axis=1)

# Rellenar hasta el día 70 si alguna réplica se extinguió antes (activos = 0)
pasos = pd.Index(range(0, 71), name="[step]")
sim_completa = []
for _, grupo in sim.groupby("[run number]"):
    g = grupo.sort_values("[step]").set_index("[step]").reindex(pasos).ffill().reset_index()
    sim_completa.append(g)
sim = pd.concat(sim_completa, ignore_index=True)

# Escalar variables simuladas a habitantes reales (× 20)
for col in ["confirmados_acumulados", "activos", "recuperados", "fallecidos"]:
    sim[col + "_hab"] = sim[col] * ESCALA

# ==============================================================================
# 2. VALIDACIÓN ESTADÍSTICA (ESCENARIO BASE vs. DATOS REALES DE LA PAZ)
# ==============================================================================
base = sim[sim["Escenario"] == "0. Base (Realidad)"]
base_por_dia = base.groupby("[step]")[
    ["confirmados_acumulados_hab", "activos_hab", "recuperados_hab", "fallecidos_hab"]
].agg(["mean", "std"])

# Emparejar solo en los días con datos reales (saltando SE 26 automáticamente)
dias_reales = lp_real["DIA"].values
y_real = lp_real["CONFIRMADOS"].values
y_sim = base_por_dia.loc[dias_reales, ("confirmados_acumulados_hab", "mean")].values

# Métricas de ajuste de curva
ss_res = np.sum((y_real - y_sim) ** 2)
ss_tot = np.sum((y_real - np.mean(y_real)) ** 2)
r2 = 1 - (ss_res / ss_tot)
rmse = np.sqrt(np.mean((y_real - y_sim) ** 2))
corr_r = np.corrcoef(y_real, y_sim)[0, 1]

# Prueba t de Student e IC 95% en SE 30 (día 70) sobre las 30 réplicas
replicas_d70 = base[base["[step]"] == 70]["confirmados_acumulados_hab"].values
valor_real_d70 = lp_real[lp_real["SE"] == 30]["CONFIRMADOS"].values[0]
media_d70 = np.mean(replicas_d70)
std_d70 = np.std(replicas_d70, ddof=1)
ic95 = 1.96 * (std_d70 / np.sqrt(len(replicas_d70)))

print("=" * 65)
print("VALIDACIÓN ESTADÍSTICA — ESCENARIO BASE vs. LA PAZ (SE 20–30)")
print("=" * 65)
print(f"Coeficiente de determinación (R²):   {r2:.4f}")
print(f"Correlación de Pearson (r):          {corr_r:.4f}")
print(f"Error cuadrático medio (RMSE):       {rmse:,.1f} casos")
print(f"SE 30 Real:                          {valor_real_d70:,.0f} casos")
print(f"SE 30 Simulado (30 réplicas):        {media_d70:,.1f} ± {std_d70:,.1f} casos")
print(f"Intervalo de Confianza 95% (SE 30):  [{media_d70 - ic95:,.1f}, {media_d70 + ic95:,.1f}]")

if TIENE_SCIPY:
    t_stat, p_val = stats.ttest_1samp(replicas_d70, valor_real_d70)
    print(f"Prueba t de Student (SE 30):         t = {t_stat:.3f}, p = {p_val:.4f}")
else:
    print("(Instala 'scipy' si deseas ver el valor p exacto de la prueba t)")

# ==============================================================================
# 3. COMPARACIÓN DE ESCENARIOS DE MEJORA (SE 30 / DÍA 70)
# ==============================================================================
d70 = sim[sim["[step]"] == 70]
resumen = d70.groupby("Escenario")[
    ["confirmados_acumulados_hab", "activos_hab", "fallecidos_hab"]
].agg(["mean", "std"])

base_conf = resumen.loc["0. Base (Realidad)", ("confirmados_acumulados_hab", "mean")]
base_act = resumen.loc["0. Base (Realidad)", ("activos_hab", "mean")]
base_fall = resumen.loc["0. Base (Realidad)", ("fallecidos_hab", "mean")]

print("\n" + "=" * 65)
print("COMPARACIÓN DE ESCENARIOS EN SE 30 (DÍA 70) — ESCALA REAL")
print("=" * 65)
for esc, fila in resumen.iterrows():
    c_m, c_s = fila[("confirmados_acumulados_hab", "mean")], fila[("confirmados_acumulados_hab", "std")]
    a_m, a_s = fila[("activos_hab", "mean")], fila[("activos_hab", "std")]
    f_m, f_s = fila[("fallecidos_hab", "mean")], fila[("fallecidos_hab", "std")]
    red_c = (1 - c_m / base_conf) * 100
    red_a = (1 - a_m / base_act) * 100
    red_f = (1 - f_m / base_fall) * 100
    print(f"\n{esc}")
    print(f"  Confirmados: {c_m:8,.1f} ± {c_s:6,.1f}  (Reducción: {red_c:5.1f}%)")
    print(f"  Activos:     {a_m:8,.1f} ± {a_s:6,.1f}  (Reducción: {red_a:5.1f}%)")
    print(f"  Fallecidos:  {f_m:8,.1f} ± {f_s:6,.1f}  (Reducción: {red_f:5.1f}%)")

# ==============================================================================
# 4. GRÁFICAS PARA INFORME Y PRESENTACIÓN
# ==============================================================================
plt.rcParams["figure.dpi"] = 150

# --- Gráfica 1: Validación Escenario Base vs. Datos Reales ---
fig, ax = plt.subplots(figsize=(8.5, 5))
dias = base_por_dia.index.values
media_b = base_por_dia[("confirmados_acumulados_hab", "mean")].values
std_b = base_por_dia[("confirmados_acumulados_hab", "std")].values

ax.plot(dias, media_b, color="#1f77b4", lw=2.2, label="Simulado — Escenario Base (Media 30 réplicas)")
ax.fill_between(dias, np.maximum(0, media_b - std_b), media_b + std_b,
                color="#1f77b4", alpha=0.2, label="±1 Desviación estándar")
ax.scatter(lp_real["DIA"], lp_real["CONFIRMADOS"], color="#d62728", s=55, zorder=5,
           label="Datos reales — Municipio de La Paz (SE 20–30)")
ax.plot(lp_real["DIA"], lp_real["CONFIRMADOS"], color="#d62728", ls="--", alpha=0.6)

ax.set_title(f"Validación del Modelo SIRD — Municipio de La Paz (R² = {r2:.3f}, r = {corr_r:.3f})")
ax.set_xlabel("Días desde SE 20 (1 semana = 7 días)")
ax.set_ylabel("Casos confirmados acumulados (habitantes)")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("grafica1_validacion_base.png")
plt.show()

# --- Gráfica 2: Evolución temporal de los 4 escenarios (Casos Activos) ---
fig, ax = plt.subplots(figsize=(9, 5.2))
colores = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"]
for (esc, grupo), color in zip(sim.groupby("Escenario"), colores):
    stats_esc = grupo.groupby("[step]")["activos_hab"].agg(["mean", "std"])
    m = stats_esc["mean"].values
    s = stats_esc["std"].values
    ax.plot(stats_esc.index, m, lw=2.2, color=color, label=esc)
    ax.fill_between(stats_esc.index, np.maximum(0, m - s), m + s, color=color, alpha=0.14)

ax.axvline(14, color="gray", ls="--", lw=1.3, label="Inicio de medidas (Día 14 / SE 22)")
ax.set_title("Impacto de las Políticas de Mitigación en Casos Activos (La Paz)")
ax.set_xlabel("Días de simulación (ticks)")
ax.set_ylabel("Casos activos simultáneos (habitantes)")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("grafica2_comparacion_escenarios.png")
plt.show()

# --- Gráfica 3: Resumen comparativo en SE 30 (Barras con error) ---
escenarios_cortos = ["Base\n(Realidad)", "Solo\nBioseguridad", "Solo\nAislamiento", "Estrategia\nCombinada"]
medias_conf = resumen[("confirmados_acumulados_hab", "mean")].values
stds_conf = resumen[("confirmados_acumulados_hab", "std")].values

fig, ax = plt.subplots(figsize=(8.5, 5))
barras = ax.bar(escenarios_cortos, medias_conf, yerr=stds_conf, capsize=5,
                color=colores, alpha=0.85, edgecolor="black")
for barra, val in zip(barras, medias_conf):
    red = (1 - val / base_conf) * 100
    etiqueta = f"{val:,.0f}" if red == 0 else f"{val:,.0f}\n(-{red:.1f}%)"
    ax.text(barra.get_x() + barra.get_width() / 2, val + max(stds_conf) * 0.15,
            etiqueta, ha="center", va="bottom", fontweight="bold", fontsize=9.5)

ax.set_title("Casos Confirmados Acumulados en SE 30 por Escenario (Media ± DE)")
ax.set_ylabel("Casos confirmados acumulados (habitantes)")
ax.set_ylim(0, max(medias_conf + stds_conf) * 1.18)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("grafica3_impacto_mejoras.png")
plt.show()