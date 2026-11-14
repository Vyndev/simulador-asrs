"""Análisis estadístico de los experimentos (capítulo 11): lee salidas/experimentos/*.csv y escribe las tablas y las figuras.

  python scripts/analizar.py [--tesis ../tesis]

Las tablas (.tex) van a <tesis>/capitulos/tablas/ y las figuras (.pdf) a <tesis>/figuras/; el resumen numérico queda en
salidas/experimentos/resumen.json. Las comparaciones son pareadas por réplica (misma semilla): prueba de rangos con signo de Wilcoxon
con corrección de Bonferroni, prueba de Friedman para más de dos métodos e intervalo de confianza del 95 % de la diferencia con la t de Student.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

CARPETA = os.path.join("salidas", "experimentos")
NOMBRES = {"aleatoria": "Aleatoria", "basada_en_clases": "Basada en clases", "full_turnover": "Dedicada por SKU",
           "mas_cercana_es": "Más cercana al E/S", "mas_cercana_grua": "Más cercana a la grúa", "cercana_sin_regla": "Más cercana, sin la regla",
           "agente": "Agente (PPO)", "agente:dqn": "Agente (DQN)", "agente:ppo": "Agente (PPO)", "agente:completa": "Completa",
           "agente:sin_rotacion": "Sin rotación", "agente:sin_historia": "Sin historia", "agente:sin_estanteria": "Sin estantería"}
RECUPERACIONES = {"fcfs": "FCFS estricta", "fcfs_accesible": "FCFS entre accesibles"}
FUENTES = {"ecommerce": "Comercio electrónico", "calzado": "Calzado", "inventario_sintetico": "Caso sintético"}
VARIABILIDADES = ("baja", "real", "alta")
VERDE, GRIS, NARANJA = "#4F8470", "#AEB2BE", "#98583A"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def num(valor, decimales=1):
    # Número con coma decimal y espacio fino para los miles, como en el documento
    texto = f"{abs(valor):,.{decimales}f}".replace(",", "\\,").replace(".", "{,}")
    return ("$-$" if valor < 0 and float(f"{valor:.{decimales}f}") != 0 else "") + texto


def valor_p(p):
    return "$<$ 0{,}001" if p < 0.001 else num(p, 3)


def bonferroni(vector_p):
    # Corrección de Bonferroni: cada valor p se multiplica por la cantidad de comparaciones
    return np.minimum(1.0, np.asarray(vector_p) * len(vector_p))


def pareada(a, b):
    """Diferencia pareada a - b: media relativa a b (%), IC 95 % de la diferencia relativa y valor p de Wilcoxon."""
    d = 100.0 * (np.asarray(a) - np.asarray(b)) / np.asarray(b)
    ic = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    p = stats.wilcoxon(a, b).pvalue if len(d) > 5 and np.any(d != 0) else float("nan")
    return float(d.mean()), float(ic), float(p)


def matriz(df, columna="tiempo_total"):
    # Réplicas en filas (semilla) y métodos en columnas, solo réplicas completas
    return df.pivot_table(index="semilla", columns="metodo", values=columna).dropna()


def escribir(txt_ruta, txt):
    os.makedirs(os.path.dirname(txt_ruta), exist_ok=True)
    with open(txt_ruta, "w", encoding="utf-8") as archivo:
        archivo.write(txt)


def tabla_metodos(df, txt_referencia, lista_metodos=None):
    """Filas de una tabla que compara cada método con el de referencia, por regla de recuperación. Devuelve (LaTeX, resumen)."""
    lineas, resumen = [], {}
    for txt_rec, txt_nombre_rec in RECUPERACIONES.items():
        m = matriz(df[df.recuperacion == txt_rec])
        if txt_referencia not in m.columns:
            continue
        reub = matriz(df[df.recuperacion == txt_rec], "reubicaciones")
        metodos = [x for x in (lista_metodos or m.columns) if x in m.columns]
        otros = [x for x in metodos if x != txt_referencia]
        comparaciones = {x: pareada(m[x], m[txt_referencia]) for x in otros}
        ajustados = dict(zip(otros, bonferroni(np.array([comparaciones[x][2] for x in otros])))) if otros else {}
        lineas.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{txt_nombre_rec}}} ($J = {len(m)}$)}} \\\\")
        resumen[txt_rec] = {"replicas": len(m)}
        for x in sorted(metodos, key=lambda x: m[x].mean()):
            horas = m[x] / 3600.0
            ic = stats.t.ppf(0.975, len(m) - 1) * horas.std(ddof=1) / np.sqrt(len(m))
            if x == txt_referencia:
                celdas = "--- & ---"
            else:
                media, ic_d, _ = comparaciones[x]
                celdas = f"{num(media, 2)} $\\pm$ {num(ic_d, 2)} & {valor_p(ajustados[x])}"
            lineas.append(f"{NOMBRES.get(x, x)} & {num(horas.mean(), 1)} $\\pm$ {num(ic, 1)} & {num(reub[x].mean(), 0)} & {celdas} \\\\")
            resumen[txt_rec][x] = {"horas": float(horas.mean()), "ic_horas": float(ic), "reubicaciones": float(reub[x].mean()),
                                   "diferencia_pct": None if x == txt_referencia else comparaciones[x][0],
                                   "ic_diferencia_pct": None if x == txt_referencia else comparaciones[x][1],
                                   "p_bonferroni": None if x == txt_referencia else float(ajustados[x])}
        if len(metodos) > 2:
            resumen[txt_rec]["friedman_p"] = float(stats.friedmanchisquare(*[m[x] for x in metodos]).pvalue)
        agentes = [x for x in metodos if x.startswith("agente")]
        if len(agentes) > 2:
            resumen[txt_rec]["friedman_agentes_p"] = float(stats.friedmanchisquare(*[m[x] for x in agentes]).pvalue)
        lineas.append("\\addlinespace")
    return "\n".join(lineas[:-1]) + "\n", resumen


def figura_cajas(df, txt_referencia, txt_ruta, lista_metodos=None):
    figura, ejes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
    for eje, (txt_rec, txt_nombre_rec) in zip(ejes, RECUPERACIONES.items()):
        m = matriz(df[df.recuperacion == txt_rec])
        if txt_referencia not in m.columns:
            continue
        metodos = [x for x in (lista_metodos or m.columns) if x in m.columns and x != txt_referencia]
        metodos = sorted(metodos, key=lambda x: m[x].mean())
        datos = [100.0 * (m[x] - m[txt_referencia]) / m[txt_referencia] for x in metodos]
        cajas = eje.boxplot(datos, orientation="horizontal", patch_artist=True, widths=0.6, medianprops={"color": "#262830"}, flierprops={"markersize": 3})
        for caja in cajas["boxes"]:
            caja.set(facecolor="#D3EADD", edgecolor=VERDE)
        eje.axvline(0, color=NARANJA, linewidth=0.8)
        eje.set_yticks(range(1, len(metodos) + 1), [NOMBRES.get(x, x) for x in metodos])
        eje.set_title(txt_nombre_rec, fontsize=9)
        eje.set_xlabel("Diferencia frente al agente (%)")
    ejes[0].invert_yaxis()
    figura.tight_layout()
    figura.savefig(txt_ruta)
    plt.close(figura)


def analizar_b3(df):
    """Ventaja del agente sobre la mejor heurística en cada escenario y su relación con la variabilidad (P3)."""
    filas, resumen = [], []
    for (txt_fuente, llenado, txt_rec), grupo in df.groupby(["fuente", "llenado", "recuperacion"]):
        fila = {"fuente": txt_fuente, "llenado": float(llenado), "recuperacion": txt_rec}
        for txt_var in VARIABILIDADES:
            m = matriz(grupo[grupo.variabilidad == txt_var])
            heuristicas = [x for x in m.columns if not x.startswith("agente")]
            if "agente" not in m.columns or not heuristicas or len(m) < 2:
                continue
            mejor = min(heuristicas, key=lambda x: m[x].mean())
            media, ic, p = pareada(m["agente"], m[mejor])
            fila[txt_var] = {"ventaja_pct": -media, "ic": ic, "p": p, "replicas": len(m), "mejor": mejor}
        filas.append(fila)
    completas = [f for f in filas if all(v in f for v in VARIABILIDADES)]
    if completas:
        ventajas = np.array([[f[v]["ventaja_pct"] for v in VARIABILIDADES] for f in completas])
        resumen = {"bloques": len(completas), "media_por_nivel": dict(zip(VARIABILIDADES, ventajas.mean(axis=0).tolist())),
                   "friedman_p": float(stats.friedmanchisquare(*ventajas.T).pvalue) if len(completas) > 2 else None,
                   "page_p": float(stats.page_trend_test(ventajas).pvalue) if len(completas) > 2 else None,
                   "escenarios_con_ventaja": int(sum(f[v]["ventaja_pct"] > 0 for f in filas for v in VARIABILIDADES if v in f)),
                   "escenarios_significativos": int(sum(f[v]["ventaja_pct"] > 0 and f[v]["p"] < 0.05 for f in filas for v in VARIABILIDADES if v in f)),
                   "escenarios": int(sum(v in f for f in filas for v in VARIABILIDADES))}
    return filas, resumen


def tabla_b3(filas):
    lineas = []
    for txt_rec, txt_nombre_rec in RECUPERACIONES.items():
        lineas.append(f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{txt_nombre_rec}}}}} \\\\")
        for txt_fuente, txt_nombre_fuente in FUENTES.items():
            for f in sorted([f for f in filas if f["fuente"] == txt_fuente and f["recuperacion"] == txt_rec], key=lambda f: f["llenado"]):
                celdas = [f"{num(f[v]['ventaja_pct'], 2)}{'*' if f[v]['p'] < 0.05 else ''}" if v in f else "---" for v in VARIABILIDADES]
                lineas.append(f"{txt_nombre_fuente} & {num(f['llenado'], 2)} & " + " & ".join(celdas) + " \\\\")
        lineas.append("\\addlinespace")
    return "\n".join(lineas[:-1]) + "\n"


def figura_b3(filas, txt_ruta):
    figura, ejes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
    estilos = {0.5: ":", 0.7: "--", 0.85: "-"}
    colores = dict(zip(FUENTES, (VERDE, NARANJA, "#565A68")))
    for eje, (txt_rec, txt_nombre_rec) in zip(ejes, RECUPERACIONES.items()):
        for f in filas:
            if f["recuperacion"] == txt_rec and all(v in f for v in VARIABILIDADES):
                eje.plot(range(3), [f[v]["ventaja_pct"] for v in VARIABILIDADES], marker="o", markersize=3, color=colores[f["fuente"]],
                         linestyle=estilos.get(f["llenado"], "-"), linewidth=1.1)
        eje.axhline(0, color=GRIS, linewidth=0.8)
        eje.set_xticks(range(3), ["Baja", "Real", "Alta"])
        eje.set_xlabel("Variabilidad de la demanda")
        eje.set_title(txt_nombre_rec, fontsize=9)
    ejes[0].set_ylabel("Ventaja del agente (%)")
    from matplotlib.lines import Line2D
    leyenda = [Line2D([], [], color=c, label=FUENTES[f]) for f, c in colores.items()] + \
              [Line2D([], [], color="#262830", linestyle=e, label=f"$\\varphi$ = {str(l).replace('.', ',')}") for l, e in estilos.items()]
    figura.tight_layout(rect=(0, 0.1, 1, 1))
    figura.legend(handles=leyenda, fontsize=7, frameon=False, ncol=6, loc="lower center")
    figura.savefig(txt_ruta)
    plt.close(figura)


def figura_curvas(dic_curvas, txt_ruta, escalar_ventana=5):
    """Curvas de aprendizaje: tiempo por tarea de los episodios de entrenamiento (media móvil)."""
    figura, eje = plt.subplots(figsize=(5.0, 2.8))
    for (txt_etiqueta, txt_archivo), color in zip(dic_curvas.items(), (VERDE, NARANJA, "#565A68", GRIS)):
        if not os.path.isfile(txt_archivo):
            continue
        with open(txt_archivo, encoding="utf-8") as archivo:
            curva = json.load(archivo)["curva"]
        pasos = np.array([c["pasos"] for c in curva]) / 1000.0
        tiempo = pd.Series([c["tiempo_total"] / c["tareas"] for c in curva]).rolling(escalar_ventana, min_periods=1).mean()
        eje.plot(pasos, tiempo, color=color, label=txt_etiqueta, linewidth=1.2)
    eje.set_xlabel("Decisiones de entrenamiento (miles)")
    eje.set_ylabel("Tiempo por tarea (s)")
    eje.legend(frameon=False, fontsize=8)
    figura.tight_layout()
    figura.savefig(txt_ruta)
    plt.close(figura)


def main():
    analizador = argparse.ArgumentParser(description=__doc__)
    analizador.add_argument("--tesis", default=os.path.join("..", "tesis"))
    argumentos = analizador.parse_args()
    carpeta_tablas = os.path.join(argumentos.tesis, "capitulos", "tablas")
    carpeta_figuras = os.path.join(argumentos.tesis, "figuras")
    datos = {os.path.splitext(os.path.basename(r))[0]: pd.read_csv(r) for r in glob.glob(os.path.join(CARPETA, "*.csv"))}
    resumen = {}
    if "b0" in datos:
        txt, resumen["b0"] = tabla_metodos(datos["b0"], "agente:ppo")
        escribir(os.path.join(carpeta_tablas, "b0.tex"), txt)
    if "b1" in datos:
        txt, resumen["b1"] = tabla_metodos(datos["b1"], "agente:completa")
        escribir(os.path.join(carpeta_tablas, "b1.tex"), txt)
    if "b2" in datos:
        # La tesis reporta al agente frente a las heurísticas de la literatura; `cercana_sin_regla` queda solo en el resumen
        b2_tesis = datos["b2"][datos["b2"].metodo != "cercana_sin_regla"]
        txt, resumen["b2"] = tabla_metodos(b2_tesis, "agente")
        escribir(os.path.join(carpeta_tablas, "b2.tex"), txt)
        figura_cajas(b2_tesis, "agente", os.path.join(carpeta_figuras, "resultados-b2.pdf"))
        # Diferencia mínima detectable con J réplicas (ec. de tamaño de muestra), frente a la mejor heurística
        for txt_rec in RECUPERACIONES:
            m = matriz(datos["b2"][datos["b2"].recuperacion == txt_rec])
            heuristicas = [x for x in m.columns if not x.startswith("agente") and x != "cercana_sin_regla"]
            if "agente" in m.columns and heuristicas:
                mejor = min(heuristicas, key=lambda x: m[x].mean())
                d = 100.0 * (m["agente"] - m[mejor]) / m[mejor]
                J = len(d)
                resumen["b2"][txt_rec].update(mejor_heuristica=mejor, desviacion_diferencia_pct=float(d.std(ddof=1)),
                                              diferencia_frente_mejor_pct=float(d.mean()), ic_frente_mejor_pct=float(stats.t.ppf(0.975, J - 1) * d.std(ddof=1) / np.sqrt(J)),
                                              p_frente_mejor=float(stats.wilcoxon(m['agente'], m[mejor]).pvalue),
                                              victorias_sobre_control=int((m['agente'] < m['cercana_sin_regla']).sum()) if 'cercana_sin_regla' in m.columns else None,
                                              minima_detectable_pct=float((stats.t.ppf(0.975, J - 1) + stats.t.ppf(0.8, J - 1)) * d.std(ddof=1) / np.sqrt(J)),
                                              victorias_agente=int((d < 0).sum()))
    if "b3" in datos:
        filas, resumen_b3 = analizar_b3(datos["b3"])
        resumen["b3"] = {"resumen": resumen_b3, "filas": filas}
        # Validación: reubicaciones por cada 100 tareas según el llenado (los modelos analíticos prevén cero hasta el 50 % con la regla MV)
        b3 = datos["b3"].assign(reub_100=lambda d: 100.0 * d.reubicaciones / d.tareas)
        tabla = b3.pivot_table(index=["metodo", "recuperacion"], columns="llenado", values="reub_100")
        resumen["b3"]["reubicaciones_por_100_tareas"] = {f"{m}|{r}": {str(k): float(v) for k, v in fila.items()} for (m, r), fila in tabla.iterrows()}
        escribir(os.path.join(carpeta_tablas, "b3-reubicaciones.tex"), "".join(
            f"{NOMBRES.get(m, m)} & {RECUPERACIONES[r]} & " + " & ".join(num(v, 2) for v in fila.values) + " \\\\\n" for (m, r), fila in tabla.iterrows()))
        escribir(os.path.join(carpeta_tablas, "b3.tex"), tabla_b3(filas))
        figura_b3(filas, os.path.join(carpeta_figuras, "resultados-b3.pdf"))
    if "b4" in datos and "b4n" in datos:
        # Generalización: ventaja del agente sobre la heurística en los episodios que vio al entrenar ('b4') y en réplicas no vistas de los
        # mismos escenarios ('b4n'). Las dos muestras son independientes: se comparan con la prueba de Mann-Whitney
        resumen["b4"], lineas = {}, []
        for txt_rec, txt_nombre_rec in RECUPERACIONES.items():
            dif = {}
            for txt_bloque in ("b4", "b4n"):
                df = datos[txt_bloque][datos[txt_bloque].recuperacion == txt_rec]
                m = df.pivot_table(index=["fuente", "variabilidad", "llenado", "semilla"], columns="metodo", values="tiempo_total").dropna()
                if "agente" in m.columns and "mas_cercana_grua" in m.columns:
                    dif[txt_bloque] = 100.0 * (m["agente"] - m["mas_cercana_grua"]) / m["mas_cercana_grua"]
            if len(dif) < 2 or min(len(d) for d in dif.values()) < 2:
                continue
            p = float(stats.mannwhitneyu(dif["b4"], dif["b4n"]).pvalue)
            ics = {b: stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) for b, d in dif.items()}
            resumen["b4"][txt_rec] = {"vistas": {"n": len(dif["b4"]), "diferencia_pct": float(dif["b4"].mean()), "ic": float(ics["b4"])},
                                      "no_vistas": {"n": len(dif["b4n"]), "diferencia_pct": float(dif["b4n"].mean()), "ic": float(ics["b4n"])},
                                      "mann_whitney_p": p}
            lineas.append(f"{txt_nombre_rec} & {len(dif['b4'])} & {num(dif['b4'].mean(), 2)} $\\pm$ {num(ics['b4'], 2)} & "
                          f"{num(dif['b4n'].mean(), 2)} $\\pm$ {num(ics['b4n'], 2)} & {valor_p(p)} \\\\")
        escribir(os.path.join(carpeta_tablas, "b4.tex"), "\n".join(lineas) + "\n")
    figura_curvas({"PPO": os.path.join("salidas", "modelos", "b0_ppo_fcfs.pt.json"), "DQN": os.path.join("salidas", "modelos", "b0_dqn_fcfs.pt.json")},
                  os.path.join(carpeta_figuras, "resultados-b0-curvas.pdf"))
    escribir(os.path.join(CARPETA, "resumen.json"), json.dumps(resumen, indent=1, ensure_ascii=False))
    print(json.dumps(resumen, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
