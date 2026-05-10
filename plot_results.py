import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

def smooth(data, window=10):
    return np.array([np.convolve(row, np.ones(window)/window, mode='valid') for row in data])

def plot_sweep():
    os.makedirs("figures", exist_ok=True)
    seeds = [42, 123, 999, 7, 55]
    configs = [
        {"id": 1, "title": "Config 1: Base (lr=5e-4, r=0.1, h=64)"},
        {"id": 2, "title": "Config 2: (lr=1e-3, r=0.05, h=32)"},
        {"id": 3, "title": "Config 3: (lr=1e-4, r=0.2, h=128)"}
    ]
    
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    fig.suptitle("Barrido de Hiperparámetros", fontsize=16, fontweight='bold', y=0.98)

    for row_idx, conf in enumerate(configs):
        res_base = []
        res_hyb = []
        hyb_alphas = []

        for s in seeds:
            df_base = pd.read_csv(f"data/config{conf['id']}_seed{s}_base.csv")
            df_hyb = pd.read_csv(f"data/config{conf['id']}_seed{s}_hyb.csv")
            
            res_base.append(df_base['return'].values)
            res_hyb.append(df_hyb['return'].values)
            hyb_alphas.append(df_hyb['anomaly_score'].values)
            
        res_base = np.array(res_base)
        res_hyb = np.array(res_hyb)
        hyb_alphas = np.array(hyb_alphas)
        
        sm_base = smooth(res_base)
        sm_hyb = smooth(res_hyb)
        x = np.arange(sm_base.shape[1])

        axes[row_idx, 1].text(0.5, 1.25, conf['title'], transform=axes[row_idx, 1].transAxes, 
                              fontsize=13, fontweight='bold', ha='center', va='bottom')

        # --- PANEL 1: CURVA DE APRENDIZAJE ---
        ax = axes[row_idx, 0]
        ax.plot(x, sm_base.mean(axis=0), label="Baseline", color="crimson")
        ax.fill_between(x, sm_base.mean(0)-sm_base.std(0), sm_base.mean(0)+sm_base.std(0), color="crimson", alpha=0.2)
        ax.plot(x, sm_hyb.mean(axis=0), label="Hybrid", color="steelblue")
        ax.fill_between(x, sm_hyb.mean(0)-sm_hyb.std(0), sm_hyb.mean(0)+sm_hyb.std(0), color="steelblue", alpha=0.2)
        ax.set_title("Curva de Aprendizaje") 
        ax.set_ylabel("Retorno (Recompensa)")
        if row_idx == 2: ax.set_xlabel("Episodios (Suavizados)")
        if row_idx == 0: ax.legend()

        # --- PANEL 2: DINÁMICA NSA ---
        ax = axes[row_idx, 1]
        ax.plot(hyb_alphas.mean(axis=0), color="seagreen", lw=2)
        ax.set_title("Dinámica NSA (Anomalía Promedio)")
        ax.set_ylabel("Nivel de Anomalía")
        if row_idx == 2: ax.set_xlabel("Episodios")

        # --- PANEL 3: CAJAS DE CONVERGENCIA ---
        ax = axes[row_idx, 2]
        f_base = res_base[:, -40:].mean(axis=1) 
        f_hyb = res_hyb[:, -40:].mean(axis=1)
        
        t_stat, p_value = stats.ttest_ind(f_hyb, f_base, equal_var=False)
        delta = (f_hyb.mean() - f_base.mean()) / (abs(f_base.mean()) + 1e-9)
        
        sns.boxplot(data=[f_base, f_hyb], ax=ax, palette=["crimson", "steelblue"])
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Base", "Hybrid"])
        ax.set_title(f"Δ Relativo: {delta:.2%} | p-value: {p_value:.4f}")
        ax.set_ylabel("Retorno Medio (Últimos 40 ep)")
        if row_idx == 2: ax.set_xlabel("Modelo")

    plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=3.5) 
    plt.savefig("figures/barrido_hiperparametros.png", dpi=150)
    print("Gráfica guardada con éxito en figures/barrido_hiperparametros.png")
    # plt.show() # Puedes descomentar esto si quieres que se abra la ventana emergente


def plot_metricas_adicionales():
    os.makedirs("figures", exist_ok=True)
    seeds = [42, 123, 999, 7, 55]
    configs = [
        {"id": 1, "label": "C1\n(lr=5e-4\nr=0.1, h=64)",  "color_b": "#E57373", "color_h": "#5C9BD6"},
        {"id": 2, "label": "C2\n(lr=1e-3\nr=0.05, h=32)", "color_b": "#E57373", "color_h": "#5C9BD6"},
        {"id": 3, "label": "C3\n(lr=1e-4\nr=0.2, h=128)", "color_b": "#E57373", "color_h": "#5C9BD6"},
    ]

    WINDOW_STD = 20   
    TARGET_PCT = 0.80 

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Métricas Adicionales: Estabilidad, Eficiencia Muestral y Coste Computacional",
                 fontsize=13, fontweight='bold', y=1.02)

    std_mov_base_configs = []   
    std_mov_hyb_configs  = []
    ep80_base_configs    = []   
    ep80_hyb_configs     = []
    time_base_configs    = []
    time_hyb_configs     = []

    for conf in configs:
        res_base, res_hyb = [], []
        for s in seeds:
            df_b = pd.read_csv(f"data/config{conf['id']}_seed{s}_base.csv")
            df_h = pd.read_csv(f"data/config{conf['id']}_seed{s}_hyb.csv")
            res_base.append(df_b['return'].values)
            res_hyb.append(df_h['return'].values)

        res_base = np.array(res_base)
        res_hyb  = np.array(res_hyb)

        def rolling_std(matrix, w):
            out = []
            for row in matrix:
                s_arr = pd.Series(row).rolling(w, min_periods=1).std().fillna(0).values
                out.append(s_arr)
            return np.array(out).mean(axis=0)

        std_mov_base_configs.append(rolling_std(res_base, WINDOW_STD))
        std_mov_hyb_configs.append(rolling_std(res_hyb,  WINDOW_STD))

        sm_base = smooth(res_base)
        sm_hyb  = smooth(res_hyb)

        def ep_at_pct(sm, pct):
            peak = sm.mean(axis=0).max()
            target = peak * pct
            idxs = np.where(sm.mean(axis=0) >= target)[0]
            return int(idxs[0]) if len(idxs) > 0 else len(sm.mean(axis=0)) - 1

        ep80_base_configs.append(ep_at_pct(sm_base, TARGET_PCT))
        ep80_hyb_configs.append(ep_at_pct(sm_hyb,  TARGET_PCT))

        timing_path = f"data/timing_config{conf['id']}.csv"
        if os.path.exists(timing_path):
            df_t = pd.read_csv(timing_path)
            time_base_configs.append(df_t['time_base'].mean())
            time_hyb_configs.append(df_t['time_hyb'].mean())
        else:
            time_base_configs.append(np.nan)
            time_hyb_configs.append(np.nan)

    labels   = [c["label"] for c in configs]
    x_ticks  = np.arange(len(configs))
    episodes = np.arange(len(std_mov_base_configs[0]))

    # --- PANEL IZQUIERDO: Estabilidad ---
    ax = axes[0]
    for i, conf in enumerate(configs):
        ax.plot(episodes, std_mov_base_configs[i],
                linestyle="--", alpha=0.7, color="#E57373",
                label="Baseline" if i == 0 else "_nolegend_")
        ax.plot(episodes, std_mov_hyb_configs[i],
                linestyle="-",  alpha=0.9, color="#5C9BD6",
                label="Híbrido"  if i == 0 else "_nolegend_")

    ax.set_title(f"Estabilidad del Entrenamiento\n(Std. Móvil del Retorno, ventana={WINDOW_STD} ep)", fontsize=10)
    ax.set_xlabel("Episodios")
    ax.set_ylabel("Desviación Estándar Móvil del Retorno")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax.text(0.97, 0.97, "↓ más estable", transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color="gray", bbox=dict(fc="white", ec="gray", pad=2, boxstyle="round"))

    # --- PANEL CENTRAL: Eficiencia muestral ---
    ax = axes[1]
    bar_w = 0.35
    bars_b = ax.bar(x_ticks - bar_w/2, ep80_base_configs, width=bar_w, color="#E57373", label="Baseline", alpha=0.85)
    bars_h = ax.bar(x_ticks + bar_w/2, ep80_hyb_configs, width=bar_w, color="#5C9BD6", label="Híbrido",  alpha=0.85)

    for bar in bars_b:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                str(int(bar.get_height())), ha="center", va="bottom", fontsize=8)
    for bar in bars_h:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                str(int(bar.get_height())), ha="center", va="bottom", fontsize=8)

    ax.set_title(f"Eficiencia Muestral\n(Episodio en que se alcanza el {int(TARGET_PCT*100)}% del retorno máximo)", fontsize=10)
    ax.set_xlabel("Configuración")
    ax.set_ylabel("Episodio")
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(labels, fontsize=8)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis="y")

    ax.text(0.97, 0.97, "↓ más eficiente", transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color="gray", bbox=dict(fc="white", ec="gray", pad=2, boxstyle="round"))

    # --- PANEL DERECHO: Coste computacional ---
    ax = axes[2]
    all_nan = all(np.isnan(t) for t in time_base_configs)

    if all_nan:
        ax.text(0.5, 0.5, "Archivo data/timing_config*.csv\nno encontrado.",
                ha="center", va="center", fontsize=10, color="gray", transform=ax.transAxes,
                bbox=dict(fc="#F5F5F5", ec="gray", pad=8, boxstyle="round"))
        ax.set_title("Coste Computacional\n(Tiempo medio por semilla)", fontsize=10)
        ax.axis("off")
    else:
        bars_b2 = ax.bar(x_ticks - bar_w/2, time_base_configs, width=bar_w, color="#E57373", label="Baseline", alpha=0.85)
        bars_h2 = ax.bar(x_ticks + bar_w/2, time_hyb_configs, width=bar_w, color="#5C9BD6", label="Híbrido",  alpha=0.85)

        for i, (tb, th) in enumerate(zip(time_base_configs, time_hyb_configs)):
            if not np.isnan(tb) and not np.isnan(th):
                sobr = (th - tb) / tb * 100
                ax.text(x_ticks[i] + bar_w/2, th + 0.5, f"+{sobr:.1f}%", ha="center", va="bottom", fontsize=8, color="#1565C0")

        ax.set_title("Coste Computacional\n(Tiempo medio por semilla, segundos)", fontsize=10)
        ax.set_xlabel("Configuración")
        ax.set_ylabel("Tiempo (s)")
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(labels, fontsize=8)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig("figures/metricas_adicionales.png", dpi=150, bbox_inches="tight")
    print("Gráfica guardada en figures/metricas_adicionales.png")
    # plt.show()

if __name__ == "__main__":
    plot_sweep()
    plot_metricas_adicionales()