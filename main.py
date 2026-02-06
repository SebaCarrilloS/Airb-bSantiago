from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error


# -----------------------------
# Configuración / Parámetros
# -----------------------------
@dataclass
class Config:
    ruta_proyecto: Path
    ruta_dataset: Path
    ruta_outputs: Path

    target: str = "tasa_ocupacion"
    columna_fecha: str = "date"

    train_ratio: float = 0.70
    val_ratio: float = 0.15

    # Baselines
    ventana_ma: int = 7

    # Pricing
    umbral_alto: float = 0.70
    umbral_bajo: float = 0.40
    ajuste_pct: float = 0.10  # +/-10%
    usar_precio_promedio: bool = True
    precio_fallback: float = 50.0  # si no hay precio_promedio


# -----------------------------
# Utilidades
# -----------------------------
def evaluar_metricas(y_true: pd.Series, y_pred: pd.Series, nombre: str) -> dict:
    """Devuelve MAE y RMSE en forma robusta (sin squared=False)."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"modelo": nombre, "MAE": mae, "RMSE": rmse}


def split_temporal(df: pd.DataFrame, train_ratio: float, val_ratio: float):
    n = len(df)
    fin_train = int(n * train_ratio)
    fin_val = int(n * (train_ratio + val_ratio))
    df_train = df.iloc[:fin_train].copy()
    df_val = df.iloc[fin_train:fin_val].copy()
    df_test = df.iloc[fin_val:].copy()
    return df_train, df_val, df_test


def precio_dinamico(precio_base: float, ocupacion_pred: float, umbral_alto: float, umbral_bajo: float, ajuste_pct: float) -> float:
    """Regla simple de pricing: sube/baja según ocupación esperada."""
    subida = 1.0 + ajuste_pct
    bajada = 1.0 - ajuste_pct

    if ocupacion_pred >= umbral_alto:
        return precio_base * subida
    if ocupacion_pred <= umbral_bajo:
        return precio_base * bajada
    return precio_base


# -----------------------------
# Pipeline principal
# -----------------------------
def main(cfg: Config) -> int:
    # 1) Cargar dataset procesado
    if not cfg.ruta_dataset.exists():
        raise FileNotFoundError(
            f"No existe el dataset procesado en: {cfg.ruta_dataset}\n"
            "Asegúrate de correr el Notebook 02 y guardar el CSV en data/processed."
        )

    df = pd.read_csv(cfg.ruta_dataset, parse_dates=[cfg.columna_fecha])
    df = df.sort_values(cfg.columna_fecha).reset_index(drop=True)

    # 2) Validaciones mínimas
    cols_necesarias = {cfg.columna_fecha, cfg.target}
    faltan = cols_necesarias - set(df.columns)
    if faltan:
        raise ValueError(f"Faltan columnas necesarias en el dataset: {faltan}")

    tiene_precio = "precio_promedio" in df.columns
    if cfg.usar_precio_promedio and not tiene_precio:
        print("⚠️  Aviso: no existe 'precio_promedio' en el dataset. Se usará precio_fallback.")
    if not cfg.usar_precio_promedio:
        print("ℹ️  Precio promedio desactivado por configuración. Se usará precio_fallback.")

    # 3) Split temporal
    df_train, df_val, df_test = split_temporal(df, cfg.train_ratio, cfg.val_ratio)

    # 4) Baselines (en TEST)
    # Nota: para baselines solo necesitamos la serie y_test
    y_test = df_test[cfg.target].copy()

    resultados = []

    # Naive: y(t)=y(t-1)
    y_pred_naive = y_test.shift(1).dropna()
    y_true_naive = y_test.loc[y_pred_naive.index]
    resultados.append(evaluar_metricas(y_true_naive, y_pred_naive, "Naive (lag 1)"))

    # MA ventana N
    y_pred_ma = y_test.rolling(cfg.ventana_ma).mean().dropna()
    y_true_ma = y_test.loc[y_pred_ma.index]
    resultados.append(evaluar_metricas(y_true_ma, y_pred_ma, f"Moving Average ({cfg.ventana_ma} días)"))

    df_resultados_modelos = pd.DataFrame(resultados)

    # 5) Pricing Simulation (sobre el mismo TEST, usando forecast naive como señal)
    df_sim = df_test[[cfg.columna_fecha, cfg.target]].copy()
    df_sim = df_sim.rename(columns={cfg.target: "ocupacion_real"})

    # Forecast: naive 1 paso (ocupación predicha para día t = ocupación real en t-1)
    df_sim["ocupacion_pred"] = df_sim["ocupacion_real"].shift(1)

    # Precio base
    if cfg.usar_precio_promedio and tiene_precio:
        df_sim["precio_base"] = df_test["precio_promedio"].values
    else:
        df_sim["precio_base"] = cfg.precio_fallback

    # El primer día no tiene predicción naive
    df_sim = df_sim.dropna(subset=["ocupacion_pred"]).reset_index(drop=True)

    # Estrategia base (precio fijo)
    df_sim["precio_baseline"] = df_sim["precio_base"]
    df_sim["revenue_baseline"] = df_sim["precio_baseline"] * df_sim["ocupacion_real"]

    # Estrategia dinámica
    df_sim["precio_dinamico"] = [
        precio_dinamico(p, yhat, cfg.umbral_alto, cfg.umbral_bajo, cfg.ajuste_pct)
        for p, yhat in zip(df_sim["precio_base"], df_sim["ocupacion_pred"])
    ]
    df_sim["revenue_dinamico"] = df_sim["precio_dinamico"] * df_sim["ocupacion_real"]

    # Uplift
    df_sim["uplift_diario"] = df_sim["revenue_dinamico"] - df_sim["revenue_baseline"]
    df_sim["uplift_acumulado"] = df_sim["uplift_diario"].cumsum()

    rev_base = float(df_sim["revenue_baseline"].sum())
    rev_dyn = float(df_sim["revenue_dinamico"].sum())
    uplift_abs = rev_dyn - rev_base
    uplift_pct = (uplift_abs / rev_base) if rev_base != 0 else np.nan

    resumen_pricing = pd.DataFrame([{
        "revenue_baseline_total": rev_base,
        "revenue_dinamico_total": rev_dyn,
        "uplift_abs": uplift_abs,
        "uplift_pct": uplift_pct,
        "umbral_alto": cfg.umbral_alto,
        "umbral_bajo": cfg.umbral_bajo,
        "ajuste_pct": cfg.ajuste_pct,
        "precio_usado": "precio_promedio" if (cfg.usar_precio_promedio and tiene_precio) else f"fallback_{cfg.precio_fallback}"
    }])

    # 6) Guardar outputs
    cfg.ruta_outputs.mkdir(parents=True, exist_ok=True)

    ruta_resumen_modelos = cfg.ruta_outputs / "resumen_modelos.csv"
    ruta_resumen_pricing = cfg.ruta_outputs / "resumen_pricing.csv"
    ruta_serie_pricing = cfg.ruta_outputs / "serie_pricing.csv"

    df_resultados_modelos.to_csv(ruta_resumen_modelos, index=False)
    resumen_pricing.to_csv(ruta_resumen_pricing, index=False)
    df_sim.to_csv(ruta_serie_pricing, index=False)

    # 7) Prints finales
    print("\n==============================")
    print("✅ RESUMEN – Forecasting (Test)")
    print("==============================")
    print(df_resultados_modelos.to_string(index=False))

    print("\n==============================")
    print("✅ RESUMEN – Pricing Simulation (Test)")
    print("==============================")
    print(resumen_pricing.to_string(index=False))

    print("\n📁 Archivos guardados en:")
    print(" -", ruta_resumen_modelos)
    print(" -", ruta_resumen_pricing)
    print(" -", ruta_serie_pricing)

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline ejecutable: forecasting simple + pricing simulation (Airbnb Santiago).")
    parser.add_argument(
        "--ruta_proyecto",
        type=str,
        default=r"C:\Users\sebas\OneDrive\Desktop\Proyecto Chatbot\Airb&b Santiago",
        help="Ruta raíz del proyecto."
    )
    parser.add_argument("--umbral_alto", type=float, default=0.70, help="Umbral alto de ocupación predicha para subir precio.")
    parser.add_argument("--umbral_bajo", type=float, default=0.40, help="Umbral bajo de ocupación predicha para bajar precio.")
    parser.add_argument("--ajuste_pct", type=float, default=0.10, help="Ajuste porcentual de precio (+/-). Ej: 0.10 = 10%.")
    parser.add_argument("--ventana_ma", type=int, default=7, help="Ventana del baseline Moving Average.")
    parser.add_argument("--no_precio_promedio", action="store_true", help="No usar precio_promedio aunque exista; usar fallback.")
    parser.add_argument("--precio_fallback", type=float, default=50.0, help="Precio base fijo si no existe precio_promedio.")

    args = parser.parse_args()

    ruta_proyecto = Path(args.ruta_proyecto)
    cfg = Config(
        ruta_proyecto=ruta_proyecto,
        ruta_dataset=ruta_proyecto / "data" / "processed" / "dataset_ocupacion_features.csv",
        ruta_outputs=ruta_proyecto / "outputs",
        umbral_alto=args.umbral_alto,
        umbral_bajo=args.umbral_bajo,
        ajuste_pct=args.ajuste_pct,
        ventana_ma=args.ventana_ma,
        usar_precio_promedio=not args.no_precio_promedio,
        precio_fallback=args.precio_fallback
    )

    raise SystemExit(main(cfg))