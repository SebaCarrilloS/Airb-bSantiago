# Sistema de Forecasting y Pricing Dinámico  
### Caso de estudio: Airbnb Santiago

## 1. Contexto del problema

En mercados de alojamiento de corta estadía, como Airbnb, la fijación de precios es
un problema dinámico: la demanda varía en el tiempo según estacionalidad,
calendario, eventos y comportamiento reciente del mercado.

El objetivo de este proyecto es evaluar si un sistema de **forecasting de ocupación**
puede servir como insumo para **decisiones de pricing**, y cuantificar su impacto
económico mediante una simulación controlada.

El foco no está en construir el modelo más complejo, sino en **conectar datos,
modelos y decisiones de negocio** de manera consistente y realista.

---

## 2. Datos utilizados

Se utilizan datos públicos de Airbnb para la ciudad de Santiago, en particular:

- `calendar.csv(.gz)`: disponibilidad diaria y precios por listing
- `listings.csv(.gz)`: información estructural de los alojamientos

“Los datos son públicos, pero por tamaño y buenas prácticas de versionamiento no se incluyen en el repositorio. El pipeline asume su descarga desde la fuente oficial.

A partir de estos datos se construye una **serie temporal diaria agregada** del
mercado, con métricas como:

- tasa de ocupación diaria
- precio promedio
- número de listings activos


---

## 3. Estructura del proyecto

Airb&b Santiago/
│
├── data/
│ ├── raw/ # Datos originales (no incluidos)
│ └── processed/ # Dataset procesado para modelado
│ └── dataset_ocupacion_features.csv
│
├── notebooks/
│ ├── 01_eda.ipynb
│ ├── 02_feature_engineer.ipynb
│ ├── 03_forecasting.ipynb
│ └── 04_pricing_simulation.ipynb
│
├── outputs/
│ ├── resumen_modelos.csv
│ ├── resumen_pricing.csv
│ └── serie_pricing.csv
│
├── main.py # Pipeline ejecutable end-to-end
├── requirements.txt
└── README.md


---

## 4. Descripción de los notebooks

### 📘 Notebook 01 – Análisis Exploratorio (EDA)

- Construcción de la serie diaria agregada de ocupación del mercado.
- Análisis de patrones temporales y estabilidad de la ocupación.
- Incorporación de variables de calendario (fines de semana y feriados en Chile).

**Conclusión:**  
La ocupación diaria presenta patrones claros y estables, lo que justifica el uso de
modelos de forecasting y su aplicación a decisiones de pricing.

---

### 📘 Notebook 02 – Feature Engineering

- Generación de variables de calendario (día de la semana, mes, semana del año).
- Construcción de lags y estadísticas móviles de la ocupación.
- Prevención explícita de *data leakage* mediante el uso de `shift`.
- Definición de un esquema de validación temporal (train / validation / test).
- Construcción del dataset final y guardado en `data/processed`.

**Conclusión:**  
Se obtiene un dataset robusto, coherente con un escenario real de producción y
listo para evaluación de modelos.

---

### 📘 Notebook 03 – Forecasting de ocupación

- Evaluación de modelos base:
  - Naive (lag 1)
  - Promedio móvil
- Entrenamiento y evaluación de un modelo LSTM con TensorFlow.
- Comparación mediante métricas MAE y RMSE sobre el conjunto de test.

**Resultado clave:**  
El modelo naive supera tanto al promedio móvil como al LSTM.

**Decisión técnica:**  
Dada la alta inercia de la serie, modelos simples resultan más precisos, estables e
interpretables. El uso de deep learning no se justifica en este contexto.

---

### 📘 Notebook 04 – Simulación de Pricing

- Uso del forecast naive como proxy de demanda esperada.
- Definición de una estrategia base de precio fijo.
- Definición de una política de pricing dinámico basada en reglas simples.
- Simulación de ingresos diarios y cálculo de uplift económico.
- Análisis de sensibilidad frente a distintos parámetros de pricing.

**Conclusión:**  
El valor del sistema no está en la complejidad del modelo, sino en su capacidad para
habilitar **mejores decisiones de negocio**.

---

## 5. Pipeline ejecutable (`main.py`)

El archivo `main.py` permite ejecutar un pipeline completo sin necesidad de abrir
los notebooks:

- Carga del dataset procesado.
- Evaluación de modelos baseline de forecasting.
- Simulación de pricing (baseline vs dinámico).
- Generación de archivos de salida con métricas y resultados económicos.

### Ejecución básica

python main.py

### Ejecución con parámetros

python main.py --umbral_alto 0.75 --umbral_bajo 0.35 --ajuste_pct 0.15


Los resultados se guardan automáticamente en la carpeta `outputs/`.

---

## 6. Principales decisiones técnicas

- Se prioriza **robustez y simplicidad** por sobre complejidad innecesaria.
- Los modelos complejos se prueban y se descartan cuando no aportan valor.
- La validación respeta estrictamente la naturaleza temporal del problema.
- El foco del proyecto está en la **toma de decisiones de negocio**, no en el modelo.

---

## 7. Requisitos

El proyecto fue desarrollado utilizando **Python 3.12**.

Principales dependencias:

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- holidays
- tensorflow

Las dependencias completas se encuentran en `requirements.txt`.



