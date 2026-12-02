# Pronóstico de Demanda de Taxis (Series Temporales)

[🇬🇧 Read in English](README.md)

Proyecto de series temporales (bootcamp de Data Science de TripleTen) para Sweet Lift Taxi: predecir la cantidad de pedidos de taxi en los aeropuertos para la **próxima hora**, de modo que la compañía pueda atraer más conductores en las horas pico.

## Objetivo

Construir un modelo cuyo **RECM (RMSE) en el conjunto de prueba sea ≤ 48**. Los datos se dividen cronológicamente (sin mezclar): el último 10% es la prueba, el último 10% del resto es validación y lo demás es entrenamiento.

## Enfoque

1. **Preparación:** carga de datos con la fecha como índice, verificación de orden y remuestreo a intervalos de una hora.
2. **Análisis:** descomposición estacional (tendencia, estacionalidad y residuos).
   - La demanda crece de forma progresiva a lo largo de los seis meses analizados.
   - Estacionalidad diaria de 24 horas: pico cerca de la medianoche y valle cerca de las 6 AM, consistente durante la semana.
   - Cerca del 4% de los residuos son atípicos (a más de 50 pedidos de la media); se conservaron porque son picos de demanda que el modelo debe aprender.
3. **Ingeniería de características:** hora, día, día de la semana, rezagos de 1 y 24 horas y media móvil de 3 horas (calculada con `shift(1)` para evitar fuga de información).
4. **Modelado:** Regresión Lineal, Random Forest (búsqueda sobre `n_estimators` y `max_depth`) y CatBoost (varias tasas de aprendizaje). Los hiperparámetros y el modelo final se eligen con el **conjunto de validación**.
5. **Prueba:** cada modelo se reentrena con entrenamiento + validación usando sus mejores hiperparámetros y se evalúa **una sola vez** en el conjunto de prueba, que no se usó para ninguna decisión.

## Resultados

| Modelo | RECM validación | RECM prueba |
|---|---|---|
| Regresión Lineal | 36.20 | 48.03 |
| Random Forest (`n_estimators=200`, `max_depth=15`) | 35.40 | 49.03 |
| **CatBoost** (`learning_rate=0.03`, 500 iteraciones, profundidad 6) | **35.08** | **42.97** |

El modelo final se eligió con el conjunto de validación (CatBoost) y se evaluó una sola vez en prueba: **RECM de 42.97, por debajo del objetivo de 48**. Los otros dos modelos no lo cumplieron. El RECM en prueba es mayor que en validación, lo que es razonable porque la prueba es el último periodo de la serie, con demanda más alta y variable.

## Tecnologías

Python, pandas, statsmodels, scikit-learn, CatBoost, matplotlib. Jupyter Notebook.

## Contenido del repositorio

- `prediccion_demanda_taxis.ipynb`: análisis completo y modelos.

## Datos

Se incluye `data/taxi.csv`: pedidos (`num_orders`) cada 10 minutos entre marzo y agosto de 2018, que el notebook remuestrea a totales por hora. Para ejecutarlo, instala las dependencias (`pandas`, `scikit-learn`, `statsmodels`, `catboost`, `matplotlib`) y corre el notebook desde la raíz del repositorio.

## Autora

Gladys Vanesa M. G. — [LinkedIn](https://www.linkedin.com/in/gladysvanesamg) · [GitHub](https://github.com/gladysv56)
