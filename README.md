<a href="https://siani.ulpgc.es" target="_blank"><img src="https://www.ulpgc.es/sites/default/files/ArchivosULPGC/identidad-corporativa/NuevoLogo/siani_rev_hc.png" alt="SIANI-ULPGC" align="right" width="516" height="150" /></a>
# Recomendador de revistas científicas

Trabajo de curso de **Ciencia de Datos en Ingeniería** (Máster SIANI, ULPGC, 2025/26).
A partir del título, el resumen y las palabras clave de un artículo, el sistema recomienda
una de cuatro revistas de Elsevier:

| Id | Revista | Abrev. |
|---|---|---|
| 1 | Applied Ergonomics | AE |
| 2 | Neural Networks | NN |
| 3 | Expert Systems with Applications | ESWA |
| 5 | Pattern Recognition | PR |

El corpus abarca los artículos publicados entre 2020 y 2024. Se comparan dos aproximaciones:
una **clásica** con scikit-learn (Bag of Words / TF-IDF y clasificadores lineales) y otra
**conexionista** con PyTorch.

## Protocolo de evaluación

* **Corpus estricto**: se usan solo los artículos cuyo DOI pertenece a la revista. La carpeta 5
  incluía 1 574 artículos de *Pattern Recognition Letters*; también había capítulos de libro y
  artículos de *ESWA: X*. Todo ello se excluye del corpus principal y se conserva para un
  análisis de sensibilidad (`--corpus as_supplied`).
* **Partición temporal**: se entrena con 2020–2022 y se selecciona con 2023. Después se reentrena
  con 2020–2023 y se evalúa **una sola vez** en 2024, que simula la llegada de artículos nuevos.
* El vocabulario, los pesos TF-IDF y cualquier ajuste se calculan solo con el entrenamiento.
* Se eliminan los DOI duplicados. Además, se retira de la evaluación cualquier artículo cuyo
  título o resumen ya aparezca en el entrenamiento.
* La métrica principal es el **F1 macro**. También se dan resultados por revista, matrices de
  confusión e intervalos por bootstrap pareado sobre los mismos artículos.

## Resultados principales (prueba 2024, corpus estricto)

Cifras generadas por `src/make_report.py` (`results/cifras.json`).

| Modelo | F1 macro 2024 |
|---|---|
| Original (TF-IDF + LinearSVC) con partición aleatoria 80/20 | 0,767 (no comparable: otro protocolo) |
| Misma configuración original, partición temporal | 0,713 |
| Bag of Words + MultinomialNB (punto de partida) | 0,694 |
| **TF-IDF 1–2g + LinearSVC balanced (modelo final)** | **0,722** (IC 95 % [0,708; 0,736]) |
| PyTorch: MLP sobre TF-IDF (media de 3 semillas) | 0,725 ± 0,002 |
| PyTorch: CNN 1D desde cero | 0,649 |

El modelo clásico y el MLP neuronal rinden igual: la diferencia es -0,0045, con IC [-0,0126; 0,0041].
Se recomienda el clásico porque es más simple, determinista e interpretable. Los errores se concentran
entre NN, ESWA y PR. Si se recomiendan dos revistas, la correcta está entre ellas en el 91,1 % de los artículos de 2024.
Un ensamble SVM + MLP llega a 0,728 (+0,006 frente a la SVM; `src/exp_extra.py`).

## Reproducción

```bash
git lfs install && git lfs pull        # descarga data/raw y los modelos
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
./run_all.sh                           # ~2 h en CPU; deja los logs en results/logs/
```

Pasos sueltos:

```bash
python src/build_corpus.py                              # corpus + auditoría (results/audit)
python src/exp_protocol.py                              # efecto del protocolo
python src/exp_classical.py --stage val                 # selección (2023)
python src/exp_classical.py --stage test --save-model tfidf_linsvm_bal_nostop
python src/exp_neural.py --stage val                    # PyTorch, early stopping en 2023
python src/exp_neural.py --stage test                   # PyTorch, prueba 2024
python src/make_report.py                               # tablas, figuras y errores
python src/predict.py --title "..." --abstract "..." --keywords "a; b"
cd docs/report && latexmk -pdf memoria.tex              # memoria (usa tables/ y figures/)
npm install pptxgenjs && node docs/presentacion/build_deck.js   # presentación
```

Los logs de las ejecuciones que generaron los resultados actuales están en `results/logs/`.

## Estructura

```
data/raw/                JSON originales por revista y año (Git LFS)
data/processed/          corpus.csv.gz (nuevo, con motivo de exclusión) y dataset.csv (original)
src/                     código actual
  common.py              rutas, particiones, métricas, bootstrap
  build_corpus.py        limpieza, deduplicación y auditoría
  features.py            BoW, TF-IDF, stemming y conceptos como términos
  offsets.py             umbrales por clase ajustados por validación cruzada interna
  exp_protocol.py        misma configuración bajo distintos protocolos
  exp_classical.py       experimentos scikit-learn
  exp_neural.py          experimentos PyTorch
  make_report.py         tablas LaTeX/CSV, figuras y análisis de errores
  exp_extra.py           ponderación temporal, ensamble SVM+MLP y acierto top-2
  predict.py             recomendación para un artículo nuevo
  legacy/                scripts originales (punto de partida reproducido)
results/                 métricas, predicciones, auditoría y errores (todo generado)
models/                  modelos finales; models/legacy contiene los originales
docs/report/             memoria (LaTeX + PDF), tablas y figuras generadas
docs/presentacion/       presentación PowerPoint de la defensa
docs/legacy/             memoria y resultados del trabajo original
notebooks/legacy/        notebooks originales
```

## Autor

Imanol Benito Quintero Bermúdez ([@imanolqb](https://github.com/imanolqb))
