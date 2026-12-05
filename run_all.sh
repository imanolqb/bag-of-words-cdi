#!/usr/bin/env bash
# Reproduce todos los resultados, tablas y figuras desde los JSON de data/raw.
# Tiempo aproximado en 4 núcleos de CPU: ~2 h (la mayor parte, la parte neuronal).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results/logs
run() { local log="$1"; shift; echo ">> $*"; python "$@" 2>&1 | tee "results/logs/$log.log"; }

# 0. Referencia: scripts originales (partición aleatoria 80/20)
run legacy_01 src/legacy/01_build_dataset.py
run legacy_02 src/legacy/02_train_sklearn.py
run legacy_03 src/legacy/03_train_pytorch.py

# 1. Corpus limpio y auditoría
run build_corpus src/build_corpus.py
# 2. Efecto del protocolo de evaluación
run protocol src/exp_protocol.py
# 3. Aproximación clásica: selección en 2023 y prueba final en 2024
run classical_val src/exp_classical.py --stage val
run classical_test src/exp_classical.py --stage test --save-model tfidf_linsvm_bal_nostop
# 4. Aproximación conexionista
run neural_val src/exp_neural.py --stage val
run neural_test src/exp_neural.py --stage test
# 5. Análisis de sensibilidad: carpetas tal como se entregaron
run classical_val_as_supplied src/exp_classical.py --stage val --corpus as_supplied
run classical_test_as_supplied src/exp_classical.py --stage test --corpus as_supplied
# 6. Experimentos adicionales: ponderación temporal, ensamble y top-2
run exp_extra src/exp_extra.py
# 7. Tablas, figuras y análisis de errores; memoria y presentación
run make_report src/make_report.py
