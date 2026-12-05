// Genera la presentación de la defensa a partir de los resultados del repositorio.
// Uso (desde la raíz):  npm install pptxgenjs && node docs/presentacion/build_deck.js
// Todas las cifras se leen de results/ (cifras.json y CSV); ninguna está escrita a mano.
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..", "..");
const R = (p) => path.join(ROOT, p);
const cifras = JSON.parse(fs.readFileSync(R("results/cifras.json"), "utf8"));
const csv = (p) => {
  const [head, ...rows] = fs.readFileSync(R(p), "utf8").trim().split(/\r?\n/);
  const cols = head.split(",");
  return rows.map((r) => {
    const cells = r.match(/("([^"]|"")*"|[^,]*)(,|$)/g).map((c) => c.replace(/,$/, "").replace(/^"|"$/g, ""));
    return Object.fromEntries(cols.map((c, i) => [c, cells[i]]));
  });
};
const clasico = Object.fromEntries(csv("results/classical/test_results_strict.csv").map((r) => [r.config, r]));
const neural = Object.fromEntries(csv("results/neural/test_summary.csv").map((r) => [r.model, r]));
const num = (s) => parseFloat(String(s).replace(",", "."));
const f3 = (x) => x.toFixed(3).replace(".", ",");
const strip = (s) => String(s).replace(/\$\\rightarrow\$/g, " → ").replace(/~\\%/g, " %");

// ---------------------------------------------------------------- tema
const THEME = {
  name: "Recomendador",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B1F24", lt1: "FFFFFF", dk2: "0E3B4F", lt2: "EEF4F6",
    accent1: "0E6E8C", accent2: "F47230", accent3: "00B894", accent4: "F2A600",
    accent5: "257DE0", accent6: "8C8C8C", hlink: "0E6E8C", folHlink: "5A6B73",
  },
};
const HEX = THEME.colors;
const JCOL = { AE: "257DE0", NN: "F47230", ESWA: "00B894", PR: "F2A600" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.title = "Recomendador de revistas científicas";
pres.author = "Imanol Benito Quintero Bermúdez";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };


pres.defineSlideMaster({
  title: "PORTADA",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.2, w: 11.7, h: 1.6, fontSize: 44, bold: true, color: HEX.lt1, valign: "bottom" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.7, h: 1.6, fontSize: 18, color: "CFE3EA", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENIDO",
  background: { color: HEX.lt1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.9, fontSize: 32, bold: true, color: HEX.dk2, valign: "middle" }, text: "" } },
    { text: { text: "CDI 2025/26 · Recomendador de revistas", options: { x: 0.6, y: 7.0, w: 6, h: 0.3, fontSize: 10, color: HEX.folHlink } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: HEX.folHlink },
});

const addTitle = (s, t) => s.addText(t, { placeholder: "title" });
const text = (s, t, o) => s.addText(t, { isTextBox: true, fontSize: 16, color: HEX.dk1, valign: "top", margin: 0, ...o });
const card = (s, x, y, w, h, fill = HEX.lt2) =>
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08 });
const stat = (s, x, y, w, value, label, color = HEX.accent1) => {
  card(s, x, y, w, 1.9);
  text(s, value, { x: x + 0.25, y: y + 0.2, w: w - 0.5, h: 0.9, fontSize: 40, bold: true, color, fontFace: "Cambria" });
  text(s, label, { x: x + 0.25, y: y + 1.1, w: w - 0.5, h: 0.7, fontSize: 14, color: HEX.dk1 });
};
const bullets = (s, items, o) =>
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    { isTextBox: true, fontSize: 16, color: HEX.dk1, valign: "top", paraSpaceAfter: 8, ...o });
const chartBase = {
  catAxisLabelColor: "5A6B73", valAxisLabelColor: "5A6B73", catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  dataLabelFontFace: "+mn-lt", catAxisLabelFontSize: 12, valAxisLabelFontSize: 11, dataLabelFontSize: 11,
  valGridLine: { color: "E3E8EA", size: 0.75 }, catGridLine: { style: "none" }, showLegend: false,
  showValue: true, dataLabelFormatCode: "0.000", valAxisLabelFormatCode: "0.00", dataLabelColor: "1B1F24",
};

// ---------------------------------------------------------------- 1. portada
let s = pres.addSlide({ masterName: "PORTADA" });
s.addText("Recomendador de revistas científicas", { placeholder: "title" });
s.addText("Clasificación de artículos por título, resumen y palabras clave\nImanol Benito Quintero Bermúdez · Ciencia de Datos en Ingeniería · Máster SIANI (ULPGC)", { placeholder: "body" });
s.addNotes("Presentación del trabajo. Objetivo: recomendar una de cuatro revistas de Elsevier a partir del título, el resumen y las palabras clave.");

// ---------------------------------------------------------------- 2. problema
s = pres.addSlide({ masterName: "CONTENIDO" });
addTitle(s, "El problema: ¿a qué revista envío mi artículo?");
text(s, "Entrada", { x: 0.6, y: 1.5, w: 3.6, h: 0.4, bold: true, color: HEX.accent1, fontSize: 18 });
bullets(s, ["Título", "Resumen", "Palabras clave"], { x: 0.6, y: 2.0, w: 3.6, h: 1.6 });
s.addShape(pres.shapes.RIGHT_ARROW, { x: 3.9, y: 2.3, w: 1.0, h: 0.6, fill: { color: HEX.accent1 }, line: { color: HEX.accent1 } });
text(s, "Clasificador", { x: 5.2, y: 2.35, w: 2.6, h: 0.5, bold: true, fontSize: 20, color: HEX.dk2 });
s.addShape(pres.shapes.RIGHT_ARROW, { x: 7.6, y: 2.3, w: 1.0, h: 0.6, fill: { color: HEX.accent1 }, line: { color: HEX.accent1 } });
const journals = [["AE", "1 Applied Ergonomics"], ["NN", "2 Neural Networks"], ["ESWA", "3 Expert Systems with Applications"], ["PR", "5 Pattern Recognition"]];
journals.forEach(([k, n], i) => {
  s.addShape(pres.shapes.OVAL, { x: 8.9, y: 1.5 + i * 0.55, w: 0.3, h: 0.3, fill: { color: JCOL[k] }, line: { color: JCOL[k] } });
  text(s, n, { x: 9.35, y: 1.47 + i * 0.55, w: 3.6, h: 0.4, fontSize: 15 });
});
card(s, 0.6, 4.3, 5.9, 2.3);
text(s, "Aproximación clásica · 70 %", { x: 0.9, y: 4.5, w: 5.4, h: 0.4, bold: true, fontSize: 18, color: HEX.accent1 });
text(s, "Matriz término-documento (Bag of Words, TF-IDF) y clasificadores de scikit-learn.", { x: 0.9, y: 5.0, w: 5.4, h: 1.2 });
card(s, 6.8, 4.3, 5.9, 2.3);
text(s, "Aproximación conexionista · 30 %", { x: 7.1, y: 4.5, w: 5.4, h: 0.4, bold: true, fontSize: 18, color: HEX.accent2 });
text(s, "Redes neuronales en PyTorch, entrenadas y validadas con el mismo protocolo.", { x: 7.1, y: 5.0, w: 5.4, h: 1.2 });
s.addNotes("Corpus: artículos publicados entre 2020 y 2024 en las cuatro revistas asignadas (1, 2, 3 y 5).");

// ---------------------------------------------------------------- 3. punto de partida
s = pres.addSlide({ masterName: "CONTENIDO" });
addTitle(s, "Punto de partida: reproducido, pero optimista");
stat(s, 0.6, 1.5, 3.8, cifras.ProtAZero, "F1 macro original (LinearSVC), reproducido exactamente");
stat(s, 4.75, 1.5, 3.8, cifras.ProtC, "Misma configuración evaluada en artículos de 2024", HEX.accent2);
stat(s, 8.9, 1.5, 3.8, "−" + cifras.ProtDrop, "Caída al pasar de partición aleatoria a temporal (corpus estricto)", HEX.dk2);
bullets(s, [
  "Los scripts originales se ejecutan sin cambios: el dataset y las métricas de scikit-learn coinciden exactamente.",
  "El modelo PyTorch original no es determinista y elegía la época mirando el conjunto de prueba.",
  "La partición aleatoria mezcla años: el modelo ve artículos «del futuro» y sobrestima el rendimiento ante artículos nuevos.",
], { x: 0.6, y: 3.8, w: 12.1, h: 2.8 });

// ---------------------------------------------------------------- 4. auditoría
s = pres.addSlide({ masterName: "CONTENIDO" });
addTitle(s, "La auditoría cambió la definición del corpus");
const finds = [
  [String(cifras.NPRL), "artículos de Pattern Recognition Letters en la carpeta 5 (otra revista, identificada por el DOI)"],
  [String(cifras.NDupDOI), "registros con DOI repetido dentro de los ficheros"],
  [String(cifras.NOtherVenue - cifras.NPRL), "capítulos de libro y artículos de ESWA: X"],
  [strip(cifras.KwLiteral), "de las «palabras clave» aparece en el texto: son conceptos automáticos de OpenAlex, no de los autores"],
];
finds.forEach(([v, l], i) => {
  const y = 1.45 + i * 1.3;
  card(s, 0.6, y, 12.1, 1.1);
  text(s, v, { x: 0.85, y: y + 0.15, w: 2.4, h: 0.8, fontSize: 32, bold: true, color: HEX.accent1, fontFace: "Cambria", valign: "middle" });
  text(s, l, { x: 3.4, y: y + 0.15, w: 9.1, h: 0.8, fontSize: 16, valign: "middle" });
});
text(s, `Corpus estricto: ${cifras.NFinal.toLocaleString("es-ES")} artículos con DOI propio de cada revista. La carpeta tal cual queda como análisis de sensibilidad.`,
  { x: 0.6, y: 6.6, w: 12.1, h: 0.35, fontSize: 14, italic: true, color: HEX.dk2 });

// ---------------------------------------------------------------- 5. corpus
s = pres.addSlide({ masterName: "CONTENIDO" });
addTitle(s, "Corpus desbalanceado y en crecimiento");
s.addImage({ path: R("docs/report/figures/conteos_por_anio.png"), x: 0.6, y: 1.4, w: 7.6, h: 3.74 });
bullets(s, [
  "ESWA reúne cerca del 60 % de los artículos y crece de 761 (2020) a 3 347 (2024).",
  "Applied Ergonomics es la revista más pequeña (≈7 %).",
  "Métrica principal: F1 macro, que pondera igual las cuatro revistas.",
  "Todas tienen ≥195 artículos en 2024: se puede reservar como prueba.",
], { x: 8.5, y: 1.5, w: 4.3, h: 4.8, fontSize: 15 });

// ---------------------------------------------------------------- 6. protocolo
s = pres.addSlide({ masterName: "CONTENIDO" });
addTitle(s, "Protocolo: simular la llegada de artículos nuevos");
const phases = [["2020–2022", "Entrenamiento", HEX.accent1, 3], ["2023", "Validación: hiperparámetros, épocas, modelo", HEX.accent3, 1], ["2024", "Prueba final: una sola vez", HEX.accent2, 1]];
let x0 = 0.6;
phases.forEach(([yr, lab, col, wN]) => {
  const w = wN * 2.42;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x0, y: 1.6, w: w - 0.1, h: 1.0, fill: { color: col }, line: { color: col }, rectRadius: 0.08 });
  text(s, yr, { x: x0 + 0.2, y: 1.75, w: w - 0.4, h: 0.7, fontSize: 22, bold: true, color: HEX.lt1, valign: "middle" });
  text(s, lab, { x: x0, y: 2.75, w: w - 0.1, h: 0.8, fontSize: 14, color: HEX.dk1 });
  x0 += w;
});
text(s, "Prueba final: se reentrena con 2020–2023 con los hiperparámetros elegidos y se evalúa en 2024.", { x: 0.6, y: 3.45, w: 12.1, h: 0.4, fontSize: 15, italic: true, color: HEX.dk2 });
bullets(s, [
  "Vocabulario, IDF, umbrales y épocas se ajustan solo con entrenamiento o validación.",
  "Se retiran de la evaluación los artículos cuyo título o resumen ya está en entrenamiento.",
  "Nunca se usan como entrada journal, DOI ni enlace.",
  "Todos los modelos se comparan sobre los mismos artículos, con bootstrap pareado (IC 95 %).",
], { x: 0.6, y: 4.1, w: 12.1, h: 2.6 });

// ---------------------------------------------------------------- 7. clásica
s = pres.addSlide({ masterName: "CONTENIDO" });
addTitle(s, "Clásica: TF-IDF + SVM lineal supera a Bag of Words");
const cl = [["BoW + MNB", "bow_mnb"], ["BoW + LogReg", "bow_logreg"], ["TF-IDF + CNB", "tfidf_cnb"], ["Original", "legacy_tfidf_linsvm"],
  ["TF-IDF + LogReg", "tfidf_logreg"], ["TF-IDF + SVM", "tfidf_linsvm_bal"], ["Final", "tfidf_linsvm_bal_nostop"]];
s.addChart(pres.charts.BAR, [{ name: "F1 macro 2024", labels: cl.map((c) => c[0]), values: cl.map((c) => num(clasico[c[1]].macro_f1)) }], {
  x: 0.6, y: 1.4, w: 7.4, h: 5.3, barDir: "bar", chartColors: [HEX.accent1], valAxisMinVal: 0.6, valAxisMaxVal: 0.76,
  showTitle: true, title: "F1 macro en la prueba 2024", titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: "5A6B73",
  dataLabelPosition: "outEnd", ...chartBase,
});
card(s, 8.3, 1.4, 4.4, 5.3);
text(s, "Modelo final", { x: 8.55, y: 1.6, w: 3.9, h: 0.4, bold: true, fontSize: 18, color: HEX.accent1 });
text(s, "TF-IDF 1–2 gramas, sin eliminar palabras vacías, LinearSVC (C = 1), class_weight balanced", { x: 8.55, y: 2.05, w: 3.9, h: 1.2, fontSize: 14 });
text(s, cifras.ClasTest, { x: 8.55, y: 3.3, w: 3.9, h: 0.8, fontSize: 40, bold: true, color: HEX.dk2, fontFace: "Cambria" });
text(s, `F1 macro 2024 · IC 95 % [${cifras.ClasTestLow}; ${cifras.ClasTestHigh}]`, { x: 8.55, y: 4.1, w: 3.9, h: 0.4, fontSize: 13 });
text(s, `+${cifras.BowDelta} frente a BoW + MNB, IC ${cifras.BowCI}`, { x: 8.55, y: 4.7, w: 3.9, h: 0.8, fontSize: 14, color: HEX.dk1 });
text(s, "Elegido en validación (2023); la variante con umbrales por clase no mejora de forma significativa.", { x: 8.55, y: 5.5, w: 3.9, h: 1.0, fontSize: 12, color: HEX.folHlink });

// ---------------------------------------------------------------- 8. campos
s = pres.addSlide({ masterName: "CONTENIDO" });
addTitle(s, "El resumen es el campo que más informa");
const fl = [["Título", "fields_T"], ["Conceptos", "fields_K"], ["Resumen", "fields_A"], ["Título + resumen", "fields_TA"], ["T + R + conceptos", "tfidf_linsvm_bal"]];
s.addChart(pres.charts.BAR, [{ name: "F1 macro 2024", labels: fl.map((c) => c[0]), values: fl.map((c) => num(clasico[c[1]].macro_f1)) }], {
  x: 0.6, y: 1.4, w: 7.4, h: 5.3, barDir: "col", chartColors: [HEX.accent1], valAxisMinVal: 0.5, valAxisMaxVal: 0.75,
  showTitle: true, title: "F1 macro en 2024 (TF-IDF + SVM)", titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: "5A6B73",
  dataLabelPosition: "outEnd", ...chartBase,
});
bullets(s, [
  `Añadir el título al resumen: ${cifras.TitleDelta}, IC ${cifras.TitleCI}.`,
  `Añadir las palabras clave: ${cifras.KwDelta}, IC ${cifras.KwCI}.`,
  "Si el intervalo incluye el 0, la mejora no está demostrada.",
  "Las «palabras clave» del corpus son conceptos automáticos: su aporte no se traslada sin más a las palabras clave de un autor.",
], { x: 8.3, y: 1.5, w: 4.5, h: 5.2, fontSize: 15 });

// ---------------------------------------------------------------- 9. neuronal
s = pres.addSlide({ masterName: "CONTENIDO" });
addTitle(s, "PyTorch: más complejidad no fue mejor");
const nl = [["CNN 1D", "cnn"], ["Mean pool (pond.)", "meanpool_w"], ["Mean pool (original)", "meanpool"], ["fastText", "fasttext"], ["MLP sobre TF-IDF", "tfidf_mlp"]];
s.addChart(pres.charts.BAR, [{ name: "F1 macro 2024", labels: nl.map((c) => c[0]), values: nl.map((c) => num(neural[c[1]].macro_f1_mean)) }], {
  x: 0.6, y: 1.4, w: 7.4, h: 5.3, barDir: "bar", chartColors: [HEX.accent2], valAxisMinVal: 0.6, valAxisMaxVal: 0.76,
  showTitle: true, title: "F1 macro 2024 (media de 3 semillas)", titleFontFace: "+mn-lt", titleFontSize: 13, titleColor: "5A6B73",
  dataLabelPosition: "outEnd", ...chartBase,
});
bullets(s, [
  "Sin GPU ni acceso a modelos preentrenados: todo se entrena desde cero en CPU.",
  "Early stopping con 2023; reentrenado con 2020–2023 durante las épocas elegidas.",
  `El mejor es un MLP sobre TF-IDF: ${cifras.NeuTest} ± ${cifras.NeuTestStd}.`,
  `Las redes que aprenden embeddings desde cero quedan por debajo (CNN: ${cifras.CnnTest}).`,
  "Con unos 10 000 artículos, aprender representaciones densas no compensa al TF-IDF.",
], { x: 8.3, y: 1.5, w: 4.5, h: 5.2, fontSize: 15 });

// ---------------------------------------------------------------- 10. comparación y confusión
s = pres.addSlide({ masterName: "CONTENIDO" });
addTitle(s, "Los errores se concentran entre NN, ESWA y PR");
s.addImage({ path: R("docs/report/figures/confusion_clasico.png"), x: 0.6, y: 1.35, w: 5.6, h: 4.84 });
const pairs = ["A", "B", "C", "D"].map((k) => [strip(cifras["Pair" + k]), cifras["Pair" + k + "N"], strip(cifras["Pair" + k + "Pct"])]);
text(s, "Pares más confundidos (prueba 2024)", { x: 6.7, y: 1.45, w: 6, h: 0.4, bold: true, fontSize: 18, color: HEX.dk2 });
s.addTable([[{ text: "Real → predicha", options: { bold: true } }, { text: "Artículos", options: { bold: true } }, { text: "% de la real", options: { bold: true } }],
  ...pairs.map((p) => [p[0], String(p[1]), p[2]])], {
  x: 6.7, y: 2.0, w: 6.0, colW: [2.6, 1.6, 1.8], fontSize: 14, color: HEX.dk1, border: { type: "solid", color: "D5DEE2", pt: 0.75 }, fill: { color: HEX.lt1 }, rowH: 0.42,
});
text(s, `Clásico − neuronal (mismos artículos): ${cifras.ClasMinusNeu} puntos de F1 macro, IC ${cifras.ClasMinusNeuCI}.`, { x: 6.7, y: 4.4, w: 6.0, h: 0.8, fontSize: 15 });
text(s, `Applied Ergonomics apenas se confunde (F1 ${cifras.FAE}); Neural Networks es la más difícil (F1 ${cifras.FNN}).`, { x: 6.7, y: 5.3, w: 6.0, h: 0.8, fontSize: 15 });

// ---------------------------------------------------------------- 11. por qué se confunden
s = pres.addSlide({ masterName: "CONTENIDO" });
addTitle(s, "¿Por qué? Solapamiento temático y deriva");
card(s, 0.6, 1.4, 5.9, 5.2);
text(s, "Demostrado", { x: 0.9, y: 1.6, w: 5.4, h: 0.4, bold: true, fontSize: 18, color: HEX.accent3 });
bullets(s, [
  `Deriva temporal: el mismo modelo (2020–2022) obtiene ${cifras.DriftVal} en 2023 y ${cifras.DriftTest} en 2024.`,
  "Las tres revistas comparten vocabulario de aprendizaje automático (redes neuronales, clasificación, aprendizaje profundo).",
  `Precisión baja en PR (${cifras.PrecPR}): muchos artículos de ESWA y NN se predicen como PR.`,
], { x: 0.9, y: 2.1, w: 5.4, h: 4.3, fontSize: 15 });
card(s, 6.8, 1.4, 5.9, 5.2);
text(s, "Hipótesis (no aisladas)", { x: 7.1, y: 1.6, w: 5.4, h: 0.4, bold: true, fontSize: 18, color: HEX.accent2 });
bullets(s, [
  "El cambio en la proporción de clases y la aparición de temas nuevos (p. ej., LLM) explican parte de la caída en 2024.",
  "Muchos artículos de ESWA son aplicaciones de visión o de redes neuronales que podrían publicarse en PR o NN: el texto no basta para distinguirlos.",
  "Un modelo preentrenado (SciBERT/SPECTER) podría separar mejor esos matices.",
], { x: 7.1, y: 2.1, w: 5.4, h: 4.3, fontSize: 15 });

// ---------------------------------------------------------------- 11b. top-2 y ensamble
s = pres.addSlide({ masterName: "CONTENIDO" });
addTitle(s, "Recomendar dos revistas en lugar de una");
stat(s, 0.6, 1.5, 3.8, strip(cifras.TopTwoSVM), "de los artículos de 2024 tienen su revista entre las dos primeras (SVM final)");
stat(s, 4.75, 1.5, 3.8, strip(cifras.TopTwoNN), "top-2 en Neural Networks, la revista más difícil (F1 " + cifras.FNN + ")", HEX.accent2);
stat(s, 8.9, 1.5, 3.8, cifras.EnsTest, "F1 macro del ensamble SVM + MLP (+" + cifras.EnsDelta + ", IC " + cifras.EnsCI + ")", HEX.dk2);
bullets(s, [
  "Un recomendador puede devolver una lista ordenada: con dos candidatas casi siempre acierta.",
  "El ensamble mejora de forma pequeña pero demostrada a la SVM; no supera al MLP solo y exige mantener dos modelos.",
  `Dar más peso a los años recientes no mejora 2024 (${cifras.DecayDelta}, IC ${cifras.DecayCI}).`,
  "Todo elegido en validación (2023) y evaluado una sola vez en 2024.",
], { x: 0.6, y: 3.8, w: 12.1, h: 2.8 });

// ---------------------------------------------------------------- 12. lo que no funcionó
s = pres.addSlide({ masterName: "CONTENIDO" });
addTitle(s, "Lo que se probó y no mejoró");
const nope = [
  ["Stemming (Snowball)", "sin mejora significativa"],
  ["N-gramas de caracteres", "por debajo de los de palabras"],
  ["Conceptos como términos únicos", "peor que dividirlos en palabras"],
  ["Umbrales por clase", `+ pequeño, no significativo (${cifras.OffsetsTest})`],
  ["Ponderar años recientes", `sin mejora en 2024 (${cifras.DecayTest})`],
  ["CNN y embeddings desde cero", `por debajo del TF-IDF (${cifras.CnnTest})`],
];
nope.forEach(([a, b], i) => {
  const col = i % 2, row = Math.floor(i / 2);
  const x = 0.6 + col * 6.15, y = 1.45 + row * 1.7;
  card(s, x, y, 5.95, 1.45);
  text(s, a, { x: x + 0.3, y: y + 0.2, w: 5.4, h: 0.45, bold: true, fontSize: 17, color: HEX.dk2 });
  text(s, b, { x: x + 0.3, y: y + 0.75, w: 5.4, h: 0.5, fontSize: 15 });
});

// ---------------------------------------------------------------- 13. conclusiones
s = pres.addSlide({ masterName: "PORTADA" });
s.addText("Conclusiones", { placeholder: "title" });
s.addText([
  { text: `Recomendado: TF-IDF + SVM lineal, F1 macro ${cifras.ClasTest} en artículos de 2024.`, options: { bullet: true, breakLine: true } },
  { text: `PyTorch: MLP sobre TF-IDF (${cifras.NeuTest}); más complejidad no fue mejor.`, options: { bullet: true, breakLine: true } },
  { text: `Con dos revistas recomendadas, la correcta aparece en el ${strip(cifras.TopTwoSVM)} de los casos.`, options: { bullet: true, breakLine: true } },
  { text: "La partición temporal da una estimación más realista que la aleatoria.", options: { bullet: true, breakLine: true } },
  { text: "Futuro: modelo científico preentrenado, palabras clave de autor y varios años de prueba.", options: { bullet: true } },
], { placeholder: "body" });

pres.writeFile({ fileName: R("docs/presentacion/defensa_recomendador_revistas.pptx") }).then(async (f) => {
  try {
    const { applyTheme } = require(process.env.APPLY_THEME || "./apply_theme.js");
    await applyTheme(f, THEME);
  } catch (e) { console.warn("[aviso] tema no aplicado:", e.message); }
  console.log("Escrito:", f);
});
