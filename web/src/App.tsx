import { Fragment, memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ChangeEvent, FormEvent, KeyboardEvent as ReactKeyboardEvent, ReactNode } from "react";
import { CircleMarker, GeoJSON, ImageOverlay, MapContainer, Pane, Polygon, Polyline, TileLayer, ZoomControl, useMap, useMapEvents } from "react-leaflet";
import * as L from "leaflet";
import type { LatLngBoundsExpression } from "leaflet";
import { Activity, ArrowDown, ArrowUp, Bell, ChevronDown, Cloud, Copy, Database, Eye, EyeOff, FileImage, FolderPlus, GripVertical, Info, KeyRound, Layers3, LogOut, Map as MapIcon, MousePointer2, Pencil, Plus, RefreshCw, Ruler, Search, Trash2, Upload, UserRound, X } from "lucide-react";
import { API_BASE, ApiError, cancelGeeJob, cancelJob, cancelPrediction, cancelTraining, completeGeeDriveAuthorization, createGeeDataset, createGeeDriveExport, createModelEvaluation, createPrediction, createProject, createTesseraDataset, createTesseraPreparation, createTraining, createUser, deleteDataset, deleteExperiment, deleteImportedModel, deleteLayers, deleteModelEvaluation, deletePrediction, disconnectGeeDrive, downloadDataset, getExperiment, getGeeDriveStatus, getGeeStatus, getJob, getPrediction, inspectGeeAsset, layerUrl, listAlgorithms, listDatasets, listExperiments, listGeeJobs, listImportedModels, listLayers, listModelEvaluations, listPredictions, listProjects, listTesseraPreparations, listUsers, login, logout, register, renameDataset, renameLayer, startGeeDriveAuthorization, testGeeConnection, updateUser, uploadDataset, uploadGeeCredentials, uploadLayer, uploadModelArtifact, uploadMosaic, type Algorithm, type ClassificationMode, type Dataset, type Experiment, type GeeAsset, type GeeCredentialMode, type GeeDriveStatus, type GeeFeatureContract, type GeeStatus, type Job, type Layer, type ModelArtifact, type Prediction, type Project, type TesseraDatasetFeatureContract, type User } from "./api";
import GeeOAuthClientSettings from "./GeeOAuthClientSettings";
import { buildNotificationFeed } from "./notifications";

type AuthState = { token: string; user: User } | null;
type AoiVertex = [latitude: number, longitude: number];
type MapTool = "measure" | "select" | null;
type SelectedMapFeature = { layer: Layer; feature: unknown };
type ResourceDeleteTarget = { kind: "dataset"; dataset: Dataset } | { kind: "experiment"; experiment: Experiment } | { kind: "imported_model"; model: ModelArtifact };

type ReportPoint = { x: number; y: number };

function sameJobSnapshot(previous: Job | null | undefined, next: Job | null | undefined): boolean {
  if (previous === next) return true;
  if (!previous || !next) return false;
  return previous.id === next.id
    && previous.status === next.status
    && previous.progress === next.progress
    && previous.updated_at === next.updated_at
    && previous.error_code === next.error_code
    && previous.error_message === next.error_message
    && previous.parameters.stage === next.parameters.stage;
}

function sameExperimentSnapshot(previous: Experiment, next: Experiment): boolean {
  return previous.id === next.id
    && previous.status === next.status
    && previous.updated_at === next.updated_at
    && previous.model_artifact_id === next.model_artifact_id;
}

function samePredictionSnapshot(previous: Prediction, next: Prediction): boolean {
  return previous.id === next.id
    && previous.status === next.status
    && previous.updated_at === next.updated_at
    && previous.job_id === next.job_id
    && previous.probability_layer_id === next.probability_layer_id
    && previous.binary_layer_id === next.binary_layer_id
    && previous.class_layer_id === next.class_layer_id
    && previous.vector_layer_id === next.vector_layer_id
    && previous.summary.classification_mode === next.summary.classification_mode
    && JSON.stringify(previous.summary.class_legend ?? previous.summary.class_labels) === JSON.stringify(next.summary.class_legend ?? next.summary.class_labels)
    && previous.summary.positive_pixels === next.summary.positive_pixels
    && previous.summary.polygon_count === next.summary.polygon_count
    && previous.summary.coverage_percent === next.summary.coverage_percent;
}

function recordValue(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Record<string, unknown> : {};
}

function modelMetricPercent(value: unknown): string | null {
  if (value === null || value === undefined || value === "") return null;
  const numeric = Number(value);
  return Number.isFinite(numeric) ? `${(numeric * 100).toLocaleString("es-CL", { maximumFractionDigits: 1 })}%` : null;
}

function predictionExperimentLabel(experiment: Experiment, algorithmName: string, dataset?: Dataset): string {
  const report = recordValue(experiment.metrics.report);
  const multiclass = experiment.parameters.classification_mode === "multiclass" || report.classification_mode === "multiclass";
  const f1 = multiclass
    ? modelMetricPercent(report.f1_macro ?? experiment.metrics.f1_macro ?? report.f1_score)
    : modelMetricPercent(experiment.metrics.f1_score ?? report.f1_score ?? experiment.metrics.f1);
  const accuracy = modelMetricPercent(experiment.metrics.accuracy ?? report.accuracy);
  const featureContract = String(experiment.parameters.feature_contract || dataset?.schema.feature_contract || "").toLowerCase();
  const profile = featureContract.includes("tessera") ? "TESSERA" : featureContract.includes("sentinel") ? "Sentinel" : null;
  const featureCount = Number(dataset?.schema.feature_count);
  return [
    algorithmName,
    multiclass ? "Multiclase" : "Binario",
    f1 ? `F1${multiclass ? " macro" : ""} ${f1}` : "F1 s/d",
    accuracy ? `Acc ${accuracy}` : null,
    dataset?.name || `Dataset ${experiment.dataset_id}`,
    profile && Number.isFinite(featureCount) && featureCount > 0 ? `${profile} · ${featureCount} vars.` : profile,
    experiment.id.slice(0, 8),
  ].filter(Boolean).join(" · ");
}

function importedPredictionModelLabel(model: ModelArtifact, algorithmName: string): string {
  const report = recordValue(model.reported_metrics.report);
  const supplied = Object.keys(recordValue(model.reported_metrics.metrics)).length
    ? recordValue(model.reported_metrics.metrics)
    : model.reported_metrics;
  const multiclass = model.classification_mode === "multiclass" || report.classification_mode === "multiclass";
  const f1 = multiclass
    ? modelMetricPercent(report.f1_macro ?? supplied.f1_macro ?? supplied.f1_score)
    : modelMetricPercent(supplied.f1_score ?? supplied.f1 ?? report.f1_score);
  const accuracy = modelMetricPercent(supplied.accuracy ?? report.accuracy);
  const profile = model.feature_contract.toLowerCase().includes("tessera") ? "TESSERA" : model.feature_contract.toLowerCase().includes("sentinel") ? "Sentinel" : null;
  return [
    model.display_name,
    algorithmName,
    multiclass ? "Multiclase" : "Binario",
    f1 ? `F1${multiclass ? " macro" : ""} informado ${f1}` : "F1 no informado",
    accuracy ? `Acc informada ${accuracy}` : null,
    `${model.feature_names.length} vars.`,
    profile,
    model.id.slice(0, 8),
  ].filter(Boolean).join(" · ");
}

const DEFAULT_FEATURE_CONTRACT: GeeFeatureContract = "cerezo_sentinel2_50_v1";
type DatasetFeatureContract = GeeFeatureContract | TesseraDatasetFeatureContract;

function isTesseraDatasetFeatureContract(contract: DatasetFeatureContract): contract is TesseraDatasetFeatureContract {
  return contract === "cerezo_tessera_v1_1_dclimate_2024_128_v1"
    || contract === "cerezo_s2s1_tessera_v1_1_dclimate_2024_188_v1";
}

function FeatureContractSelect({ value, onChange }: { value: GeeFeatureContract; onChange: (value: GeeFeatureContract) => void }) {
  return <label className="gee-label">Perfil de imágenes<select value={value} onChange={(event) => onChange(event.target.value as GeeFeatureContract)}>
    <option value="cerezo_sentinel2_50_v1">Sentinel-2 · 50 variables</option>
    <option value="cerezo_sentinel2_sentinel1_60_v1">Sentinel-2 + Sentinel-1 · 60 variables (experimental)</option>
  </select><small>Usa el mismo perfil para el dataset y la imagen de predicción.{value === "cerezo_sentinel2_sentinel1_60_v1" ? " Perfil experimental: comprueba los resultados con referencias independientes; la equivalencia de píxeles entre CSV y TIFF aún no está validada." : ""}</small></label>;
}

function DatasetFeatureContractSelect({ value, onChange }: { value: DatasetFeatureContract; onChange: (value: DatasetFeatureContract) => void }) {
  const isTessera = isTesseraDatasetFeatureContract(value);
  return <label className="gee-label">Perfil de imágenes<select value={value} onChange={(event) => onChange(event.target.value as DatasetFeatureContract)}>
    <option value="cerezo_sentinel2_50_v1">Sentinel-2 · 50 variables</option>
    <option value="cerezo_sentinel2_sentinel1_60_v1">Sentinel-2 + Sentinel-1 · 60 variables (experimental)</option>
    <option value="cerezo_tessera_v1_1_dclimate_2024_128_v1">TESSERA v1.1/dClimate · 128 embeddings (2024)</option>
    <option value="cerezo_s2s1_tessera_v1_1_dclimate_2024_188_v1">Sentinel-2 + Sentinel-1 + TESSERA · 188 variables (2024)</option>
  </select><small>{isTessera ? "TESSERA v1.1/dClimate usa embeddings anuales de 2024; el perfil combinado conserva 60 variables Sentinel y añade 128 embeddings." : <>Usa el mismo perfil para el dataset y la imagen de predicción.{value === "cerezo_sentinel2_sentinel1_60_v1" ? " Perfil experimental: comprueba los resultados con referencias independientes; la equivalencia de píxeles entre CSV y TIFF aún no está validada." : ""}</>}</small></label>;
}

function MulticlassReport({ metrics }: { metrics: Record<string, unknown> }) {
  const nested = recordValue(metrics.report);
  const report = nested.classification_mode === "multiclass" ? nested : metrics;
  const perClass = report.per_class;
  if (report.classification_mode !== "multiclass" || !perClass || typeof perClass !== "object") {
    return <p className="model-report-note">El servidor aún no entregó un informe multiclase compatible.</p>;
  }
  const entries = Array.isArray(perClass) ? perClass.map((item, index) => [String(index), recordValue(item)] as const) : Object.entries(recordValue(perClass)).map(([key, value]) => [key, recordValue(value)] as const);
  if (!entries.length) return <p className="model-report-note">El informe no contiene resultados por clase.</p>;
  const metric = (value: unknown) => typeof value === "number" && Number.isFinite(value) ? (value * 100).toFixed(1) + "%" : "—";
  const matrix = Array.isArray(report.confusion_matrix) ? report.confusion_matrix : [];
  return <div className="model-report"><p className="model-report-note">Evaluación interna por parcelas; no sustituye referencias independientes. F1 macro: {metric(report.f1_macro)}.</p><div className="model-report-slices"><strong>Resultados por clase</strong>{entries.map(([key, item]) => <div key={key}><strong>{String(item.label ?? item.class_name ?? key)}</strong><span>Soporte: {typeof item.support === "number" ? item.support.toLocaleString("es-CL") : "—"} · Precisión: {metric(item.precision)} · Recall: {metric(item.recall)} · F1: {metric(item.f1 ?? item.f1_score)}</span></div>)}</div>{matrix.length > 0 && <details><summary>Matriz de confusión</summary><p className="model-report-note">Filas: clase real; columnas: clase predicha, en el orden de la lista anterior.</p><div className="multiclass-matrix"><table><tbody>{matrix.map((row, index) => <tr key={index}><th scope="row">{String(entries[index]?.[1].label ?? index)}</th>{Array.isArray(row) && row.map((cell, column) => <td key={column}>{String(cell)}</td>)}</tr>)}</tbody></table></div></details>}</div>;
}

function ReportLineChart({ title, series }: { title: string; series: { label: string; points: ReportPoint[]; color: string }[] }) {
  const width = 250;
  const height = 92;
  const paths = series.map(({ points }) => points.map((point, index) => {
    const x = 8 + Math.max(0, Math.min(1, point.x)) * (width - 16);
    const y = height - 8 - Math.max(0, Math.min(1, point.y)) * (height - 16);
    return `${index === 0 ? "M" : "L"}${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" "));
  return <figure className="model-report-chart"><figcaption>{title}</figcaption><svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={title}>
    <path d={`M8 8V${height - 8}H${width - 8}`} className="chart-axis" />
    {[0, 0.5, 1].map((value) => <line key={value} x1={8} x2={width - 8} y1={height - 8 - value * (height - 16)} y2={height - 8 - value * (height - 16)} className="chart-grid" />)}
    {paths.map((path, index) => path && <path key={index} d={path} fill="none" stroke={series[index].color} strokeWidth="2" />)}
  </svg><div className="model-report-legend">{series.map((line) => <span key={line.label}><i style={{ background: line.color }} />{line.label}</span>)}</div></figure>;
}

function ModelReport({ metrics }: { metrics: Record<string, unknown> }) {
  const report = recordValue(metrics.report);
  const validation = recordValue(report.validation);
  const threshold = recordValue(report.threshold);
  const fixed = recordValue(threshold.fixed_050);
  const adjusted = recordValue(threshold.adjusted);
  const charts = recordValue(report.charts);
  const roc = recordValue(charts.roc);
  const pr = recordValue(charts.precision_recall);
  const thresholds = Array.isArray(charts.thresholds) ? charts.thresholds.map(recordValue) : [];
  const toPoints = (value: unknown): ReportPoint[] => Array.isArray(value) ? value.map(recordValue).filter((point) => Number.isFinite(Number(point.x)) && Number.isFinite(Number(point.y))).map((point) => ({ x: Number(point.x), y: Number(point.y) })) : [];
  // Version 1 reports stored the precision and recall axes in reverse order.
  const prPoints = toPoints(pr.points).map((point) => report.schema_version === 1 ? { x: point.y, y: point.x } : point);
  const thresholdPoints = (key: string) => thresholds.map((point) => ({ x: Number(point.threshold), y: Number(point[key]) })).filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y));
  const features = Array.isArray(report.top_features) ? report.top_features.map(recordValue) : [];
  const sourceLabels = Array.isArray(report.source_label_slices) ? report.source_label_slices.map(recordValue) : [];
  const largestImportance = Math.max(0, ...features.map((feature) => Number(feature.importance) || 0));
  const validationDesign = validation.group_column === "polygon_id" ? "Parcelas separadas" : "Filas aleatorias";
  const percent = (value: unknown) => value !== null && value !== undefined && value !== "" && Number.isFinite(Number(value)) ? `${(Number(value) * 100).toFixed(1)}%` : "—";
  if (!Object.keys(report).length) {
    const supplied = Object.keys(recordValue(metrics.metrics)).length ? recordValue(metrics.metrics) : metrics;
    const known = [
      ["Accuracy", "accuracy"], ["Precisión", "precision"], ["Recall", "recall"],
      ["F1", "f1_score"], ["ROC-AUC", "roc_auc"], ["PR-AUC", "pr_auc"],
      ["AP", "average_precision"], ["Especificidad", "specificity"],
    ] as const;
    const suppliedMetrics = known.flatMap(([label, key]) => {
      const value = supplied[key] ?? (key === "f1_score" ? supplied.f1 : key === "pr_auc" ? supplied.average_precision : undefined);
      return value !== null && value !== undefined && value !== "" && Number.isFinite(Number(value)) ? [{ label, value: Number(value) }] : [];
    });
    return suppliedMetrics.length
      ? <div className="model-report"><p className="model-report-warning">Métricas adjuntas al paquete; su procedencia y cálculo no han sido verificados por GeoCrop.</p><div className="model-report-summary">{suppliedMetrics.map((item) => <span key={item.label}>{item.label}<strong>{percent(item.value)}</strong></span>)}</div></div>
      : <p className="model-report-note">Este modelo no incluye un informe con métricas en el formato que GeoCrop puede representar.</p>;
  }
  return <div className="model-report">
    <p className="model-report-warning">{String(validation.warning || "Las métricas del split aleatorio son una evaluación interna; no equivalen a validación en terreno.")}</p>
    <p className="model-report-note">Las curvas describen las muestras reservadas de esta ejecución. Elegir reiteradamente modelos o umbrales con ellas puede volver optimista la evaluación; confirma el resultado en una zona independiente.</p>
    <div className="model-report-summary"><span>Validación <strong>{validationDesign}</strong></span>{Boolean(validation.group_column) && <span>Parcelas test <strong>{Number(validation.test_groups || 0).toLocaleString()}</strong></span>}<span>Train <strong>{Number(validation.train_samples || 0).toLocaleString()}</strong></span><span>Test <strong>{Number(validation.test_samples || 0).toLocaleString()}</strong></span><span>F1 ajustado <strong>{percent(adjusted.f1)}</strong></span><span>PR-AUC <strong>{percent(adjusted.pr_auc)}</strong></span><span>ROC-AUC <strong>{percent(adjusted.roc_auc)}</strong></span><span>Brier <strong>{recordValue(report.probability_quality).brier_score !== null && recordValue(report.probability_quality).brier_score !== undefined && Number.isFinite(Number(recordValue(report.probability_quality).brier_score)) ? Number(recordValue(report.probability_quality).brier_score).toFixed(3) : "—"}</strong></span></div>
    <div className="model-report-charts">
      <ReportLineChart title={`ROC · AUC ${percent(roc.auc)}`} series={[{ label: "Modelo", points: toPoints(roc.points), color: "#42d5a0" }, { label: "Referencia", points: [{ x: 0, y: 0 }, { x: 1, y: 1 }], color: "#77848b" }]} />
      <ReportLineChart title={`Precisión-recall · AP ${percent(pr.average_precision)}`} series={[{ label: "Modelo", points: prPoints, color: "#8ab4ff" }]} />
      <ReportLineChart title="Métricas por umbral" series={[{ label: "F1", points: thresholdPoints("f1"), color: "#42d5a0" }, { label: "Precisión", points: thresholdPoints("precision"), color: "#8ab4ff" }, { label: "Recall", points: thresholdPoints("recall"), color: "#f6bd60" }]} />
    </div>
    <div className="model-report-thresholds"><strong>Comparación de umbral</strong><span>0,50: F1 {percent(fixed.f1)} · Precisión {percent(fixed.precision)} · Recall {percent(fixed.recall)}</span><span>Ajustado ({percent(threshold.value)}): F1 {percent(adjusted.f1)} · Precisión {percent(adjusted.precision)} · Recall {percent(adjusted.recall)}</span></div>
    {sourceLabels.length > 0 && <div className="model-report-slices"><strong>Resultado por etiqueta de origen</strong><span>Sobre las muestras reservadas; el porcentaje indica detecciones de la clase positiva dentro de cada etiqueta. La muestra no representa necesariamente la distribución del territorio.</span>{sourceLabels.map((slice, index) => <div key={`${String(slice.label)}-${index}`}><strong>{String(slice.label)}</strong><span>{Number(slice.samples).toLocaleString()} muestras{slice.positive_recall !== null && slice.positive_recall !== undefined ? ` · Recall ${percent(slice.positive_recall)}` : ""}{slice.false_positive_rate !== null && slice.false_positive_rate !== undefined ? ` · Falsos positivos ${percent(slice.false_positive_rate)}` : ""}</span></div>)}</div>}
    {features.length > 0 && <div className="model-report-features"><strong>Variables con mayor importancia</strong>{features.slice(0, 8).map((feature) => <div key={String(feature.feature)}><span>{String(feature.feature)}</span><i><b style={{ width: `${largestImportance ? Math.max(1, Number(feature.importance) / largestImportance * 100) : 0}%` }} /></i></div>)}</div>}
  </div>;
}

function SpatialEvaluationReport({ job }: { job: Job }) {
  const report = recordValue(job.parameters.report);
  const metrics = recordValue(report.metrics);
  const curves = recordValue(report.curves);
  const pixels = recordValue(report.pixels);
  const confusion = recordValue(report.confusion);
  const labels = recordValue(report.labels);
  const labelledFeatures = recordValue(report.labelled_features);
  const percent = (value: unknown) => value !== null && value !== undefined && value !== "" && Number.isFinite(Number(value)) ? `${(Number(value) * 100).toFixed(1)}%` : "—";
  const rocPoints = Array.isArray(curves.roc) ? curves.roc.map(recordValue) : [];
  const prPoints = Array.isArray(curves.precision_recall) ? curves.precision_recall.map(recordValue) : [];
  if (job.status === "queued" || job.status === "running") {
    const progress = Math.round(Math.max(0, Math.min(1, job.progress)) * 100);
    return <div className="evaluation-job-progress"><div className="training-progress-label"><span>{String(job.parameters.stage || "Evaluando píxeles etiquetados")}</span><strong>{progress}%</strong></div><div className="training-progress-track" role="progressbar" aria-label="Avance de validación espacial" aria-valuemin={0} aria-valuemax={100} aria-valuenow={progress}><span style={{ width: `${progress}%` }} /></div></div>;
  }
  if (job.status === "failed") return <p className="model-report-note error-note">{job.error_message || "La evaluación espacial falló."}</p>;
  if (report.status !== "evaluable") return <p className="model-report-warning">{String(report.message || "No hay suficiente cobertura etiquetada para calcular métricas confiables.")}</p>;
  return <div className="model-report spatial-report">
    <p className="model-report-warning">Evaluación espacial con etiquetas del campo “{String(labels.field || "")}”: positivo “{String(labels.positive || "")}”; negativo “{String(labels.negative || "")}”. Se usaron {Number(labelledFeatures.positive || 0).toLocaleString()} polígonos positivos y {Number(labelledFeatures.negative || 0).toLocaleString()} negativos. Las áreas sin etiqueta y los NoData se excluyen; las curvas se aproximan con un histograma.</p>
    <div className="model-report-summary"><span>Píxeles evaluados <strong>{Number(pixels.evaluated || 0).toLocaleString()}</strong></span><span>F1 <strong>{percent(metrics.f1)}</strong></span><span>Precisión <strong>{percent(metrics.precision)}</strong></span><span>Recall <strong>{percent(metrics.recall)}</strong></span><span>Especificidad <strong>{percent(metrics.specificity)}</strong></span><span>Exactitud balanceada <strong>{percent(metrics.balanced_accuracy)}</strong></span><span>ROC-AUC <strong>{percent(curves.roc_auc)}</strong></span><span>AP <strong>{percent(curves.average_precision)}</strong></span></div>
    <div className="model-report-charts"><ReportLineChart title={`ROC · AUC ${percent(curves.roc_auc)}`} series={[{ label: "Modelo", points: rocPoints.map((point) => ({ x: Number(point.x), y: Number(point.y) })).filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y)), color: "#42d5a0" }, { label: "Referencia", points: [{ x: 0, y: 0 }, { x: 1, y: 1 }], color: "#77848b" }]} /><ReportLineChart title={`Precisión-recall · AP ${percent(curves.average_precision)}`} series={[{ label: "Modelo", points: prPoints.map((point) => ({ x: Number(point.x), y: Number(point.y) })).filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y)), color: "#8ab4ff" }]} /></div>
    <p className="model-report-note">Matriz de confusión al umbral {Number(report.threshold).toFixed(2)}: TP {Number(confusion.tp || 0).toLocaleString()} · FP {Number(confusion.fp || 0).toLocaleString()} · FN {Number(confusion.fn || 0).toLocaleString()} · TN {Number(confusion.tn || 0).toLocaleString()}. Etiquetas de referencia: {String(recordValue(report.labels).positive)} / {String(recordValue(report.labels).negative)}.</p>
  </div>;
}

function notificationStorageKey(userId: number, kind: "read" | "dismissed"): string {
  return `geocrop_notifications_${kind}_v1_${userId}`;
}

function loadNotificationKeys(userId: number, kind: "read" | "dismissed"): string[] {
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(notificationStorageKey(userId, kind)) || "[]");
    return Array.isArray(parsed) ? parsed.filter((value): value is string => typeof value === "string").slice(-300) : [];
  } catch {
    return [];
  }
}

function timeSinceUpdate(updatedAt: string): string {
  const elapsedSeconds = Math.max(0, Math.floor((Date.now() - Date.parse(updatedAt)) / 1000));
  if (!Number.isFinite(elapsedSeconds)) return "";
  if (elapsedSeconds < 60) return `hace ${elapsedSeconds} s`;
  const minutes = Math.floor(elapsedSeconds / 60);
  if (minutes < 60) return `hace ${minutes} min`;
  return `hace ${Math.floor(minutes / 60)} h`;
}

function isGeeAoiLayer(layer: Layer): boolean {
  return layer.layer_type === "vector" && /^gee-aoi-[\w-]+\.geojson$/i.test(layer.source_filename);
}

function aoiSegmentsIntersect(a: AoiVertex, b: AoiVertex, c: AoiVertex, d: AoiVertex): boolean {
  const turn = (first: AoiVertex, second: AoiVertex, third: AoiVertex) =>
    (second[1] - first[1]) * (third[0] - first[0]) - (second[0] - first[0]) * (third[1] - first[1]);
  const side = (value: number) => value > 1e-12 ? 1 : value < -1e-12 ? -1 : 0;
  const onSegment = (first: AoiVertex, point: AoiVertex, second: AoiVertex) =>
    point[0] >= Math.min(first[0], second[0]) - 1e-12 && point[0] <= Math.max(first[0], second[0]) + 1e-12
    && point[1] >= Math.min(first[1], second[1]) - 1e-12 && point[1] <= Math.max(first[1], second[1]) + 1e-12;
  const abc = side(turn(a, b, c));
  const abd = side(turn(a, b, d));
  const cda = side(turn(c, d, a));
  const cdb = side(turn(c, d, b));
  return (abc !== 0 && abd !== 0 && abc !== abd && cda !== 0 && cdb !== 0 && cda !== cdb)
    || (abc === 0 && onSegment(a, c, b))
    || (abd === 0 && onSegment(a, d, b))
    || (cda === 0 && onSegment(c, a, d))
    || (cdb === 0 && onSegment(c, b, d));
}

function validateAoi(vertices: AoiVertex[]): string | null {
  if (vertices.length < 3) return "Añade al menos 3 vértices para cerrar el polígono.";
  if (vertices.some(([lat, lng]) => !Number.isFinite(lat) || !Number.isFinite(lng) || Math.abs(lat) > 90 || Math.abs(lng) > 180)) {
    return "Los vértices deben tener coordenadas WGS84 válidas (latitud ±90°, longitud ±180°).";
  }
  if (new Set(vertices.map(([lat, lng]) => `${lat},${lng}`)).size < 3) return "El polígono necesita 3 vértices diferentes.";
  for (let first = 0; first < vertices.length; first++) {
    for (let second = first + 1; second < vertices.length; second++) {
      if (second === first + 1 || (first === 0 && second === vertices.length - 1)) continue;
      if (aoiSegmentsIntersect(vertices[first], vertices[(first + 1) % vertices.length], vertices[second], vertices[(second + 1) % vertices.length])) {
        return "El AOI se cruza consigo mismo. Deshaz vértices o borra el trazado y dibuja un polígono sin cruces.";
      }
    }
  }
  const twiceArea = vertices.reduce((sum, [lat, lng], index) => {
    const [nextLat, nextLng] = vertices[(index + 1) % vertices.length];
    return sum + lng * nextLat - nextLng * lat;
  }, 0);
  return Math.abs(twiceArea) < 1e-12 ? "Los vértices deben encerrar una superficie." : null;
}

function AoiDrawingEvents({ active, onVertex }: { active: boolean; onVertex: (vertex: AoiVertex) => void }) {
  const map = useMapEvents({ click: (event) => { if (active) onVertex([event.latlng.lat, event.latlng.lng]); } });
  useEffect(() => {
    map.getContainer().classList.toggle("aoi-drawing-active", active);
    return () => map.getContainer().classList.remove("aoi-drawing-active");
  }, [active, map]);
  return null;
}

function MapToolEvents({ active, onMeasurePoint }: { active: boolean; onMeasurePoint: (point: AoiVertex) => void }) {
  const map = useMapEvents({ click: (event) => { if (active) onMeasurePoint([event.latlng.lat, event.latlng.lng]); } });
  useEffect(() => {
    map.getContainer().classList.toggle("map-tool-measure-active", active);
    return () => map.getContainer().classList.remove("map-tool-measure-active");
  }, [active, map]);
  return null;
}

function measureLineMeters(points: AoiVertex[]): number {
  const earthRadiusMeters = 6_371_008.8;
  const radians = (degrees: number) => degrees * Math.PI / 180;
  return points.slice(1).reduce((total, [lat2, lon2], index) => {
    const [lat1, lon1] = points[index];
    const deltaLat = radians(lat2 - lat1);
    const deltaLon = radians(lon2 - lon1);
    const a = Math.sin(deltaLat / 2) ** 2 + Math.cos(radians(lat1)) * Math.cos(radians(lat2)) * Math.sin(deltaLon / 2) ** 2;
    return total + 2 * earthRadiusMeters * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
  }, 0);
}

function geeJobTitle(job: Job): string {
  if (job.job_type === "gee_dataset_download") return "Creación de dataset CSV";
  if (job.job_type === "tessera_dataset_generation") return "Creación de dataset de embeddings TESSERA";
  if (job.job_type === "gee_stack_drive_export") return job.parameters.feature_contract === "cerezo_sentinel2_sentinel1_60_v1" ? "Stack de 60 bandas a Drive" : job.parameters.feature_contract === DEFAULT_FEATURE_CONTRACT ? "Stack de 50 bandas a Drive" : "Stack de imágenes a Drive";
  return "Descarga histórica de stack Sentinel-2";
}

function geeJobStatusLabel(status: string, monitoringStatus?: unknown, errorMessage = ""): string {
  if (status === "running" && monitoringStatus === "authorization_required") return "Reconectar Google";
  if (status === "running" && monitoringStatus === "unavailable") return "Sin acceso a GEE";
  if (status === "running" && monitoringStatus === "unknown") return "Verificando";
  if (status === "queued") return "En cola";
  if (status === "cancelling") return "Cancelando…";
  if (status === "cancelled") return "Cancelada";
  if (status === "running") return "En proceso";
  if (status === "succeeded") return "Completada";
  if (status === "failed" && /cancel(?:led|ed)/i.test(errorMessage)) return "Cancelada";
  if (status === "failed") return "Error";
  return status;
}

function predictionStatusLabel(status: string): string {
  if (status === "queued") return "En cola";
  if (status === "cancelling") return "Cancelando…";
  if (status === "cancelled") return "Cancelada";
  if (status === "running") return "Procesando";
  if (status === "succeeded") return "Completada";
  if (status === "failed") return "Fallida";
  return status;
}

function isTiledGeeExport(layerName: string): boolean {
  return /-\d{10}-\d{10}$/.test(layerName.replace(/\.tif$/i, ""));
}

function mosaicTileCount(layer: Layer): number | null {
  const count = Number(layer.metadata.mosaic_tile_count);
  return Number.isInteger(count) && count > 0 ? count : null;
}

function isIsolatedGeeTile(layer: Layer): boolean {
  return layer.layer_type === "raster" && mosaicTileCount(layer) === null
    && (isTiledGeeExport(layer.name) || isTiledGeeExport(layer.source_filename));
}

function geeJobStage(job: Job): string {
  const stage = job.parameters.stage;
  if (typeof stage === "string" && stage.trim()) return stage;
  if (job.status === "queued") return "Esperando para comenzar";
  if (job.status === "succeeded") return "Operación completada";
  if (job.status === "failed") return job.error_message || "No se pudo completar la operación";
  return "Procesando en Earth Engine";
}

function GeeJobStatusPanel({ job, recentJobs, onCancel, cancelBusyId }: { job: Job | null; recentJobs: Job[]; onCancel: (job: Job) => void; cancelBusyId: string | null }) {
  const activeJob = job && ["queued", "running", "cancelling"].includes(job.status) ? job : null;
  const history = recentJobs.filter((item) => item.id !== job?.id && item.id !== activeJob?.id).slice(0, 5);
  const exportOutputLabel = activeJob?.parameters.export_mode === "single_file"
    ? "Intentando un GeoTIFF único"
    : "Salida automática: GEE decide si crea uno o varias teselas";
  if (!activeJob && !history.length) return null;
  return <>
    {activeJob && <div className={`gee-job-status ${activeJob.status}`} role="status" aria-live="polite" aria-busy="true">
      <div className="gee-job-heading"><strong>{geeJobTitle(activeJob)}</strong><span>{geeJobStatusLabel(activeJob.status, activeJob.parameters.monitoring_status, activeJob.error_message || "")}</span></div>
      <p>{geeJobStage(activeJob)}</p>
      <div className={`gee-progress-track ${activeJob.status}`} aria-hidden="true"><span /></div>
      {activeJob.job_type === "gee_stack_drive_export" && <small>Destino: {String(activeJob.parameters.drive_folder_name || "EarthEngine")} · Prefijo: {String(activeJob.parameters.file_name_prefix || "se asignará al iniciar")} · {exportOutputLabel}{activeJob.parameters.gee_task_id ? ` · Tarea GEE ${String(activeJob.parameters.gee_task_id)}` : ""}</small>}
      <small>Actualizado {new Date(activeJob.updated_at).toLocaleTimeString("es-CL", { hour: "2-digit", minute: "2-digit" })}</small>
      <button type="button" className="gee-cancel-button" onClick={() => onCancel(activeJob)} disabled={activeJob.status === "cancelling" || cancelBusyId === activeJob.id} aria-label={`Cancelar ${geeJobTitle(activeJob)}`}>
        <X size={12} />{activeJob.status === "cancelling" || cancelBusyId === activeJob.id ? "Cancelando…" : "Cancelar operación"}
      </button>
    </div>}
    {history.length > 0 && <details className="gee-job-history"><summary>Operaciones recientes</summary><div>{history.map((item) => <div key={item.id}><span>{geeJobTitle(item)} · {String(item.parameters.reference_year || "")}</span><small>{geeJobStatusLabel(item.status, item.parameters.monitoring_status, item.error_message || "")}</small></div>)}</div></details>}
  </>;
}

function FitBounds({ bounds, revision }: { bounds: LatLngBoundsExpression | null; revision: number }) {
  const map = useMap();
  useEffect(() => {
    if (bounds) map.fitBounds(bounds, { padding: [30, 30], maxZoom: 17 });
    else if (revision > 0) map.setView([-33.45, -70.65], 5);
  }, [bounds, map, revision]);
  return null;
}

function ViewportObserver({ onChange }: { onChange: (bounds: string) => void }) {
  const map = useMap();
  useEffect(() => {
    const update = () => {
      const bounds = map.getBounds();
      // Leaflet wraps longitudes when the map crosses the date line. A global
      // longitude interval keeps the response complete; large views ask to zoom.
      const wrapped = bounds.getWest() < -180 || bounds.getEast() > 180;
      const values = [wrapped ? -180 : bounds.getWest(), Math.max(-90, bounds.getSouth()), wrapped ? 180 : bounds.getEast(), Math.min(90, bounds.getNorth())];
      if (values[0] < values[2] && values[1] < values[3]) onChange(values.map((value) => value.toFixed(6)).join(","));
    };
    map.on("moveend", update);
    update();
    return () => { map.off("moveend", update); };
  }, [map, onChange]);
  return null;
}

function getLayerExtent(layer: Layer): [number, number, number, number] | null {
  const bounds = layer.metadata.bounds;
  if (!Array.isArray(bounds) || bounds.length !== 4) return null;
  const [west, south, east, north] = bounds.map(Number);
  if (![west, south, east, north].every(Number.isFinite)) return null;
  if (west < -180 || east > 180 || south < -90 || north > 90 || west > east || south > north) return null;
  return [west, south, east, north];
}

function getLayerBounds(layer: Layer): LatLngBoundsExpression | null {
  const extent = getLayerExtent(layer);
  if (!extent) return null;
  const [west, south, east, north] = extent;
  return [[south, west], [north, east]];
}

function isPredictionVector(layer: Layer) {
  return layer.layer_type === "vector" && (Boolean(layer.metadata.prediction_id) || String(layer.metadata.kind || "") === "polygons");
}

function isLargePredictionVector(layer: Layer) {
  const count = Number(layer.metadata.feature_count ?? layer.metadata.polygon_count ?? 0);
  return isPredictionVector(layer) && (count >= 50000 || layer.size_bytes >= 25 * 1024 * 1024);
}

function isViewportVector(layer: Layer) {
  const count = Number(layer.metadata.feature_count ?? layer.metadata.polygon_count ?? 0);
  // Keep medium layers as real vectors across every zoom. The viewport/raster
  // overview path is reserved for collections that are expensive to render whole.
  return layer.layer_type === "vector" && (count >= 12_000 || layer.size_bytes >= 8 * 1024 * 1024);
}

function usesVectorOverview(layer: Layer) {
  const count = Number(layer.metadata.feature_count ?? layer.metadata.polygon_count ?? 0);
  return layer.layer_type === "vector" && (count >= 3_000 || layer.size_bytes >= 4 * 1024 * 1024);
}

function defaultVectorColor(layer: Layer) {
  return isPredictionVector(layer) ? "#ffb000" : "#35d09a";
}

function multiclassLabels(layer: Layer): string[] {
  const classes = layer.metadata.classes;
  return (layer.metadata.classification_mode === "multiclass" || layer.metadata.kind === "classes") && Array.isArray(classes) && classes.every((label) => typeof label === "string") ? classes : [];
}

function classColor(id: number): string {
  return `hsl(${(id * 137.508 + 150) % 360} 72% 55%)`;
}

function classColorHex(id: number): string {
  const hue = ((id * 137.508 + 150) % 360) / 60;
  const saturation = 0.72;
  const lightness = 0.55;
  const chroma = (1 - Math.abs(2 * lightness - 1)) * saturation;
  const secondary = chroma * (1 - Math.abs((hue % 2) - 1));
  const channels = hue < 1 ? [chroma, secondary, 0]
    : hue < 2 ? [secondary, chroma, 0]
      : hue < 3 ? [0, chroma, secondary]
        : hue < 4 ? [0, secondary, chroma]
          : hue < 5 ? [secondary, 0, chroma]
            : [chroma, 0, secondary];
  const offset = lightness - chroma / 2;
  return `#${channels.map((channel) => Math.round((channel + offset) * 255).toString(16).padStart(2, "0")).join("")}`;
}

function isMulticlassPrediction(prediction: Prediction, layers: Layer[], experiments: Experiment[], models: ModelArtifact[]): boolean {
  return prediction.summary.classification_mode === "multiclass"
    || layers.some((layer) => (layer.id === prediction.vector_layer_id || layer.id === prediction.class_layer_id || layer.metadata.prediction_id === prediction.id) && (layer.metadata.classification_mode === "multiclass" || layer.metadata.kind === "classes"))
    || experiments.some((experiment) => experiment.model_artifact_id === prediction.model_artifact_id && experiment.parameters.classification_mode === "multiclass")
    || models.some((model) => model.id === prediction.model_artifact_id && model.classification_mode === "multiclass");
}

function CollapsiblePanelSection({ title, icon, headerEnd, initiallyCollapsed = false, sectionClassName = "", children }: {
  title: string;
  icon?: ReactNode;
  headerEnd?: ReactNode;
  initiallyCollapsed?: boolean;
  sectionClassName?: string;
  children: ReactNode;
}) {
  const [collapsed, setCollapsed] = useState(initiallyCollapsed);
  return <section className={`panel-section collapsible-panel-section ${sectionClassName} ${collapsed ? "collapsed" : ""}`}>
    <div className="section-title"><button type="button" className="section-toggle" aria-expanded={!collapsed} onClick={() => setCollapsed((value) => !value)}><span>{title}{icon}</span><ChevronDown size={14} aria-hidden="true" /></button>{headerEnd}</div>
    {children}
  </section>;
}

function layerPaneName(layerId: number) {
  return `geocrop-layer-${layerId}`;
}

function renderPaneAssignments(layers: Layer[]) {
  const assignments = new Map<number, { name: string; zIndex: number }>();
  layers.forEach((layer, index) => {
    // React Leaflet creates a Pane on mount, so every layer needs a unique
    // pane name even when adjacent vector layers share the same z-order band.
    assignments.set(layer.id, { name: layerPaneName(layer.id), zIndex: 450 + 2 * (layers.length - index) });
  });
  return assignments;
}

const LayerPaneStack = memo(function LayerPaneStack({ layers }: { layers: Layer[] }) {
  const map = useMap();
  const panes = useMemo(() => renderPaneAssignments(layers), [layers]);
  useEffect(() => {
    const applied = new Set<string>();
    panes.forEach(({ name, zIndex }) => {
      if (applied.has(name)) return;
      applied.add(name);
      const pane = map.getPane(name);
      if (pane) pane.style.zIndex = String(zIndex);
    });
  }, [panes, map]);
  return null;
});

type FeatureCategory = { token: string; label: string; count: number };
type FeatureField = { name: string; categories: FeatureCategory[]; distinctCount: number; filterable: boolean };
type FeatureAnalysis = { featureCount: number; fields: FeatureField[]; propertyNames: string[] };
type VectorLayerView = { labelField: string; filterValues: string[] | null; revision: number };

const MAX_FILTER_CATEGORIES = 100;
const LABEL_FIELD_PRIORITY = /species|specie|especie|clase|class|cultivo|crop|label|etiqueta|variedad|cultivar|nombre|name|tipo|category|categoria/i;

function featureValueToken(value: unknown): string | null {
  if (typeof value === "string") return `string:${value}`;
  if (typeof value === "number" && Number.isFinite(value)) return `number:${value}`;
  if (typeof value === "boolean") return `boolean:${value}`;
  return null;
}

function displayFeatureValue(value: unknown): string {
  if (typeof value === "string") return value.trim() ? value : "(vacío)";
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return "Sin etiqueta";
}

function analyzeFeatureProperties(data: unknown, metadataProperties?: unknown): FeatureAnalysis {
  const rawFeatures = recordValue(data).features;
  const features = Array.isArray(rawFeatures) ? rawFeatures : [];
  const propertyNames = new Set<string>();
  if (Array.isArray(metadataProperties)) {
    metadataProperties.forEach((field) => { if (typeof field === "string" && field) propertyNames.add(field); });
  }
  const categoryCounts = new Map<string, Map<string, FeatureCategory>>();
  const overflowFields = new Set<string>();

  for (const rawFeature of features) {
    const properties = recordValue(recordValue(rawFeature).properties);
    for (const [field, value] of Object.entries(properties)) {
      propertyNames.add(field);
      const token = featureValueToken(value);
      if (token === null || overflowFields.has(field)) continue;
      let values = categoryCounts.get(field);
      if (!values) { values = new Map(); categoryCounts.set(field, values); }
      const category = values.get(token);
      if (category) category.count += 1;
      else if (values.size < MAX_FILTER_CATEGORIES) values.set(token, { token, label: displayFeatureValue(value), count: 1 });
      else { values.clear(); overflowFields.add(field); }
    }
  }

  const fields = [...propertyNames].map((name) => {
    const categories = [...(categoryCounts.get(name)?.values() || [])].sort((left, right) => left.label.localeCompare(right.label, "es", { sensitivity: "base" }));
    const distinctCount = overflowFields.has(name) ? MAX_FILTER_CATEGORIES + 1 : categories.length;
    return { name, categories, distinctCount, filterable: !overflowFields.has(name) && categories.length >= 2 };
  });
  return { featureCount: features.length, fields, propertyNames: [...propertyNames] };
}

function defaultFeatureLabelField(analysis: FeatureAnalysis): string {
  const preferred = analysis.fields.find((field) => LABEL_FIELD_PRIORITY.test(field.name) && field.distinctCount > 0);
  return preferred?.name || analysis.fields.find((field) => field.filterable)?.name || analysis.propertyNames[0] || "";
}

function completeMulticlassFields(analysis: FeatureAnalysis, layer: Layer): FeatureAnalysis {
  const classes = multiclassLabels(layer);
  if (!classes.length) return analysis;
  const fields = analysis.fields.map((field) => {
    const isClassId = field.name.toLocaleLowerCase("es") === "class_id";
    const isClassLabel = field.name.toLocaleLowerCase("es") === "class_label";
    if (!isClassId && !isClassLabel) return field;
    const observed = new Map(field.categories.map((category) => [category.token, category]));
    const categories = classes.map((label, id) => {
      const value = isClassId ? id : label;
      const token = featureValueToken(value);
      const existing = token === null ? undefined : observed.get(token);
      return {
        token: token || `class:${id}`,
        label: isClassId ? `${id} · ${label}` : label,
        count: existing?.count || 0,
      };
    });
    return { ...field, categories, distinctCount: classes.length, filterable: categories.length >= 2 && categories.length <= MAX_FILTER_CATEGORIES };
  });
  return { ...analysis, fields };
}

function filteredFeatureData(data: unknown, field: string, filterValues: string[] | null): unknown {
  if (!field || filterValues === null) return data;
  const collection = recordValue(data);
  if (!Array.isArray(collection.features)) return data;
  const allowed = new Set(filterValues);
  return { ...collection, features: collection.features.filter((feature) => allowed.has(featureValueToken(recordValue(recordValue(feature).properties)[field]) || "")) };
}

function featureTooltipContent(field: string, properties: Record<string, unknown>): HTMLElement {
  const container = document.createElement("div");
  container.className = "geocrop-feature-tooltip";
  const label = document.createElement("strong");
  label.textContent = field || "Etiqueta";
  const value = document.createElement("span");
  value.textContent = displayFeatureValue(properties[field]);
  container.append(label, value);
  return container;
}

function featurePopupContent(properties: Record<string, unknown>): HTMLElement {
  const container = document.createElement("div");
  container.className = "geocrop-feature-popup";
  const heading = document.createElement("strong");
  heading.textContent = "Atributos de la parcela";
  container.append(heading);
  const rows = Object.entries(properties).filter(([, value]) => featureValueToken(value) !== null);
  if (!rows.length) {
    const empty = document.createElement("p");
    empty.textContent = "Esta geometría no tiene atributos disponibles.";
    container.append(empty);
    return container;
  }
  const list = document.createElement("dl");
  for (const [field, value] of rows) {
    const name = document.createElement("dt");
    name.textContent = field;
    const content = document.createElement("dd");
    content.textContent = displayFeatureValue(value);
    list.append(name, content);
  }
  container.append(list);
  return container;
}

const MapLayerRenderer = memo(function MapLayerRenderer({ layer, paneName, paneZIndex, color, data, previewUrl, inspectFeatures, selectionEnabled, onFeatureSelect, featureView, dataRevision, highResolutionEnabled, authToken, previewBands, onRasterTileError, onOverviewStatus }: {
  layer: Layer;
  paneName: string;
  paneZIndex: number;
  color: string;
  data: unknown;
  previewUrl?: string;
  inspectFeatures: boolean;
  selectionEnabled: boolean;
  onFeatureSelect: (layer: Layer, feature: unknown) => void;
  featureView?: VectorLayerView;
  dataRevision?: string;
  highResolutionEnabled: boolean;
  authToken: string;
  previewBands: number[];
  onRasterTileError: () => void;
  onOverviewStatus: (layerId: number, message: string) => void;
}) {
  const [overviewReady, setOverviewReady] = useState(false);
  const analysis = useMemo(() => inspectFeatures
    ? analyzeFeatureProperties(data, layer.metadata.properties)
    : { featureCount: 0, fields: [], propertyNames: [] }, [inspectFeatures, data, layer.metadata.properties]);
  const defaultLabelField = defaultFeatureLabelField(analysis);
  const labelField = featureView?.labelField || defaultLabelField;
  const filterValues = featureView?.filterValues ?? null;
  const renderedData = useMemo(() => filteredFeatureData(data, labelField, filterValues), [data, labelField, filterValues]);
  if (layer.layer_type === "vector") {
    const predictionVector = isPredictionVector(layer);
    const classes = multiclassLabels(layer);
    const bounds = getLayerBounds(layer);
    const baseStyle = {
      color: predictionVector ? "#111820" : color,
      weight: predictionVector ? 1.35 : 2,
      opacity: predictionVector ? 0.95 : 1,
      fillColor: color,
      fillOpacity: usesVectorOverview(layer) && overviewReady ? 0 : layer.opacity * (predictionVector ? 0.56 : 0.42),
    };
    return <>
      {usesVectorOverview(layer) && <Pane name={`${paneName}-overview`} style={{ zIndex: paneZIndex - 1 }}>
        <AuthenticatedVectorOverviewOverlay
          layerId={layer.id}
          checksum={layer.checksum_sha256}
          token={authToken}
          color={color}
          bounds={bounds}
          paneName={`${paneName}-overview`}
          opacity={layer.opacity}
          field={featureView?.filterValues === null || featureView?.filterValues === undefined ? "" : labelField}
          filterValues={featureView?.filterValues ?? null}
          categoryField={classes.length ? "class_id" : ""}
          categoryColors={classes.map((_, id) => classColorHex(id))}
          onStatus={onOverviewStatus}
          onReady={(ready) => setOverviewReady(ready)}
        />
      </Pane>}
      {Boolean(data) && <Pane name={paneName} style={{ zIndex: paneZIndex }}>
        <GeoJSON
          key={`${layer.id}:${inspectFeatures ? "inspect" : "static"}:${selectionEnabled ? "select" : "no-select"}:${featureView?.revision || 0}:${dataRevision || "full"}`}
          data={renderedData as any}
          interactive={inspectFeatures || selectionEnabled}
          onEachFeature={inspectFeatures || selectionEnabled ? (feature, featureLayer) => {
            const properties = recordValue(feature.properties);
            if (inspectFeatures) {
              featureLayer.bindTooltip(() => featureTooltipContent(labelField, properties), { sticky: true, direction: "top", opacity: 0.96 });
              featureLayer.bindPopup(() => featurePopupContent(properties), { maxWidth: 340 });
            }
            if (selectionEnabled) featureLayer.on("click", (event: any) => {
              event.originalEvent?.stopPropagation?.();
              onFeatureSelect(layer, feature);
            });
          } : undefined}
          style={classes.length ? (feature) => {
            const id = feature?.properties?.class_id;
            return { ...baseStyle, fillColor: typeof id === "number" && Number.isInteger(id) && id >= 0 && id < classes.length ? classColor(id) : "#89928f" };
          } : baseStyle}
        />
      </Pane>}
    </>;
  }

  const bounds = layer.layer_type === "raster" ? getLayerBounds(layer) : null;
  if (layer.layer_type === "raster" && ((previewUrl && bounds) || (highResolutionEnabled && bounds))) {
    return <Pane name={paneName} style={{ zIndex: paneZIndex }}>
      {previewUrl && bounds && <ImageOverlay url={previewUrl} bounds={bounds} opacity={layer.opacity} />}
      {highResolutionEnabled && bounds && <AuthenticatedRasterTileOverlay layerId={layer.id} token={authToken} bands={previewBands} bounds={bounds} paneName={paneName} opacity={layer.opacity} minZoom={rasterHighResolutionMinZoom(layer)} onTileError={onRasterTileError} />}
    </Pane>;
  }
  return null;
});

function layerOrderStorageKey(userId: number, projectId: number) {
  return `geocrop_layer_order_v1:${userId}:${projectId}`;
}

function layerColorStorageKey(userId: number, projectId: number) {
  return `geocrop_layer_colors_v1:${userId}:${projectId}`;
}

function layerVisibilityStorageKey(userId: number, projectId: number) {
  return `geocrop_layer_visibility_v1:${userId}:${projectId}`;
}

function readLayerVisibility(userId: number, projectId: number, layers: Layer[]): number[] {
  try {
    const saved = JSON.parse(localStorage.getItem(layerVisibilityStorageKey(userId, projectId)) || "null");
    if (!saved || !Array.isArray(saved.known) || !Array.isArray(saved.active)) throw new Error("Sin preferencias");
    const known = new Set(saved.known.filter((id: unknown) => Number.isInteger(id)));
    const active = new Set(saved.active.filter((id: unknown) => Number.isInteger(id)));
    return layers.filter((layer) => known.has(layer.id) ? active.has(layer.id) : layer.visible).map((layer) => layer.id);
  } catch {
    return layers.filter((layer) => layer.visible).map((layer) => layer.id);
  }
}

function readLayerColors(userId: number, projectId: number): Record<number, string> {
  try {
    const stored = JSON.parse(localStorage.getItem(layerColorStorageKey(userId, projectId)) || "{}");
    if (!stored || typeof stored !== "object" || Array.isArray(stored)) return {};
    return Object.fromEntries(Object.entries(stored).filter(([id, color]) => /^\d+$/.test(id) && typeof color === "string" && /^#[\da-f]{6}$/i.test(color))) as Record<number, string>;
  } catch {
    return {};
  }
}

function saveLayerColor(userId: number, projectId: number, layerId: number, color: string) {
  if (!/^#[\da-f]{6}$/i.test(color)) return;
  try {
    const key = layerColorStorageKey(userId, projectId);
    const existing = readLayerColors(userId, projectId);
    localStorage.setItem(key, JSON.stringify({ ...existing, [layerId]: color }));
  } catch {
    // Color is a display preference; storage may be unavailable in private browsing.
  }
}

function readLayerOrder(userId: number, projectId: number, layers: Layer[]) {
  const availableIds = new Set(layers.map((layer) => layer.id));
  try {
    const saved = JSON.parse(localStorage.getItem(layerOrderStorageKey(userId, projectId)) || "[]");
    const savedIds = Array.isArray(saved)
      ? saved.filter((id): id is number => Number.isInteger(id) && availableIds.has(id))
      : [];
    const savedSet = new Set(savedIds);
    // Newly added layers appear above the existing stack, matching the API's
    // newest-first ordering until the user chooses a different order.
    const newIds = layers.map((layer) => layer.id).filter((id) => !savedSet.has(id));
    return [...newIds, ...savedIds];
  } catch {
    return layers.map((layer) => layer.id);
  }
}

function LoginScreen({ onAuth }: { onAuth: (state: AuthState) => void }) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [showPassword, setShowPassword] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setError("");
    setBusy(true);
    try {
      const response = mode === "login"
        ? await login({ email, password })
        : await register({ email, password, display_name: displayName });
      localStorage.setItem("geocrop_session", JSON.stringify({ token: response.access_token, user: response.user }));
      onAuth({ token: response.access_token, user: response.user });
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "No se pudo iniciar la sesión");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="auth-shell">
      <section className="auth-visual" aria-label="GeoCrop Studio">
        <img src="/assets/portada-login2.png" alt="Paisaje agrícola visto desde arriba" />
        <div className="auth-visual-copy"><span className="auth-visual-kicker">GEOCROP STUDIO</span><strong>Convierte el territorio en decisiones.</strong><span>Explora, entrena y predice con tus datos geoespaciales.</span></div>
      </section>
      <section className="auth-card">
        <div className="brand-mark"><Layers3 size={22} /><span>GEOCROP</span></div>
        <p className="eyebrow">GeoCrop Studio · workspace geoespacial</p>
        <h1>{mode === "login" ? "Vuelve a tu proyecto" : "Crea tu workspace"}</h1>
        <p className="muted">Gestiona datasets, modelos, capas y predicciones en un mismo flujo reproducible.</p>
        <form onSubmit={submit} className="stack-form">
          {mode === "register" && <label>Nombre visible<input value={displayName} onChange={(e) => setDisplayName(e.target.value)} required minLength={2} autoComplete="name" /></label>}
          <label>Email<input value={email} onChange={(e) => setEmail(e.target.value)} type="email" required autoComplete="email" /></label>
          <label>Contraseña<div className="password-field"><input value={password} onChange={(e) => setPassword(e.target.value)} type={showPassword ? "text" : "password"} required minLength={8} autoComplete={mode === "login" ? "current-password" : "new-password"} /><button type="button" className="password-toggle" onClick={() => setShowPassword((current) => !current)} aria-label={showPassword ? "Ocultar contraseña" : "Mostrar contraseña"} title={showPassword ? "Ocultar contraseña" : "Mostrar contraseña"}>{showPassword ? <EyeOff size={17} /> : <Eye size={17} />}</button></div></label>
          {error && <p className="form-error" role="alert">{error}</p>}
          <button className="primary-button" disabled={busy}>{busy ? "Conectando…" : mode === "login" ? "Entrar al workspace" : "Crear cuenta"}</button>
        </form>
        <button className="text-button" onClick={() => { setMode(mode === "login" ? "register" : "login"); setError(""); }}>
          {mode === "login" ? "¿Primera vez? Crear cuenta" : "Ya tengo una cuenta"}
        </button>
      </section>
    </main>
  );
}

function UserAdminDialog({ auth, onClose }: { auth: { token: string; user: User }; onClose: () => void }) {
  const [users, setUsers] = useState<User[]>([]);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState("");
  const [newUser, setNewUser] = useState({ display_name: "", email: "", password: "", role: "usuario" as "admin" | "usuario" });
  async function refresh() { setBusy(true); try { setUsers(await listUsers(auth.token)); } catch (err) { setError(err instanceof ApiError ? err.message : "No se pudieron cargar los usuarios"); } finally { setBusy(false); } }
  useEffect(() => { refresh(); }, []);
  async function toggleRole(user: User) { try { const updated = await updateUser(auth.token, user.id, { role: user.role === "admin" ? "usuario" : "admin" }); setUsers((current) => current.map((item) => item.id === updated.id ? updated : item)); } catch (err) { setError(err instanceof ApiError ? err.message : "No se pudo actualizar el usuario"); } }
  async function toggleActive(user: User) { try { const updated = await updateUser(auth.token, user.id, { is_active: !user.is_active }); setUsers((current) => current.map((item) => item.id === updated.id ? updated : item)); } catch (err) { setError(err instanceof ApiError ? err.message : "No se pudo actualizar el usuario"); } }
  async function submit(event: FormEvent) { event.preventDefault(); setError(""); try { const created = await createUser(auth.token, newUser); setUsers((current) => [created, ...current]); setNewUser({ display_name: "", email: "", password: "", role: "usuario" }); } catch (err) { setError(err instanceof ApiError ? err.message : "No se pudo crear el usuario"); } }
  return <div className="modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}><section className="modal-card user-admin-dialog" role="dialog" aria-modal="true" aria-labelledby="user-admin-title">
    <div className="modal-heading"><div><p className="eyebrow">Administración</p><h2 id="user-admin-title">Usuarios y permisos</h2></div><button type="button" className="icon-button" onClick={onClose} aria-label="Cerrar"><X /></button></div>
    <form className="user-create-form" onSubmit={submit}><input placeholder="Nombre visible" aria-label="Nombre visible" value={newUser.display_name} onChange={(event) => setNewUser({ ...newUser, display_name: event.target.value })} required minLength={2} /><input type="email" placeholder="Correo electrónico" aria-label="Correo electrónico" value={newUser.email} onChange={(event) => setNewUser({ ...newUser, email: event.target.value })} required /><input type="password" placeholder="Clave temporal" aria-label="Clave temporal" value={newUser.password} onChange={(event) => setNewUser({ ...newUser, password: event.target.value })} required minLength={8} /><select aria-label="Rol" value={newUser.role} onChange={(event) => setNewUser({ ...newUser, role: event.target.value as "admin" | "usuario" })}><option value="usuario">Usuario</option><option value="admin">Administrador</option></select><button className="primary-button">Agregar usuario</button></form>
    {error && <p className="form-error" role="alert">{error}</p>}
    {busy ? <p className="muted">Cargando usuarios…</p> : <div className="user-admin-list">{users.map((user) => <div className="user-admin-row" key={user.id}><div><strong>{user.display_name}</strong><small>{user.email}</small></div><span className={`role-badge ${user.role}`}>{user.role === "admin" ? "Administrador" : "Usuario"}</span><button type="button" className="secondary-button compact" onClick={() => toggleRole(user)} disabled={user.id === auth.user.id}>{user.role === "admin" ? "Hacer usuario" : "Dar admin"}</button><button type="button" className="icon-button" onClick={() => toggleActive(user)} disabled={user.id === auth.user.id} title={user.is_active ? "Desactivar usuario" : "Activar usuario"} aria-label={user.is_active ? "Desactivar usuario" : "Activar usuario"}>{user.is_active ? <Eye size={16} /> : <EyeOff size={16} />}</button></div>)}</div>}
  </section></div>;
}

function GeeConnectionHelpDialog({ redirectUri, oauthClientSource, onClose }: { redirectUri: string | null; oauthClientSource: "platform" | "user" | null; onClose: () => void }) {
  const dialogRef = useRef<HTMLElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const [copyFeedback, setCopyFeedback] = useState("");

  useEffect(() => {
    const previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    closeButtonRef.current?.focus();
    return () => previousFocus?.focus();
  }, []);

  async function copyRedirectUri() {
    if (!redirectUri) return;
    try {
      await navigator.clipboard.writeText(redirectUri);
      setCopyFeedback("URL copiada");
    } catch {
      setCopyFeedback("No se pudo copiar; selecciona la URL y cópiala manualmente.");
    }
  }

  function handleKeyDown(event: ReactKeyboardEvent<HTMLElement>) {
    if (event.key === "Escape") {
      event.preventDefault();
      onClose();
      return;
    }
    if (event.key !== "Tab" || !dialogRef.current) return;
    const focusable = Array.from(dialogRef.current.querySelectorAll<HTMLElement>(
      'a[href], button:not([disabled]), [tabindex]:not([tabindex="-1"])',
    )).filter((element) => element.getClientRects().length > 0);
    if (!focusable.length) {
      event.preventDefault();
      dialogRef.current.focus();
      return;
    }
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    if (event.shiftKey && (document.activeElement === first || !dialogRef.current.contains(document.activeElement))) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && (document.activeElement === last || !dialogRef.current.contains(document.activeElement))) {
      event.preventDefault();
      first.focus();
    }
  }

  return <div className="modal-backdrop gee-help-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}>
    <section ref={dialogRef} id="gee-connection-help-dialog" className="modal-card gee-help-dialog" role="dialog" aria-modal="true" aria-labelledby="gee-help-title" aria-describedby="gee-help-description" tabIndex={-1} onKeyDown={handleKeyDown}>
      <div className="modal-heading"><div><p className="eyebrow">Google Earth Engine · ayuda</p><h2 id="gee-help-title">Conectar Google y GEE</h2></div><button ref={closeButtonRef} type="button" className="icon-button" aria-label="Cerrar instrucciones" onClick={onClose}><X size={17} /></button></div>
      <p className="gee-help-intro" id="gee-help-description">La conexión combina un proyecto de Google Cloud para ejecutar Earth Engine con la autorización de una cuenta Google. Son configuraciones distintas y pueden pertenecer a proyectos Cloud diferentes.</p>

      <div className="gee-help-concepts">
        <article><h3>Proyecto de Earth Engine</h3><p>Registra un proyecto Cloud para Earth Engine, habilita su API y escribe aquí su <strong>ID de proyecto</strong>. Google aplica a ese proyecto sus permisos, cuotas y facturación.</p><a href="https://developers.google.com/earth-engine/guides/access" target="_blank" rel="noreferrer">Cómo registrar un proyecto en Earth Engine</a></article>
        <article><h3>Cuenta Google y Drive</h3><p>Al autorizar una cuenta, esa identidad aporta sus permisos sobre Assets y su Drive recibe las exportaciones. El OAuth no aumenta las cuotas del proyecto Cloud.</p></article>
      </div>

      <section className="gee-help-oauth" aria-labelledby="gee-help-oauth-title">
        <h3 id="gee-help-oauth-title">Si usarás tu propio cliente OAuth</h3>
        {oauthClientSource === "platform" && <p>GeoCrop ofrece un cliente OAuth del sistema. Para conectarte puedes usar <strong>Conectar Google y Drive</strong> sin crear ni subir un JSON; los pasos siguientes son para configurar tu propio cliente opcional.</p>}
        {oauthClientSource === "user" && <p>Este usuario/proyecto ya tiene un cliente OAuth propio cargado. Puedes conectar la cuenta directamente; vuelve a subir el JSON solo si reemplazas ese cliente.</p>}
        {!oauthClientSource && <p>No hay un cliente OAuth disponible todavía. Configura uno propio siguiendo estos pasos; si la URL de retorno no aparece, primero debe configurarse en el servidor.</p>}
        <ol>
          <li>En Google Cloud Console abre <strong>Google Auth Platform → Branding y Audience</strong>. Para Gmail personal elige audiencia <strong>External</strong>. Si el estado de publicación es <strong>Testing</strong>, agrega cada cuenta que probará GeoCrop como <strong>test user</strong>.</li>
          <li>En <strong>Clients</strong>, crea un cliente de tipo <strong>Web application</strong>. En “Authorized redirect URIs” registra exactamente esta URL de retorno:</li>
        </ol>
        {redirectUri ? <div className="gee-help-callback"><code>{redirectUri}</code><button type="button" className="secondary-button compact" onClick={copyRedirectUri}><Copy size={13} />Copiar</button></div> : <p className="gee-help-warning">La URL de retorno aún no está configurada para esta instalación. Debe configurarse en el servidor antes de crear el cliente OAuth.</p>}
        {copyFeedback && <small className="gee-help-copy-feedback" role="status">{copyFeedback}</small>}
        <ol start={3}>
          <li>Guarda y descarga el JSON de ese cliente Web. En GeoCrop abre <strong>Configuración de Google OAuth · opcional</strong>, carga el JSON y luego pulsa <strong>Conectar Google y Drive</strong>. No subas aquí una clave JSON de cuenta de servicio.</li>
        </ol>
      </section>

      <aside className="gee-help-publishing" role="note"><strong>¿Hay que hacer pública la app?</strong><p><strong>External</strong> no significa que cualquiera pueda entrar. Para pruebas personales puedes mantener <strong>Testing</strong> y agregar tu Gmail como usuario de prueba; Google puede mostrar una advertencia y las autorizaciones de prueba caducan a los 7 días. Para permitir usuarios generales se requiere publicar la app y, según los permisos solicitados para Drive/Earth Engine, Google puede exigir verificación. No hace falta publicarla para probar tu propia cuenta.</p></aside>

      <div className="gee-help-footer"><p>La audiencia y el estado OAuth se configuran en el proyecto que creó ese cliente. Si cambia la URL de GeoCrop al desplegarlo, registra la URL nueva; con un cliente propio, vuelve a cargar el JSON actualizado y autoriza de nuevo.</p><a href="https://developers.google.com/identity/protocols/oauth2/production-readiness/overview" target="_blank" rel="noreferrer">Guía oficial de Google sobre Testing, publicación y verificación</a></div>
    </section>
  </div>;
}

function EmptyMap({ onUpload, hasProject }: { onUpload: () => void; hasProject: boolean }) {
  return <div className="map-empty"><MapIcon size={34} /><strong>{hasProject ? "Tu mapa está listo" : "Empieza creando un proyecto"}</strong><span>{hasProject ? "Carga un SHP en ZIP, GeoJSON o GeoTIFF para comenzar a explorar." : "El proyecto es el espacio donde se guardan tus capas, datasets y modelos."}</span><button className="secondary-button" onClick={onUpload}><Upload size={16} /> {hasProject ? "Cargar capa" : "Crear proyecto"}</button></div>;
}

function isDerivedPredictionRaster(layer: Layer) {
  return layer.layer_type === "raster" && ["probability", "confidence", "binary", "classes"].includes(String(layer.metadata.kind || ""));
}

function predictionRasterLayersNewestFirst(layers: Layer[]) {
  return layers
    .filter((layer) => layer.layer_type === "raster" && !isDerivedPredictionRaster(layer))
    .sort((left, right) => {
      const leftTime = Date.parse(left.created_at);
      const rightTime = Date.parse(right.created_at);
      return (Number.isFinite(rightTime) ? rightTime : 0) - (Number.isFinite(leftTime) ? leftTime : 0) || right.id - left.id;
    });
}

function predictionRasterOptionLabel(layer: Layer) {
  const createdAt = new Date(layer.created_at);
  const date = Number.isNaN(createdAt.getTime()) ? "fecha desconocida" : createdAt.toLocaleString("es-CL", {
    day: "2-digit", month: "2-digit", year: "numeric", hour: "2-digit", minute: "2-digit",
  });
  return `Carga #${layer.id} · ${layer.name} · ${date}`;
}

function defaultPreviewBandIndexes(layer: Layer): number[] {
  const configured = layer.metadata.preview_band_indexes;
  if (Array.isArray(configured) && configured.length === 3) {
    const indexes = configured.map(Number);
    if (indexes.every((index) => Number.isInteger(index) && index > 0)) return indexes;
  }
  return Number(layer.metadata.count || 0) >= 3 ? [3, 2, 1] : [1];
}

function rasterHighResolutionMinZoom(layer: Layer): number {
  const extent = getLayerExtent(layer);
  const width = Number(layer.metadata.raster_width ?? layer.metadata.width);
  const height = Number(layer.metadata.raster_height ?? layer.metadata.height);
  if (!extent || !Number.isFinite(width) || !Number.isFinite(height) || width <= 0 || height <= 0) return 12;
  const [west, south, east, north] = extent;
  const latitudeRadians = ((south + north) / 2) * Math.PI / 180;
  const latitudeScale = Math.max(Math.cos(latitudeRadians), 0.01);
  const metersPerPixelX = Math.abs(east - west) * 111_319.49 * latitudeScale / width;
  const metersPerPixelY = Math.abs(north - south) * 111_132.92 / height;
  const sourceResolution = Math.max(metersPerPixelX, metersPerPixelY);
  if (!Number.isFinite(sourceResolution) || sourceResolution <= 0) return 12;
  const zoom = Math.ceil(Math.log2((156_543.0339 * latitudeScale) / sourceResolution));
  return Math.max(0, Math.min(20, Number.isFinite(zoom) ? zoom : 12));
}

type RasterTileRequest = { controller: AbortController; objectUrl?: string; settled: boolean };

class AuthenticatedRasterGridLayer extends L.GridLayer {
  private requests = new WeakMap<HTMLElement, RasterTileRequest>();
  private activeRequests = new Set<RasterTileRequest>();

  constructor(private layerId: number, private token: string, private bands: string, options: L.GridLayerOptions) {
    super(options);
    this.on("tileunload", (event) => this.cancelTile(event.tile));
  }

  createTile(coords: L.Coords, done: L.DoneCallback): HTMLElement {
    const tile = document.createElement("img");
    tile.alt = "";
    tile.setAttribute("role", "presentation");
    tile.decoding = "async";
    const request: RasterTileRequest = { controller: new AbortController(), settled: false };
    this.requests.set(tile, request);
    this.activeRequests.add(request);
    const finish = (error: Error | null) => {
      if (request.settled) return;
      request.settled = true;
      this.activeRequests.delete(request);
      done(error || undefined, tile);
    };
    const query = this.bands ? `?bands=${encodeURIComponent(this.bands)}` : "";
    fetch(`${API_BASE}/api/v1/layers/${this.layerId}/tiles/${coords.z}/${coords.x}/${coords.y}.png${query}`, {
      headers: { Authorization: `Bearer ${this.token}` },
      signal: request.controller.signal,
    }).then((response) => {
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return response.blob();
    }).then((blob) => {
      if (request.controller.signal.aborted) return;
      request.objectUrl = URL.createObjectURL(blob);
      tile.onload = () => {
        this.releaseObjectUrl(request);
        finish(null);
      };
      tile.onerror = () => {
        this.releaseObjectUrl(request);
        finish(new Error("No se pudo cargar una tesela raster."));
      };
      tile.src = request.objectUrl;
    }).catch((error: unknown) => {
      if (request.controller.signal.aborted) return;
      finish(error instanceof Error ? error : new Error("No se pudo cargar una tesela raster."));
    });
    return tile;
  }

  onRemove(map: L.Map): this {
    this.activeRequests.forEach((request) => {
      request.controller.abort();
      this.releaseObjectUrl(request);
    });
    this.activeRequests.clear();
    return super.onRemove(map);
  }

  private cancelTile(tile: HTMLElement) {
    const request = this.requests.get(tile);
    if (!request) return;
    request.controller.abort();
    this.releaseObjectUrl(request);
    this.activeRequests.delete(request);
  }

  private releaseObjectUrl(request: RasterTileRequest) {
    if (!request.objectUrl) return;
    URL.revokeObjectURL(request.objectUrl);
    request.objectUrl = undefined;
  }
}

function AuthenticatedRasterTileOverlay({ layerId, token, bands, bounds, paneName, opacity, minZoom, onTileError }: {
  layerId: number;
  token: string;
  bands: number[];
  bounds: LatLngBoundsExpression;
  paneName: string;
  opacity: number;
  minZoom: number;
  onTileError: () => void;
}) {
  const map = useMap();
  const onTileErrorRef = useRef(onTileError);
  useEffect(() => { onTileErrorRef.current = onTileError; }, [onTileError]);
  const bandSelection = (bands.length === 3 ? bands : [bands[0] || 1, bands[0] || 1, bands[0] || 1]).join(",");
  const boundsKey = JSON.stringify(bounds);
  useEffect(() => {
    const tiles = new AuthenticatedRasterGridLayer(layerId, token, bandSelection, {
      pane: paneName,
      bounds: JSON.parse(boundsKey) as LatLngBoundsExpression,
      opacity,
      tileSize: 256,
      updateWhenIdle: true,
      updateWhenZooming: false,
      keepBuffer: 1,
      noWrap: true,
      minZoom,
      maxZoom: 20,
    });
    let reportedError = false;
    const reportError = () => {
      if (reportedError) return;
      reportedError = true;
      onTileErrorRef.current();
    };
    tiles.on("tileerror", reportError);
    tiles.addTo(map);
    return () => { tiles.off("tileerror", reportError); tiles.remove(); };
  }, [map, layerId, token, bandSelection, boundsKey, paneName, opacity, minZoom]);
  return null;
}

function AuthenticatedVectorOverviewOverlay({ layerId, checksum, token, color, bounds, paneName, opacity, field, filterValues, categoryField, categoryColors, onStatus, onReady }: {
  layerId: number;
  checksum: string;
  token: string;
  color: string;
  bounds: LatLngBoundsExpression | null;
  paneName: string;
  opacity: number;
  field: string;
  filterValues: string[] | null;
  categoryField: string;
  categoryColors: string[];
  onStatus: (layerId: number, message: string) => void;
  onReady: (ready: boolean) => void;
}) {
  const map = useMap();
  const onStatusRef = useRef(onStatus);
  useEffect(() => { onStatusRef.current = onStatus; }, [onStatus]);
  const onReadyRef = useRef(onReady);
  useEffect(() => { onReadyRef.current = onReady; }, [onReady]);
  const boundsKey = bounds ? JSON.stringify(bounds) : "";
  const filterKey = filterValues === null ? "all" : JSON.stringify(filterValues);
  const categoryKey = categoryColors.join(",");
  useEffect(() => {
    const controller = new AbortController();
    onReadyRef.current(false);
    let image: L.ImageOverlay | null = null;
    let objectUrl: string | null = null;
    const waitForRetry = () => new Promise<void>((resolve) => {
      const timer = window.setTimeout(resolve, 1_500);
      controller.signal.addEventListener("abort", () => { window.clearTimeout(timer); resolve(); }, { once: true });
    });
    const load = async () => {
      try {
        const query = new URLSearchParams({ color });
        if (categoryField && categoryColors.length) {
          query.set("category_field", categoryField);
          query.set("category_colors", JSON.stringify(Object.fromEntries(categoryColors.map((value, index) => [String(index), value]))));
        }
        if (filterValues !== null) {
          query.set("field", field);
          query.set("filter_values", JSON.stringify(filterValues));
        }
        let response: Response;
        for (;;) {
          response = await fetch(`${API_BASE}/api/v1/layers/${layerId}/overview.png?${query}`, {
            headers: { Authorization: `Bearer ${token}` },
            signal: controller.signal,
          });
          if (response.status !== 202) break;
          const info = await response.json();
          if (controller.signal.aborted) return;
          onStatusRef.current(layerId, typeof info.message === "string" ? info.message : "Preparando la cobertura completa de la capa…");
          await waitForRetry();
          if (controller.signal.aborted) return;
        }
        if (!response.ok) {
          let message = "No se pudo preparar la vista general completa.";
          try { const payload = await response.json(); if (typeof payload.detail === "string") message = payload.detail; } catch { /* keep a safe fallback */ }
          throw new Error(message);
        }
        const headerBounds = response.headers.get("X-GeoCrop-Bounds")?.split(",").map(Number);
        const imageBounds = headerBounds?.length === 4 && headerBounds.every(Number.isFinite)
          ? [[headerBounds[1], headerBounds[0]], [headerBounds[3], headerBounds[2]]] as LatLngBoundsExpression
          : boundsKey ? JSON.parse(boundsKey) as LatLngBoundsExpression : null;
        if (!imageBounds) throw new Error("El servidor no devolvió la extensión espacial de la capa.");
        const blob = await response.blob();
        if (controller.signal.aborted) return;
        objectUrl = URL.createObjectURL(blob);
        image = L.imageOverlay(objectUrl, imageBounds, { pane: paneName, opacity, interactive: false });
        image.once("error", () => {
          onReadyRef.current(false);
          if (!controller.signal.aborted) onStatusRef.current(layerId, "No se pudo dibujar la cobertura general de la capa.");
        });
        image.once("load", () => onReadyRef.current(true));
        image.addTo(map);
        onStatusRef.current(layerId, filterValues === null
          ? categoryColors.length
            ? `Cobertura completa de la capa · ${categoryColors.length} clases en color; el detalle vectorial se actualiza con el zoom.`
            : "Cobertura completa de la capa; el detalle vectorial se actualiza con el zoom."
          : categoryColors.length
            ? `Cobertura completa de la capa filtrada · ${categoryColors.length} clases en color.`
            : "Cobertura completa de la capa para el filtro aplicado.");
      } catch (error) {
        if (!controller.signal.aborted) onStatusRef.current(layerId, error instanceof Error ? error.message : "No se pudo preparar la vista general completa.");
      }
    };
    void load();
    return () => {
      controller.abort();
      image?.remove();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [map, layerId, checksum, token, color, boundsKey, paneName, opacity, field, filterKey, categoryField, categoryKey]);
  return null;
}

function MapLayerPanel({ layers, activeLayerIds, selectedLayerId, selectedForRemovalIds, selectionMode, project, uploadBusy, removingLayerId, onUpload, onCreateProject, onSelect, onToggle, onRemove, onMove, onMoveTo, onToggleSelectionMode, onToggleSelected, onSelectVisible, onClearSelection, onRemoveSelected }: {
  layers: Layer[];
  activeLayerIds: number[];
  selectedLayerId: number | null;
  selectedForRemovalIds: number[];
  selectionMode: boolean;
  project: Project | null;
  uploadBusy: boolean;
  removingLayerId: number | null;
  onUpload: () => void;
  onCreateProject: () => void;
  onSelect: (layer: Layer) => void;
  onToggle: (layer: Layer) => void;
  onRemove: (layer: Layer) => void;
  onMove: (layerId: number, direction: -1 | 1, visibleLayerIds: number[]) => void;
  onMoveTo: (layerId: number, targetId: number, position: "before" | "after") => void;
  onToggleSelectionMode: () => void;
  onToggleSelected: (layer: Layer) => void;
  onSelectVisible: (layerIds: number[]) => void;
  onClearSelection: () => void;
  onRemoveSelected: () => void;
}) {
  const [query, setQuery] = useState("");
  const [draggedLayerId, setDraggedLayerId] = useState<number | null>(null);
  const [dropTarget, setDropTarget] = useState<{ layerId: number; position: "before" | "after" } | null>(null);
  const visibleLayers = layers.filter((layer) => layer.name.toLowerCase().includes(query.trim().toLowerCase()));
  const visibleIds = visibleLayers.map((layer) => layer.id);
  const allVisibleSelected = visibleIds.length > 0 && visibleIds.every((id) => selectedForRemovalIds.includes(id));

  return (
    <section className="map-panel map-layer-panel" aria-label="Gestor de capas del mapa">
      <div className="map-panel-heading">
        <div className="map-panel-title"><Layers3 size={18} /><div><strong>Capas del mapa</strong><small>Control de visibilidad</small></div></div>
        <div className="map-layer-heading-actions">
          {project && layers.length > 0 && <button type="button" className={selectionMode ? "layer-selection-mode-button active" : "layer-selection-mode-button"} onClick={onToggleSelectionMode}>{selectionMode ? "Cancelar" : "Seleccionar"}</button>}
          <span className="layer-count">{activeLayerIds.length} activas</span>
        </div>
      </div>
      <div className="map-layer-actions">
        <label className="layer-search"><Search size={14} /><input aria-label="Buscar capa" value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Buscar capas" /></label>
        <button type="button" className="map-upload-button" onClick={onUpload} disabled={!project || uploadBusy} title={project ? "Cargar shapefile ZIP, GeoJSON o GeoTIFF" : "Crea un proyecto para cargar capas"}><Upload size={15} />{uploadBusy ? "Cargando…" : "Cargar"}</button>
      </div>
      <div className="map-base-row"><span>Mapa base</span><strong>OpenStreetMap</strong></div>
      {selectionMode && visibleLayers.length > 0 && <div className="map-selection-toolbar"><button type="button" onClick={() => onSelectVisible(visibleIds)}>{allVisibleSelected ? "Quitar visibles" : "Seleccionar visibles"}</button><button type="button" onClick={onClearSelection}>Limpiar selección</button></div>}
      {!project ? <div className="map-layer-empty"><FolderPlus size={20} /><strong>Sin proyecto activo</strong><span>Crea un proyecto para añadir capas geoespaciales.</span><button type="button" onClick={onCreateProject}>Nuevo proyecto</button></div>
        : !layers.length ? <div className="map-layer-empty"><Layers3 size={20} /><strong>El mapa está listo</strong><span>Carga un SHP en ZIP, GeoJSON o GeoTIFF para empezar.</span></div>
          : !visibleLayers.length ? <p className="map-layer-no-results">No hay capas que coincidan con “{query}”.</p>
            : <div className="map-layer-list">{visibleLayers.map((layer, index) => {
              const isVisible = activeLayerIds.includes(layer.id);
              const kind = String(layer.metadata.kind || "");
              const layerKind = layer.layer_type === "vector" ? "vector" : kind === "probability" ? "probability" : kind === "binary" ? "binary" : "raster";
              const isMarkedForRemoval = selectedForRemovalIds.includes(layer.id);
              const isDropTarget = dropTarget?.layerId === layer.id && draggedLayerId !== layer.id;
              return <div className={"map-layer-row" + (selectedLayerId === layer.id ? " selected" : "") + (isMarkedForRemoval ? " marked-for-removal" : "") + (draggedLayerId === layer.id ? " dragging" : "") + (isDropTarget ? ` drop-${dropTarget!.position}` : "")} key={layer.id}
                onDragOver={(event) => {
                  if (draggedLayerId === null || draggedLayerId === layer.id || selectionMode) return;
                  event.preventDefault();
                  const bounds = event.currentTarget.getBoundingClientRect();
                  setDropTarget({ layerId: layer.id, position: event.clientY < bounds.top + bounds.height / 2 ? "before" : "after" });
                }}
                onDrop={(event) => {
                  event.preventDefault();
                  if (draggedLayerId !== null && dropTarget?.layerId === layer.id && draggedLayerId !== layer.id) onMoveTo(draggedLayerId, layer.id, dropTarget.position);
                  setDraggedLayerId(null);
                  setDropTarget(null);
                }}
                onDragLeave={(event) => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDropTarget(null); }}
              >
                {!selectionMode && <button type="button" className="layer-drag-handle" draggable aria-label={`Arrastrar capa ${layer.name}`} title="Arrastra para cambiar el orden" onDragStart={(event) => {
                  setDraggedLayerId(layer.id);
                  event.dataTransfer.effectAllowed = "move";
                  event.dataTransfer.setData("text/plain", String(layer.id));
                }} onDragEnd={() => { setDraggedLayerId(null); setDropTarget(null); }}><GripVertical size={15} /></button>}
                {selectionMode && <input type="checkbox" className="layer-select-checkbox" checked={isMarkedForRemoval} onChange={() => onToggleSelected(layer)} aria-label={"Seleccionar para eliminar " + layer.name} />}
                <button type="button" className={`layer-visibility ${isVisible ? "visible" : ""}`} onClick={() => onToggle(layer)} aria-label={`${isVisible ? "Ocultar" : "Mostrar"} ${layer.name}`} aria-pressed={isVisible}>{isVisible ? <Eye size={16} /> : <EyeOff size={16} />}</button>
                <button type="button" className="map-layer-select" onClick={() => selectionMode ? onToggleSelected(layer) : onSelect(layer)} aria-current={!selectionMode && selectedLayerId === layer.id ? "true" : undefined}>
                  <span className={`layer-swatch ${layerKind}`}><FileImage size={15} /></span>
                  <span className="map-layer-name"><strong title={layer.name}>{layer.name}</strong><small>{isGeeAoiLayer(layer) ? "AOI GEE · solo Drive" : layer.layer_type === "vector" ? "Vector · GeoJSON" : isDerivedPredictionRaster(layer) ? (kind === "probability" ? "Probabilidad" : kind === "confidence" ? "Confianza máxima" : kind === "classes" ? "Clases" : "Máscara de predicción") : "Raster · GeoTIFF"}</small></span>
                </button>
                {!selectionMode && <div className="layer-order-controls" aria-label={`Orden de dibujo de ${layer.name}`}>
                  <button type="button" onClick={() => onMove(layer.id, -1, visibleIds)} disabled={index === 0} aria-label={`Subir capa ${layer.name}`} title="Subir capa en el mapa"><ArrowUp size={13} /></button>
                  <button type="button" onClick={() => onMove(layer.id, 1, visibleIds)} disabled={index === visibleLayers.length - 1} aria-label={`Bajar capa ${layer.name}`} title="Bajar capa en el mapa"><ArrowDown size={13} /></button>
                </div>}
                {!selectionMode && <button type="button" className="layer-remove" onClick={() => onRemove(layer)} disabled={removingLayerId === layer.id} aria-label={`Eliminar capa ${layer.name}`} title="Eliminar capa">{removingLayerId === layer.id ? <RefreshCw size={14} className="spin" /> : <Trash2 size={14} />}</button>}
              </div>;
            })}</div>}
      {selectionMode && <div className="map-selection-footer"><span>{selectedForRemovalIds.length} seleccionadas</span><button type="button" className="layer-bulk-delete" onClick={onRemoveSelected} disabled={!selectedForRemovalIds.length || removingLayerId !== null}><Trash2 size={14} />Eliminar ({selectedForRemovalIds.length})</button></div>}
      <div className="map-panel-footer"><span className="status-dot" />{layers.length} capas en este proyecto</div>
    </section>
  );
}

function sameFeatureValues(left: string[] | null, right: string[] | null): boolean {
  if (left === null || right === null) return left === right;
  if (left.length !== right.length) return false;
  const rightSet = new Set(right);
  return left.every((value) => rightSet.has(value));
}

function VectorAttributeExplorer({ layer, data, appliedView, overviewMessage, dataPartial, onApply }: {
  layer: Layer;
  data: unknown;
  appliedView?: VectorLayerView;
  overviewMessage?: string;
  dataPartial?: boolean;
  onApply: (view: Pick<VectorLayerView, "labelField" | "filterValues">) => void;
}) {
  const analysis = useMemo(() => completeMulticlassFields(analyzeFeatureProperties(data, layer.metadata.properties), layer), [data, layer.metadata.properties, layer.metadata.classes, layer.metadata.classification_mode, layer.metadata.kind]);
  const defaultField = defaultFeatureLabelField(analysis);
  const [draftField, setDraftField] = useState(defaultField);
  const [draftValues, setDraftValues] = useState<string[] | null>(null);
  const [valueSearch, setValueSearch] = useState("");
  useEffect(() => {
    setDraftField(appliedView?.labelField || defaultField);
    setDraftValues(appliedView?.filterValues ?? null);
    setValueSearch("");
  }, [layer.id, data, appliedView?.revision, defaultField]);

  const selectedField = analysis.fields.find((field) => field.name === draftField) || analysis.fields.find((field) => field.name === defaultField) || analysis.fields[0];
  const categories = selectedField?.filterable ? selectedField.categories : [];
  const visibleCategories = categories.filter((category) => category.label.toLocaleLowerCase("es").includes(valueSearch.trim().toLocaleLowerCase("es")));
  const appliedLabelField = appliedView?.labelField || defaultField;
  const appliedValues = appliedView?.filterValues ?? null;
  const hasDraftChanges = draftField !== appliedLabelField || !sameFeatureValues(draftValues, appliedValues);
  const visibleCategoryTokens = categories.map((category) => category.token);
  const selectedTokenSet = new Set(draftValues ?? visibleCategoryTokens);
  const appliedField = analysis.fields.find((field) => field.name === appliedLabelField);
  const appliedFeatureCount = appliedValues === null
    ? analysis.featureCount
    : appliedField?.categories.filter((category) => appliedValues.includes(category.token)).reduce((sum, category) => sum + category.count, 0) || 0;
  const draftFeatureCount = draftValues === null
    ? analysis.featureCount
    : selectedField?.categories.filter((category) => draftValues.includes(category.token)).reduce((sum, category) => sum + category.count, 0) || 0;
  const filterIsActive = appliedValues !== null && appliedValues !== undefined;

  function updateCategory(token: string, checked: boolean) {
    const currentlySelected = draftValues === null ? visibleCategoryTokens : draftValues;
    const next = checked ? [...new Set([...currentlySelected, token])] : currentlySelected.filter((item) => item !== token);
    setDraftValues(next.length === visibleCategoryTokens.length ? null : next);
  }

  if (data === undefined || data === null) {
    return <section className="vector-attribute-explorer" aria-label="Explorar etiquetas de la capa"><strong>Etiquetas y filtros</strong><p role="status">{overviewMessage || "Cargando atributos de la capa…"}</p></section>;
  }
  if (!analysis.propertyNames.length) {
    return <section className="vector-attribute-explorer" aria-label="Explorar etiquetas de la capa"><strong>Etiquetas y filtros</strong><p>Esta capa no contiene atributos para mostrar o filtrar.</p></section>;
  }

  return <section className="vector-attribute-explorer" aria-label="Explorar etiquetas de la capa">
    <div className="vector-attribute-heading"><strong>Etiquetas y filtros</strong><span>{dataPartial ? `${analysis.featureCount.toLocaleString("es-CL")} geometrías muestreadas` : `${appliedFeatureCount.toLocaleString("es-CL")} de ${analysis.featureCount.toLocaleString("es-CL")} geometrías visibles`}</span></div>
    {isViewportVector(layer) && <p className="vector-attribute-hint">Las etiquetas y cantidades corresponden al área visible del mapa. Al moverlo pueden cambiar.</p>}
    {dataPartial && <p className="vector-attribute-hint" role="status">Para mantener la fluidez, las opciones y cantidades se calculan con una muestra de esta vista. El filtro se aplica a la cobertura completa; acerca o desplaza el mapa para consultar otros valores.</p>}
    <label className="vector-field-label" htmlFor={`vector-field-${layer.id}`}>Campo de etiqueta en el mapa
      <select id={`vector-field-${layer.id}`} value={selectedField?.name || ""} onChange={(event) => { setDraftField(event.target.value); setDraftValues(null); setValueSearch(""); }}>
        {analysis.fields.map((field) => <option key={field.name} value={field.name}>{field.name}{field.distinctCount > 0 ? ` · ${field.distinctCount > MAX_FILTER_CATEGORIES ? `${MAX_FILTER_CATEGORIES}+` : field.distinctCount} valores` : ""}</option>)}
      </select>
    </label>
    <p className="vector-attribute-hint">Pasa el cursor sobre una geometría para ver esta etiqueta; haz clic para consultar todos sus atributos.</p>
    {selectedField?.filterable ? <>
      <div className="vector-filter-heading"><strong>Mostrar etiquetas</strong><span>{draftFeatureCount.toLocaleString("es-CL")} geometrías</span></div>
      {categories.length > 8 && <label className="vector-value-search"><Search size={13} /><input type="search" aria-label="Buscar etiqueta" placeholder="Buscar etiqueta" value={valueSearch} onChange={(event) => setValueSearch(event.target.value)} /></label>}
      <div className="vector-filter-actions"><button type="button" onClick={() => setDraftValues(null)}>Todas</button><button type="button" onClick={() => setDraftValues([])}>Ninguna</button></div>
      <div className="vector-category-list" role="group" aria-label={`Etiquetas disponibles en ${selectedField.name}`}>
        {visibleCategories.map((category, index) => {
          const inputId = `vector-category-${layer.id}-${index}`;
          return <label key={category.token} htmlFor={inputId}><input id={inputId} type="checkbox" checked={selectedTokenSet.has(category.token)} onChange={(event) => updateCategory(category.token, event.target.checked)} /><span title={category.label}>{category.label}</span><small>{category.count.toLocaleString("es-CL")}</small></label>;
        })}
        {!visibleCategories.length && <span className="vector-category-empty">No hay etiquetas que coincidan con la búsqueda.</span>}
      </div>
    </> : <p className="vector-attribute-hint">Este campo permite mostrar su valor al explorar el mapa, pero no tiene entre 2 y {MAX_FILTER_CATEGORIES} etiquetas distintas para filtrar. Elige un campo categórico.</p>}
    <div className="vector-attribute-buttons">
      <button type="button" className="primary-button compact-button" onClick={() => onApply({ labelField: selectedField?.name || draftField, filterValues: draftValues })} disabled={!selectedField || !hasDraftChanges}>Aplicar en el mapa</button>
      <button type="button" className="secondary-button compact" onClick={() => { setDraftValues(null); onApply({ labelField: selectedField?.name || draftField, filterValues: null }); }} disabled={!filterIsActive && draftValues === null}>Quitar filtro</button>
    </div>
  </section>;
}

function LayerInspector({ layer, onClose, onRename, layerColor, onLayerColorChange, previewBands, previewBusy, onPreviewBandsChange, onApplyPreviewBands, highResolutionEnabled, onToggleHighResolution, geojsonData, vectorView, overviewMessage, dataPartial, onApplyVectorView }: {
  layer: Layer;
  onClose: () => void;
  onRename: (layer: Layer) => void;
  layerColor: string;
  onLayerColorChange: (color: string) => void;
  previewBands: number[];
  previewBusy: boolean;
  onPreviewBandsChange: (bands: number[]) => void;
  onApplyPreviewBands: (layer: Layer, bands: number[]) => void;
  highResolutionEnabled: boolean;
  onToggleHighResolution: (layer: Layer) => void;
  geojsonData: unknown;
  vectorView?: VectorLayerView;
  overviewMessage?: string;
  dataPartial?: boolean;
  onApplyVectorView: (layerId: number, view: Pick<VectorLayerView, "labelField" | "filterValues">) => void;
}) {
  const [draftLayerColor, setDraftLayerColor] = useState(layerColor);
  const isRaster = layer.layer_type === "raster";
  const kind = String(layer.metadata.kind || "");
  const classes = multiclassLabels(layer);
  const isMulticlass = layer.metadata.classification_mode === "multiclass" || kind === "classes";
  const bandCount = Number(layer.metadata.count || 0);
  const tileCount = mosaicTileCount(layer);
  const bandNames = Array.isArray(layer.metadata.bands) ? layer.metadata.bands.map(String) : [];
  const canComposeRgb = isRaster && bandCount >= 3 && !isDerivedPredictionRaster(layer);
  const isPredictionProduct = Boolean(layer.metadata.prediction_id) || ["probability", "binary", "polygons"].includes(kind);
  const hasPendingLayerColor = draftLayerColor.toLowerCase() !== layerColor.toLowerCase();
  useEffect(() => setDraftLayerColor(layerColor), [layerColor]);
  const metadataNumber = (key: string): number | null => {
    const value = layer.metadata[key];
    if (value === null || value === undefined || value === "") return null;
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed : null;
  };
  const rasterWidth = metadataNumber("raster_width") ?? metadataNumber("width");
  const rasterHeight = metadataNumber("raster_height") ?? metadataNumber("height");
  const totalPixels = metadataNumber("total_pixels") ?? (rasterWidth && rasterHeight ? rasterWidth * rasterHeight : null);
  const validPixels = metadataNumber("valid_pixels");
  const positivePixels = metadataNumber("positive_pixels");
  const validCoverage = metadataNumber("valid_coverage_percent") ?? (validPixels !== null && totalPixels ? validPixels / totalPixels * 100 : null);
  const positiveCoverage = metadataNumber("coverage_percent");
  const geometryCount = metadataNumber("feature_count") ?? metadataNumber("polygon_count");
  const vectorizationComplete = layer.metadata.vectorization_complete === true || layer.metadata.vectorization_complete === "true";
  const legacyVectorMayBeTruncated = isPredictionProduct && geometryCount !== null && geometryCount >= 5000 && !vectorizationComplete;
  let detectedAreaHa = metadataNumber("detected_area_ha");
  let areaIsApproximate = layer.metadata.area_is_approximate === true || layer.metadata.area_is_approximate === "true";
  if (detectedAreaHa === null && positivePixels !== null && rasterWidth && rasterHeight && Array.isArray(layer.metadata.bounds) && layer.metadata.bounds.length === 4) {
    const [west, south, east, north] = layer.metadata.bounds.map(Number);
    if ([west, south, east, north].every(Number.isFinite) && west <= east && south <= north) {
      const radians = Math.PI / 180;
      const earthRadiusM = 6_371_008.8;
      const footprintM2 = earthRadiusM ** 2 * Math.abs((east - west) * radians) * Math.abs(Math.sin(north * radians) - Math.sin(south * radians));
      detectedAreaHa = footprintM2 * positivePixels / (rasterWidth * rasterHeight) / 10_000;
      areaIsApproximate = true;
    }
  }
  const numberFormat = new Intl.NumberFormat("es-CL", { maximumFractionDigits: 2 });
  const channelLabels = ["Rojo", "Verde", "Azul"];
  return (
    <section className="map-panel map-layer-inspector" aria-label="Detalle de capa seleccionada">
      <div className="inspector-heading"><div><span className="inspector-kicker">Capa seleccionada</span><strong>{isDerivedPredictionRaster(layer) ? "Resultado de predicción" : isRaster ? "Raster geoespacial" : "Capa vectorial"}</strong></div><button type="button" className="map-close-button" aria-label="Cerrar inspector" onClick={onClose}><X size={17} /></button></div>
      <div className="inspector-layer-title"><h2 title={layer.name}>{layer.name}</h2><button type="button" className="icon-button inspector-rename-button" onClick={() => onRename(layer)} aria-label={`Renombrar capa ${layer.name}`} title="Renombrar capa"><Pencil size={14} /></button></div>
      <p className="inspector-description">{isGeeAoiLayer(layer) ? "Área de interés dibujada para exportar el stack GEE a Drive. No contiene etiquetas para generar un CSV." : isDerivedPredictionRaster(layer) ? "Producto generado por una ejecución de predicción." : isRaster ? "Imagen cargada para visualización o predicción." : "Geometrías disponibles para explorar en el mapa."}</p>
      {kind && <span className={`result-tag ${kind}`}>{kind === "probability" ? "Probabilidad" : kind === "binary" ? "Máscara" : kind === "classes" ? "Clases" : kind}</span>}
      <dl className="inspector-metadata"><dt>Formato</dt><dd>{isRaster ? "GeoTIFF" : "GeoJSON"}</dd><dt>Tamaño</dt><dd>{(layer.size_bytes / 1024 / 1024).toFixed(2)} MB</dd><dt>CRS</dt><dd>{String(layer.metadata.crs || "No declarado")}</dd><dt>{isRaster ? "Bandas" : "Geometrías"}</dt><dd>{String(layer.metadata.count ?? layer.metadata.feature_count ?? "—")}</dd></dl>
      {tileCount !== null && <div className="mosaic-coverage" role="note"><strong>Mosaico GeoTIFF · {tileCount} {tileCount === 1 ? "tesela" : "teselas"}</strong><span>Cobertura completa de las teselas incluidas en el ZIP. Para cubrir toda la zona exportada por GEE, incluye todos los archivos de esa exportación.</span></div>}
      {isIsolatedGeeTile(layer) && <div className="prediction-tile-warning" role="note"><strong>GeoTIFF aislado · cobertura parcial</strong><span>Esta tesela de GEE cubre solo una parte de la exportación. Sube todas las teselas juntas como mosaico ZIP para cubrir la zona completa.</span></div>}
      {isRaster && <div className="raster-resolution-control"><div><strong>Resolución del mapa</strong><span>Las teselas se leen bajo demanda al acercar, hasta la resolución original. No se descarga la imagen completa al navegador.</span></div><button type="button" className={highResolutionEnabled ? "primary-button compact-button" : "secondary-button compact"} aria-pressed={highResolutionEnabled} onClick={() => onToggleHighResolution(layer)}>{highResolutionEnabled ? "Volver a vista previa" : "Ver alta resolución"}</button></div>}
      {classes.length > 0 && <section className="class-legend" aria-label="Leyenda de clases"><strong>Clases</strong>{classes.map((label, id) => { const area = Array.isArray(layer.metadata.class_areas) ? layer.metadata.class_areas.map(recordValue).find((item) => Number(item.class_id) === id) : undefined; return <div key={id}><i aria-hidden="true" style={{ backgroundColor: classColor(id) }} /><span>{id} · {label}{area && typeof area.area_ha === "number" ? ` · ${area.area_is_approximate ? "≈ " : ""}${numberFormat.format(area.area_ha)} ha` : ""}</span></div>; })}</section>}
      {!isRaster && <VectorAttributeExplorer layer={layer} data={geojsonData} appliedView={vectorView} overviewMessage={overviewMessage} dataPartial={dataPartial} onApply={(view) => onApplyVectorView(layer.id, view)} />}
      {!isRaster && !isMulticlass && <div className="vector-color-control"><label htmlFor={`layer-color-${layer.id}`}>Color de la capa</label><div className="vector-color-actions"><input id={`layer-color-${layer.id}`} type="color" value={draftLayerColor} onChange={(event) => setDraftLayerColor(event.target.value)} /><button type="button" className="secondary-button compact vector-color-apply" onClick={() => onLayerColorChange(draftLayerColor)} disabled={!hasPendingLayerColor}>Aplicar</button></div><span>Elige el color y aplícalo al mapa. Así el selector no recalcula las geometrías mientras lo mueves.</span></div>}
      {isPredictionProduct && !isMulticlass && <section className="prediction-surface" aria-label="Superficie detectada en la predicción">
        <div className="prediction-surface-heading"><span>Superficie detectada</span><strong>{detectedAreaHa === null ? "No disponible" : `${areaIsApproximate ? "≈ " : ""}${numberFormat.format(detectedAreaHa)} ha`}</strong></div>
        <dl className="prediction-surface-metrics">
          {positiveCoverage !== null && <><dt>Detección en píxeles válidos</dt><dd>{numberFormat.format(positiveCoverage)}%</dd></>}
          {validCoverage !== null && <><dt>Imagen con datos válidos</dt><dd>{numberFormat.format(validCoverage)}%</dd></>}
          {positivePixels !== null && <><dt>Píxeles detectados</dt><dd>{numberFormat.format(positivePixels)}</dd></>}
          {geometryCount !== null && <><dt>Geometrías resultantes</dt><dd>{numberFormat.format(geometryCount)}</dd></>}
          {metadataNumber("threshold") !== null && <><dt>Umbral aplicado</dt><dd>{numberFormat.format(metadataNumber("threshold")! * 100)}%</dd></>}
        </dl>
        {areaIsApproximate && <p className="prediction-surface-note">Área aproximada a partir de la extensión y resolución disponibles.</p>}
        {validCoverage !== null && validCoverage < 99.9 && <p className="prediction-coverage-warning">El TIFF contiene píxeles sin datos; la predicción cubre únicamente las zonas válidas.</p>}
        {validCoverage !== null && validCoverage >= 99.9 && <p className="prediction-surface-note">Se procesó toda la superficie con datos válidos del TIFF.</p>}
        {legacyVectorMayBeTruncated && <p className="prediction-coverage-warning">Esta ejecución antigua pudo limitar la capa vectorial a 5.000 geometrías. Vuelve a ejecutar la predicción para obtener la capa completa; el TIFF conserva sus píxeles clasificados.</p>}
      </section>}
      {canComposeRgb && <div className="raster-composite-controls">
        <div className="training-label">Composición RGB <span>Solo cambia la visualización; el TIFF completo se conserva para predecir.</span></div>
        <div className="rgb-band-selects">{channelLabels.map((label, channel) => <label key={label}>{label}<select aria-label={`Banda ${label.toLowerCase()}`} value={previewBands[channel] || 1} onChange={(event) => {
          const next = [...previewBands];
          next[channel] = Number(event.target.value);
          onPreviewBandsChange(next);
        }}>{Array.from({ length: bandCount }, (_, index) => index + 1).map((index) => <option value={index} key={index}>{index} · {bandNames[index - 1] || `Banda ${index}`}</option>)}</select></label>)}</div>
        <button type="button" className="secondary-button compact apply-rgb-button" onClick={() => onApplyPreviewBands(layer, previewBands)} disabled={previewBusy}>{previewBusy ? "Actualizando composición…" : "Aplicar composición"}</button>
      </div>}
      {Boolean(layer.metadata.bounds) && <p className="inspector-footnote">La extensión de esta capa define automáticamente el área visible.</p>}
    </section>
  );
}

function MapSummary({ activeLayers, totalLayers, readyModels, prediction }: { activeLayers: number; totalLayers: number; readyModels: number; prediction: Prediction | null }) {
  const predictionStatus = !prediction ? "Sin ejecuciones" : prediction.status === "succeeded" ? "Completada" : prediction.status === "failed" ? "Con error" : prediction.status === "running" ? "En proceso" : "En cola";
  return <div className="map-summary-bar" aria-label="Resumen del proyecto">
    <div className="map-summary-item"><span>Capas visibles</span><strong>{activeLayers}<small> / {totalLayers}</small></strong></div>
    <div className="map-summary-item"><span>Modelos listos</span><strong>{readyModels}</strong></div>
    <div className="map-summary-item"><span>Última predicción</span><strong className={prediction?.status === "failed" ? "has-error" : ""}>{predictionStatus}</strong></div>
  </div>;
}

function Workspace({ auth, onLogout }: { auth: { token: string; user: User }; onLogout: () => void }) {
  const [projects, setProjects] = useState<Project[]>([]);
  const [project, setProject] = useState<Project | null>(null);
  const [layers, setLayers] = useState<Layer[]>([]);
  const [layerOrderIds, setLayerOrderIds] = useState<number[]>([]);
  const [selectedLayerId, setSelectedLayerId] = useState<number | null>(null);
  const [activeLayerIds, setActiveLayerIds] = useState<number[]>([]);
  const visibilityHydratedProjectRef = useRef<number | null>(null);
  const [geojson, setGeojson] = useState<Record<number, unknown>>({});
  const [mapViewport, setMapViewport] = useState("");
  const [viewportGeojson, setViewportGeojson] = useState<Record<number, { bounds: string; data: unknown; partial: boolean }>>({});
  const [viewportMessages, setViewportMessages] = useState<Record<number, string>>({});
  const layerLoadEpoch = useRef(0);
  const pendingVectorLoads = useRef(new Map<number, Promise<void>>());
  const [vectorLayerViews, setVectorLayerViews] = useState<Record<number, VectorLayerView>>({});
  const [rasterPreviews, setRasterPreviews] = useState<Record<number, string>>({});
  const [highResolutionLayerIds, setHighResolutionLayerIds] = useState<number[]>([]);
  const [rasterAppliedBands, setRasterAppliedBands] = useState<Record<number, number[]>>({});
  const [previewBandSelections, setPreviewBandSelections] = useState<Record<number, number[]>>({});
  const [previewBusyLayerId, setPreviewBusyLayerId] = useState<number | null>(null);
  const [layerDeleteTarget, setLayerDeleteTarget] = useState<Layer[] | null>(null);
  const [removingLayerId, setRemovingLayerId] = useState<number | null>(null);
  const [layerRenameTarget, setLayerRenameTarget] = useState<Layer | null>(null);
  const [layerRenameName, setLayerRenameName] = useState("");
  const [layerRenameError, setLayerRenameError] = useState("");
  const [renamingLayerId, setRenamingLayerId] = useState<number | null>(null);
  const layerRenameInputRef = useRef<HTMLInputElement>(null);
  const [resourceDeleteTarget, setResourceDeleteTarget] = useState<ResourceDeleteTarget | null>(null);
  const [resourceDeleting, setResourceDeleting] = useState(false);
  const [datasetDownloadBusyId, setDatasetDownloadBusyId] = useState<number | null>(null);
  const [datasetRenameTarget, setDatasetRenameTarget] = useState<Dataset | null>(null);
  const [datasetRenameName, setDatasetRenameName] = useState("");
  const [datasetRenameError, setDatasetRenameError] = useState("");
  const [renamingDatasetId, setRenamingDatasetId] = useState<number | null>(null);
  const datasetRenameInputRef = useRef<HTMLInputElement>(null);
  const [layerSelectionMode, setLayerSelectionMode] = useState(false);
  const [selectedForRemovalIds, setSelectedForRemovalIds] = useState<number[]>([]);
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [importedModels, setImportedModels] = useState<ModelArtifact[]>([]);
  const [algorithms, setAlgorithms] = useState<Algorithm[]>([]);
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [trainingJobs, setTrainingJobs] = useState<Record<string, Job>>({});
  const [trainingCancelBusyId, setTrainingCancelBusyId] = useState<string | null>(null);
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [evaluationJobs, setEvaluationJobs] = useState<Job[]>([]);
  const [evaluationBusy, setEvaluationBusy] = useState(false);
  const [evaluationOpen, setEvaluationOpen] = useState(false);
  const [evaluationPredictionId, setEvaluationPredictionId] = useState("");
  const [evaluationReferenceLayerId, setEvaluationReferenceLayerId] = useState<number | null>(null);
  const [evaluationLabelField, setEvaluationLabelField] = useState("");
  const [evaluationPositiveLabel, setEvaluationPositiveLabel] = useState("CEREZO");
  const [evaluationNegativeLabel, setEvaluationNegativeLabel] = useState("NO_CEREZO");
  const [evaluationNegativeMode, setEvaluationNegativeMode] = useState<"explicit" | "other">("other");
  const [evaluationIndependent, setEvaluationIndependent] = useState(false);
  const [evaluationDeleteTarget, setEvaluationDeleteTarget] = useState<Job | null>(null);
  const [evaluationDeletingId, setEvaluationDeletingId] = useState<string | null>(null);
  const [predictionJob, setPredictionJob] = useState<Job | null>(null);
  const [tesseraPreparationJob, setTesseraPreparationJob] = useState<Job | null>(null);
  const [activeTesseraPreparationId, setActiveTesseraPreparationId] = useState<string | null>(null);
  const [tesseraPreparationBusy, setTesseraPreparationBusy] = useState(false);
  const [tesseraCancelBusy, setTesseraCancelBusy] = useState(false);
  const [tesseraCoordinateConsent, setTesseraCoordinateConsent] = useState(false);
  const [predictionDeleteTarget, setPredictionDeleteTarget] = useState<Prediction | null>(null);
  const [predictionDeleting, setPredictionDeleting] = useState(false);
  const [trainingDatasetId, setTrainingDatasetId] = useState<number | null>(null);
  const [trainingAlgorithm, setTrainingAlgorithm] = useState("random_forest");
  const [classificationMode, setClassificationMode] = useState<ClassificationMode>("binary");
  const [trainingTargetOverride, setTrainingTargetOverride] = useState("");
  const [selectedClasses, setSelectedClasses] = useState<string[]>([]);
  const [selectedClassesText, setSelectedClassesText] = useState("");
  useEffect(() => { setTrainingTargetOverride(""); setSelectedClasses([]); setSelectedClassesText(""); }, [trainingDatasetId]);
  const [trainingPreset, setTrainingPreset] = useState<"efficient" | "detailed">("efficient");
  const [trainingBusy, setTrainingBusy] = useState(false);
  const [activeExperimentIds, setActiveExperimentIds] = useState<string[]>([]);
  const [activePredictionId, setActivePredictionId] = useState<string | null>(null);
  const [predictionLayerId, setPredictionLayerId] = useState<number | null>(null);
  const [predictionModelSelection, setPredictionModelSelection] = useState<string | null>(null);
  const [predictionThreshold, setPredictionThreshold] = useState("0.5");
  const [predictionBusy, setPredictionBusy] = useState(false);
  const [predictionCancelBusy, setPredictionCancelBusy] = useState(false);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState("");
  const [successToast, setSuccessToast] = useState<{ id: number; message: string } | null>(null);
  const successToastSequenceRef = useRef(0);
  const [showUserAdmin, setShowUserAdmin] = useState(false);
  const [showProjectForm, setShowProjectForm] = useState(false);
  const [geeConnectionHelpOpen, setGeeConnectionHelpOpen] = useState(false);
  const [projectName, setProjectName] = useState("");
  const [projectDescription, setProjectDescription] = useState("");
  const [uploadBusy, setUploadBusy] = useState(false);
  const [mosaicUploadBusy, setMosaicUploadBusy] = useState(false);
  const [mosaicUploadError, setMosaicUploadError] = useState("");
  const [datasetUploadBusy, setDatasetUploadBusy] = useState(false);
  const [modelUploadBusy, setModelUploadBusy] = useState(false);
  const [targetColumn, setTargetColumn] = useState("");
  const [fitBounds, setFitBounds] = useState<LatLngBoundsExpression | null>(null);
  const [globalViewRevision, setGlobalViewRevision] = useState(0);
  const [mapBase, setMapBase] = useState<"streets" | "satellite">("streets");
  const [activeMapTool, setActiveMapTool] = useState<MapTool>(null);
  const [measurementPoints, setMeasurementPoints] = useState<AoiVertex[]>([]);
  const [selectedMapFeature, setSelectedMapFeature] = useState<SelectedMapFeature | null>(null);
  const [layerColorOverrides, setLayerColorOverrides] = useState<Record<number, string>>({});
  const [layerPanelOpen, setLayerPanelOpen] = useState(true);
  const [geeStatus, setGeeStatus] = useState<GeeStatus | null>(null);
  const [geeDriveStatus, setGeeDriveStatus] = useState<GeeDriveStatus | null>(null);
  const [geeProjectId, setGeeProjectId] = useState("");
  const [geeSourceType, setGeeSourceType] = useState<"layer" | "asset">("layer");
  const [geeLayerId, setGeeLayerId] = useState<number | null>(null);
  const [geeStackSourceType, setGeeStackSourceType] = useState<"layer" | "asset" | "drawn">("drawn");
  const [geeStackLayerId, setGeeStackLayerId] = useState<number | null>(null);
  const [geeStackAssetId, setGeeStackAssetId] = useState("");
  const [geeStackBufferM, setGeeStackBufferM] = useState("0");
  const [geeStackFeatureContract, setGeeStackFeatureContract] = useState<GeeFeatureContract>(DEFAULT_FEATURE_CONTRACT);
  const [geeDatasetFeatureContract, setGeeDatasetFeatureContract] = useState<DatasetFeatureContract>(DEFAULT_FEATURE_CONTRACT);
  const [geeTesseraClassificationMode, setGeeTesseraClassificationMode] = useState<ClassificationMode>("binary");
  const [geeTesseraCoordinateConsent, setGeeTesseraCoordinateConsent] = useState(false);
  const [geeStackAssetInfo, setGeeStackAssetInfo] = useState<GeeAsset | null>(null);
  const [geeStackAssetBusy, setGeeStackAssetBusy] = useState(false);
  const [geeDrawnLayerId, setGeeDrawnLayerId] = useState<number | null>(null);
  const [aoiVertices, setAoiVertices] = useState<AoiVertex[]>([]);
  const [aoiLatitude, setAoiLatitude] = useState("");
  const [aoiLongitude, setAoiLongitude] = useState("");
  const [aoiDrawMode, setAoiDrawMode] = useState<"idle" | "drawing" | "closed">("idle");
  const [aoiUploadBusy, setAoiUploadBusy] = useState(false);
  const [geeAssetId, setGeeAssetId] = useState("projects/teledeteccion-497716/assets/CEREZO_2022_MAULE_CC");
  const [geeAssetInfo, setGeeAssetInfo] = useState<GeeAsset | null>(null);
  const [geeReferenceYear, setGeeReferenceYear] = useState("2022");
  const [geeImageYear, setGeeImageYear] = useState("2022");
  const [geeImageExportMode, setGeeImageExportMode] = useState<"automatic" | "single_file">("automatic");
  const [geeImageCloudFilter, setGeeImageCloudFilter] = useState("30");
  const [geeImageScale, setGeeImageScale] = useState("10");
  const [geeCloudFilter, setGeeCloudFilter] = useState("30");
  const [geeScale, setGeeScale] = useState("10");
  const [geePointsPerFeature, setGeePointsPerFeature] = useState("17");
  const [geeLabelProperty, setGeeLabelProperty] = useState("ESPECIE");
  const [geePositiveLabel, setGeePositiveLabel] = useState("CEREZO");
  const [geeCredentialMode, setGeeCredentialMode] = useState<GeeCredentialMode>("auto");
  const [geeBusy, setGeeBusy] = useState(false);
  const [geeCancelBusyId, setGeeCancelBusyId] = useState<string | null>(null);
  const [geeAssetBusy, setGeeAssetBusy] = useState(false);
  const [geeJobId, setGeeJobId] = useState<string | null>(null);
  const [geeJob, setGeeJob] = useState<Job | null>(null);
  const [geeJobs, setGeeJobs] = useState<Job[]>([]);
  const [notificationCenterOpen, setNotificationCenterOpen] = useState(false);
  const [readNotificationKeys, setReadNotificationKeys] = useState<string[]>(() => loadNotificationKeys(auth.user.id, "read"));
  const [dismissedNotificationKeys, setDismissedNotificationKeys] = useState<string[]>(() => loadNotificationKeys(auth.user.id, "dismissed"));
  const notificationTriggerRef = useRef<HTMLButtonElement>(null);
  const geeHelpTriggerRef = useRef<HTMLButtonElement>(null);
  const layerInputRef = useRef<HTMLInputElement>(null);
  const rasterInputRef = useRef<HTMLInputElement>(null);
  const mosaicInputRef = useRef<HTMLInputElement>(null);
  const datasetInputRef = useRef<HTMLInputElement>(null);
  const modelInputRef = useRef<HTMLInputElement>(null);
  const geeCredentialInputRef = useRef<HTMLInputElement>(null);
  const driveExportAttemptRef = useRef<{ fingerprint: string; key: string } | null>(null);
  const deleteCancelRef = useRef<HTMLButtonElement>(null);
  const resourceDeleteCancelRef = useRef<HTMLButtonElement>(null);

  function showSuccessToast(message: string) {
    successToastSequenceRef.current += 1;
    setSuccessToast({ id: successToastSequenceRef.current, message });
  }

  useEffect(() => {
    setLayerColorOverrides(project ? readLayerColors(auth.user.id, project.id) : {});
  }, [auth.user.id, project?.id]);

  useEffect(() => {
    setVectorLayerViews({});
  }, [project?.id]);

  useEffect(() => {
    setAoiVertices([]);
    setAoiLatitude("");
    setAoiLongitude("");
    setAoiDrawMode("idle");
    setGeeDrawnLayerId(null);
    setGeeStackSourceType("drawn");
    setGeeStackBufferM("0");
    setGeeStackAssetInfo(null);
  }, [project?.id]);

  useEffect(() => {
    if (!layerDeleteTarget) return;
    deleteCancelRef.current?.focus();
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape" && removingLayerId === null) setLayerDeleteTarget(null);
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [layerDeleteTarget, removingLayerId]);

  useEffect(() => {
    if (!layerRenameTarget) return;
    layerRenameInputRef.current?.focus();
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape" && renamingLayerId === null) setLayerRenameTarget(null);
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [layerRenameTarget, renamingLayerId]);

  useEffect(() => {
    if (!datasetRenameTarget) return;
    datasetRenameInputRef.current?.focus();
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape" && renamingDatasetId === null) setDatasetRenameTarget(null);
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [datasetRenameTarget, renamingDatasetId]);

  useEffect(() => {
    if (!resourceDeleteTarget) return;
    resourceDeleteCancelRef.current?.focus();
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !resourceDeleting) setResourceDeleteTarget(null);
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [resourceDeleteTarget, resourceDeleting]);

  useEffect(() => {
    listProjects(auth.token).then((items) => { setProjects(items); const oauthProjectId = Number(sessionStorage.getItem("gee_oauth_project") || 0); setProject(items.find((item) => item.id === oauthProjectId) || items[0] || null); }).catch((err) => setError(err.message)).finally(() => setBusy(false));
    listAlgorithms(auth.token).then(setAlgorithms).catch((err) => setError(err.message));
  }, [auth.token]);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const code = params.get("code");
    const state = params.get("state");
    const oauthError = params.get("error");
    if (!code && !oauthError) return;
    window.history.replaceState({}, "", window.location.pathname + window.location.hash);
    if (oauthError) { setError("Google no autorizó la conexión. Puedes intentarlo de nuevo."); sessionStorage.removeItem("gee_oauth_project"); return; }
    const projectId = Number(sessionStorage.getItem("gee_oauth_project") || 0);
    if (!projectId || !state || !code) { setError("No se pudo asociar la autorización Google con el proyecto. Vuelve a conectar la cuenta."); return; }
    completeGeeDriveAuthorization(auth.token, projectId, code, state)
      .then((result) => { setGeeDriveStatus(result); getGeeStatus(auth.token, projectId).then(setGeeStatus).catch(() => {}); })
      .catch((err) => setError(err instanceof Error ? err.message : "No se pudo completar la conexión Google"))
      .finally(() => sessionStorage.removeItem("gee_oauth_project"));
  }, [auth.token]);

  useEffect(() => {
    visibilityHydratedProjectRef.current = null;
    layerLoadEpoch.current += 1;
    pendingVectorLoads.current.clear();
    setLayers([]);
    setSelectedLayerId(null);
    setActiveLayerIds([]);
    setGeojson({});
    setViewportGeojson({});
    setViewportMessages({});
    setVectorLayerViews({});
    setHighResolutionLayerIds([]);
    setRasterAppliedBands({});
    setRasterPreviews((current) => {
      Object.values(current).forEach((url) => URL.revokeObjectURL(url));
      return {};
    });
    setPreviewBandSelections({});
    setPredictionJob(null);
    setMosaicUploadError("");
    setLayerRenameTarget(null);
    setDatasetRenameTarget(null);
    setActiveMapTool(null);
    setMeasurementPoints([]);
    setSelectedMapFeature(null);
    setTesseraPreparationJob(null);
    setActiveTesseraPreparationId(null);
    setTesseraPreparationBusy(false);
    setTesseraCancelBusy(false);
    setTesseraCoordinateConsent(false);
    setGeeTesseraCoordinateConsent(false);
    setTrainingTargetOverride(""); setSelectedClasses([]); setSelectedClassesText(""); setTrainingCancelBusyId(null);
    if (!project) {
      setLayers([]); setLayerOrderIds([]); setDatasets([]); setImportedModels([]); setExperiments([]); setTrainingJobs({}); setActiveExperimentIds([]); setPredictions([]); setEvaluationJobs([]); setEvaluationPredictionId(""); setEvaluationReferenceLayerId(null); setEvaluationDeleteTarget(null); setLayerRenameTarget(null); setPredictionModelSelection(null); setPredictionThreshold("0.5"); setTrainingDatasetId(null); setPredictionLayerId(null);
      setGeeStatus(null); setGeeDriveStatus(null); setGeeAssetInfo(null); setGeeStackAssetInfo(null); setGeeJobId(null); setGeeJob(null); setGeeJobs([]); setGeeCancelBusyId(null);
      return;
    }
    let cancelled = false;
    setActiveExperimentIds([]);
    setTrainingJobs({});
    listLayers(auth.token, project.id).then((items) => {
      if (cancelled) return;
      setLayers(items);
      setGeeLayerId((current) => items.some((item) => item.id === current && item.layer_type === "vector" && !isGeeAoiLayer(item))
        ? current
        : items.find((item) => item.layer_type === "vector" && !isGeeAoiLayer(item))?.id ?? null);
      setGeeStackLayerId((current) => items.some((item) => item.id === current && item.layer_type === "vector" && !isGeeAoiLayer(item))
        ? current
        : items.find((item) => item.layer_type === "vector" && !isGeeAoiLayer(item))?.id ?? null);
      setGeeDrawnLayerId((current) => items.some((item) => item.id === current && isGeeAoiLayer(item))
        ? current
        : items.find(isGeeAoiLayer)?.id ?? null);
      setLayerOrderIds(readLayerOrder(auth.user.id, project.id, items));
      const restoredIds = readLayerVisibility(auth.user.id, project.id, items);
      const restoredSet = new Set(restoredIds);
      const visible = items.filter((item) => restoredSet.has(item.id));
      setActiveLayerIds(restoredIds);
      visibilityHydratedProjectRef.current = project.id;
      visible.forEach((item) => {
        if (item.layer_type === "vector") loadVector(item).catch((err) => setError(err.message));
        if (item.layer_type === "raster") loadRasterPreview(item).catch((err) => setError(err.message));
      });
      const referenceLayers = items.filter((item) => item.layer_type === "vector" && !item.metadata.prediction_id && !isGeeAoiLayer(item));
      setEvaluationReferenceLayerId((current) => referenceLayers.some((item) => item.id === current) ? current : referenceLayers[0]?.id ?? null);
      const fields = Array.isArray(referenceLayers[0]?.metadata.properties) ? referenceLayers[0].metadata.properties.map(String) : [];
      setEvaluationLabelField(fields.find((field) => LABEL_FIELD_PRIORITY.test(field)) || fields[0] || "");
    }).catch((err) => setError(err.message));
    listDatasets(auth.token, project.id).then((items) => { setDatasets(items); setTrainingDatasetId(items[0]?.id || null); }).catch((err) => setError(err.message));
    listExperiments(auth.token, project.id).then((items) => {
      setExperiments(items);
      setActiveExperimentIds(items.filter((item) => ["queued", "running", "cancelling"].includes(item.status)).map((item) => item.id));
    }).catch((err) => setError(err.message));
    listImportedModels(auth.token, project.id).then(setImportedModels).catch((err) => setError(err.message));
    listPredictions(auth.token, project.id).then((items) => {
      setPredictions(items);
      setEvaluationPredictionId((current) => items.some((item) => item.id === current && item.status === "succeeded" && item.probability_layer_id && item.summary.classification_mode !== "multiclass")
        ? current
        : items.find((item) => item.status === "succeeded" && item.probability_layer_id && item.summary.classification_mode !== "multiclass")?.id || "");
      const active = items.find((item) => ["queued", "running", "cancelling"].includes(item.status));
      if (active) setActivePredictionId(active.id);
    }).catch((err) => setError(err.message));
    listTesseraPreparations(auth.token, project.id).then((jobs) => {
      const active = jobs.find((job) => ["queued", "running", "cancelling"].includes(job.status));
      setTesseraPreparationJob(active || jobs[0] || null);
      setActiveTesseraPreparationId(active?.id || null);
    }).catch((err) => setError(err.message));
    listModelEvaluations(auth.token, project.id).then(setEvaluationJobs).catch((err) => setError(err.message));
    getGeeStatus(auth.token, project.id).then((status) => {
      setGeeStatus(status);
      if (status.project_id) setGeeProjectId(status.project_id);
    }).catch((err) => setError(err.message));
    getGeeDriveStatus(auth.token, project.id).then((status) => { setGeeDriveStatus(status); if (status.gee_project_id) setGeeProjectId(status.gee_project_id); }).catch((err) => setError(err.message));
    listGeeJobs(auth.token, project.id).then((jobs) => {
      setGeeJobs(jobs);
      const active = jobs.find((job) => ["queued", "running", "cancelling"].includes(job.status));
      setGeeJob(active || jobs[0] || null);
      setGeeJobId(active?.id || null);
    }).catch((err) => setError(err.message));
    return () => { cancelled = true; };
  }, [auth.token, auth.user.id, project?.id]);

  useEffect(() => {
    if (!project || visibilityHydratedProjectRef.current !== project.id) return;
    const known = layers.map((layer) => layer.id);
    const available = new Set(known);
    const active = activeLayerIds.filter((id) => available.has(id));
    try {
      localStorage.setItem(layerVisibilityStorageKey(auth.user.id, project.id), JSON.stringify({ known, active }));
    } catch {
      // The map remains usable when browser storage is unavailable.
    }
  }, [auth.user.id, project?.id, layers, activeLayerIds]);

  useEffect(() => {
    const activeJobs = evaluationJobs.filter((job) => job.status === "queued" || job.status === "running");
    if (!activeJobs.length) return;
    let cancelled = false;
    let timer: number | undefined;
    const poll = async () => {
      try {
        const current = await Promise.all(activeJobs.map((job) => getJob(auth.token, job.id)));
        if (cancelled) return;
        setEvaluationJobs((items) => items.map((job) => current.find((next) => next.id === job.id) || job));
      } catch {
        if (!cancelled) timer = window.setTimeout(poll, 5000);
      }
    };
    timer = window.setTimeout(poll, 2500);
    return () => { cancelled = true; if (timer !== undefined) window.clearTimeout(timer); };
  }, [evaluationJobs, auth.token]);

  useEffect(() => {
    if (aoiDrawMode !== "idle") return;
    const handleMapToolShortcut = (event: KeyboardEvent) => {
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      const target = event.target;
      if (target instanceof HTMLElement && target.matches("input, textarea, select, button, [contenteditable='true'], [role='button']")) return;
      if (event.key === "Escape") {
        setActiveMapTool(null);
        return;
      }
      const key = event.key.toLocaleLowerCase();
      if (key === "m") setActiveMapTool((current) => current === "measure" ? null : "measure");
      if (key === "s") setActiveMapTool((current) => current === "select" ? null : "select");
    };
    window.addEventListener("keydown", handleMapToolShortcut);
    return () => window.removeEventListener("keydown", handleMapToolShortcut);
  }, [aoiDrawMode]);

  useEffect(() => {
    if (!evaluationOpen) return;
    const reference = layers.find((layer) => layer.id === evaluationReferenceLayerId && layer.layer_type === "vector");
    if (reference && !geojson[reference.id]) loadVector(reference).catch((err) => setError(err.message));
  }, [evaluationOpen, evaluationReferenceLayerId, layers, geojson]);

  useEffect(() => {
    localStorage.setItem(notificationStorageKey(auth.user.id, "read"), JSON.stringify(readNotificationKeys.slice(-300)));
  }, [auth.user.id, readNotificationKeys]);

  useEffect(() => {
    localStorage.setItem(notificationStorageKey(auth.user.id, "dismissed"), JSON.stringify(dismissedNotificationKeys.slice(-300)));
  }, [auth.user.id, dismissedNotificationKeys]);

  useEffect(() => {
    if (!notificationCenterOpen) return;
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setNotificationCenterOpen(false);
        notificationTriggerRef.current?.focus();
      }
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [notificationCenterOpen]);

  useEffect(() => {
    if (!error) return;
    const timer = window.setTimeout(() => setError((current) => current === error ? "" : current), 10000);
    return () => window.clearTimeout(timer);
  }, [error]);

  useEffect(() => {
    if (!successToast) return;
    const timer = window.setTimeout(() => {
      setSuccessToast((current) => current?.id === successToast.id ? null : current);
    }, 6500);
    return () => window.clearTimeout(timer);
  }, [successToast]);

  useEffect(() => {
    if (!activeExperimentIds.length) return;
    let cancelled = false;
    let timer: number | undefined;
    const poll = async () => {
      try {
        const results = await Promise.all(activeExperimentIds.map(async (experimentId) => {
          const experiment = await getExperiment(auth.token, experimentId);
          const job = await getJob(auth.token, experiment.job_id);
          return { experiment, job };
        }));
        if (cancelled) return;
        const currentById = new Map(results.map(({ experiment }) => [experiment.id, experiment]));
        setExperiments((items) => {
          let changed = false;
          const next = items.map((item) => {
            const updated = currentById.get(item.id);
            if (!updated || (item.status === "cancelling" && ["queued", "running"].includes(updated.status)) || sameExperimentSnapshot(item, updated)) return item;
            changed = true;
            return updated;
          });
          return changed ? next : items;
        });
        setTrainingJobs((items) => {
          let changed = false;
          const next = { ...items };
          for (const { job } of results) {
            if (items[job.id]?.status === "cancelling" && ["queued", "running"].includes(job.status)) continue;
            if (sameJobSnapshot(items[job.id], job)) continue;
            next[job.id] = job;
            changed = true;
          }
          return changed ? next : items;
        });
        const stillActiveIds = results.filter(({ experiment }) => ["queued", "running", "cancelling"].includes(experiment.status)).map(({ experiment }) => experiment.id);
        setActiveExperimentIds((current) => {
          const next = current.filter((id) => stillActiveIds.includes(id));
          return next.length === current.length && next.every((id, index) => id === current[index]) ? current : next;
        });
        if (stillActiveIds.length) timer = window.setTimeout(poll, 4000);
      } catch {
        if (!cancelled) timer = window.setTimeout(poll, 6000);
      }
    };
    poll();
    return () => { cancelled = true; if (timer !== undefined) window.clearTimeout(timer); };
  }, [activeExperimentIds, auth.token]);

  useEffect(() => {
    if (!activePredictionId) return;
    let cancelled = false;
    let timer: number | undefined;
    const poll = async () => {
      try {
        const current = await getPrediction(auth.token, activePredictionId);
        let currentJob: Job | null = null;
        try { currentJob = await getJob(auth.token, current.job_id); } catch { /* prediction status remains useful if job lookup is temporarily unavailable */ }
        if (cancelled) return;
        setPredictions((items) => {
          let changed = false;
          const next = items.map((item) => {
            if (item.id !== current.id || samePredictionSnapshot(item, current)) return item;
            changed = true;
            return current;
          });
          return changed ? next : items;
        });
        if (currentJob) setPredictionJob((previous) => sameJobSnapshot(previous, currentJob) ? previous : currentJob);
        if (["queued", "running", "cancelling"].includes(current.status)) timer = window.setTimeout(poll, 2500);
        else {
          setActivePredictionId(null);
          if (project) {
            listLayers(auth.token, project.id).then((items) => {
              setLayers(items);
              const outputIds = [...new Set([current.probability_layer_id, current.binary_layer_id, current.class_layer_id, current.vector_layer_id, ...items.filter((item) => item.metadata.prediction_id === current.id).map((item) => item.id)].filter((id): id is number => typeof id === "number"))];
              const automaticOutputs = items.filter((item) => outputIds.includes(item.id) && !isLargePredictionVector(item));
              if (automaticOutputs.length) setActiveLayerIds((active) => [...new Set([...active, ...automaticOutputs.map((item) => item.id)])]);
              const resultVector = items.find((item) => item.id === current.vector_layer_id);
              const resultToSelect = resultVector && !isLargePredictionVector(resultVector) ? resultVector : automaticOutputs.find((item) => item.id === (current.class_layer_id || current.binary_layer_id)) || automaticOutputs[0];
              if (resultToSelect) {
                setSelectedLayerId(resultToSelect.id);
                const bounds = getLayerBounds(resultToSelect);
                if (bounds) setFitBounds(bounds);
              }
              automaticOutputs.forEach((item) => {
                if (item.layer_type === "vector") loadVector(item).catch((err) => setError(err.message));
                if (item.layer_type === "raster") loadRasterPreview(item).catch((err) => setError(err.message));
              });
            }).catch((err) => setError(err.message));
          }
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "No se pudo actualizar la predicción");
          timer = window.setTimeout(poll, 4000);
        }
      }
    };
    poll();
    return () => { cancelled = true; if (timer !== undefined) window.clearTimeout(timer); };
  }, [activePredictionId, auth.token, project]);

  useEffect(() => {
    if (!activeTesseraPreparationId || !project) return;
    let cancelled = false;
    let timer: number | undefined;
    const poll = async () => {
      try {
        const current = await getJob(auth.token, activeTesseraPreparationId);
        if (cancelled) return;
        setTesseraPreparationJob((previous) => sameJobSnapshot(previous, current) ? previous : current);
        if (["queued", "running", "cancelling"].includes(current.status)) {
          timer = window.setTimeout(poll, 2500);
          return;
        }
        if (current.status === "succeeded") {
          const layerId = Number(current.parameters.result_layer_id);
          if (Number.isFinite(layerId) && layerId > 0) {
            const items = await listLayers(auth.token, project.id);
            if (cancelled) return;
            setLayers(items);
            const preparedLayer = items.find((layer) => layer.id === layerId);
            if (preparedLayer) {
              setPredictionLayerId(preparedLayer.id);
              setSelectedLayerId(preparedLayer.id);
              setActiveLayerIds((active) => [...new Set([...active, preparedLayer.id])]);
              const bounds = getLayerBounds(preparedLayer);
              if (bounds) setFitBounds(bounds);
              loadRasterPreview(preparedLayer).catch((err) => setError(err.message));
              showSuccessToast("El GeoTIFF TESSERA se agregó a las capas y quedó seleccionado. Ya puedes ejecutar la predicción.");
            } else {
              setError("La preparación terminó, pero no apareció la capa generada en el catálogo. Intenta actualizar las capas o revisa el historial TESSERA.");
            }
          } else {
            setError("La preparación terminó, pero no devolvió el identificador de la capa generada.");
          }
        }
        setActiveTesseraPreparationId((activeId) => activeId === current.id ? null : activeId);
      } catch {
        if (!cancelled) timer = window.setTimeout(poll, 5000);
      }
    };
    poll();
    return () => { cancelled = true; if (timer !== undefined) window.clearTimeout(timer); };
  }, [activeTesseraPreparationId, auth.token, project]);

  useEffect(() => {
    if (!geeJobId) return;
    let cancelled = false;
    let timer: number | undefined;
    const poll = async () => {
      try {
        const current = await getJob(auth.token, geeJobId);
        if (cancelled) return;
        setGeeJob((previous) => sameJobSnapshot(previous, current) ? previous : current);
        setGeeJobs((items) => {
          const previous = items.find((item) => item.id === current.id);
          if (sameJobSnapshot(previous, current) && items[0]?.id === current.id) return items;
          return [current, ...items.filter((item) => item.id !== current.id)].slice(0, 10);
        });
        if (["queued", "running", "cancelling"].includes(current.status)) {
          timer = window.setTimeout(poll, current.job_type === "gee_stack_drive_export" ? 10000 : 1800);
          return;
        }
        const refreshedJobs = project ? await listGeeJobs(auth.token, project.id) : [];
        if (cancelled) return;
        setGeeJobs(refreshedJobs);
        const nextActive = refreshedJobs.find((job) => ["queued", "running", "cancelling"].includes(job.status)) || null;
        setGeeJob(nextActive || current);
        setGeeJobId(nextActive?.id || null);
        if (current.status === "failed") {
          setError(current.error_message || "No se pudo completar la operación GEE");
        }
        if (current.status === "succeeded" && project) {
          if (current.job_type === "gee_stack_drive_export") return;
          const newDatasetId = Number(current.parameters.dataset_id || 0);
          if (newDatasetId) {
            const items = await listDatasets(auth.token, project.id);
            setDatasets(items);
            setTrainingDatasetId(newDatasetId);
            return;
          }
          const newLayerId = Number(current.parameters.layer_id || 0);
          const items = await listLayers(auth.token, project.id);
          setLayers(items);
          const created = items.find((item) => item.id === newLayerId) || items[0];
          if (created) {
            setSelectedLayerId(created.id);
            setActiveLayerIds((active) => [...new Set([...active, created.id])]);
            const bounds = created.metadata.bounds;
            if (Array.isArray(bounds) && bounds.length === 4) setFitBounds([[Number(bounds[1]), Number(bounds[0])], [Number(bounds[3]), Number(bounds[2])]]);
            await loadRasterPreview(created);
          }
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "No se pudo actualizar la operación GEE");
          timer = window.setTimeout(poll, 4000);
        }
      }
    };
    poll();
    return () => { cancelled = true; if (timer !== undefined) window.clearTimeout(timer); };
  }, [geeJobId, auth.token, project]);

  async function handleCreateProject(event: FormEvent) {
    event.preventDefault();
    try {
      const created = await createProject(auth.token, { name: projectName, description: projectDescription });
      setProjects((current) => [created, ...current]); setProject(created); setShowProjectForm(false); setProjectName(""); setProjectDescription("");
    } catch (err) { setError(err instanceof Error ? err.message : "No se pudo crear el proyecto"); }
  }

  async function addUploadedLayer(created: Layer, geeSource: "layer" | "drawn" = "layer") {
    setLayers((current) => [created, ...current]); setActiveLayerIds((current) => [...current, created.id]); setSelectedLayerId(created.id);
    if (created.layer_type === "vector") {
      if (geeSource === "drawn") { setGeeDrawnLayerId(created.id); setGeeStackSourceType("drawn"); setGeeStackBufferM("0"); }
      else if (!isGeeAoiLayer(created)) { setGeeLayerId(created.id); setGeeStackLayerId(created.id); setGeeSourceType("layer"); }
    }
    setLayerOrderIds((current) => [created.id, ...current.filter((id) => id !== created.id)]);
    if (created.layer_type === "raster") setPredictionLayerId(created.id);
    const bounds = getLayerBounds(created);
    if (bounds) setFitBounds(bounds);
    if (created.layer_type === "vector") await loadVector(created);
    if (created.layer_type === "raster") await loadRasterPreview(created);
  }

  async function handleUpload(event: ChangeEvent<HTMLInputElement>) {
    const input = event.currentTarget;
    const file = input.files?.[0];
    // Reset immediately so the same file can be selected again after a failed
    // validation or after replacing an existing raster.
    input.value = "";
    if (!file || !project) return;
    setUploadBusy(true); setError("");
    try {
      const created = await uploadLayer(auth.token, project.id, file);
      await addUploadedLayer(created);
    } catch (err) { setError(err instanceof Error ? err.message : "No se pudo cargar la capa"); }
    finally { setUploadBusy(false); }
  }

  async function handleRasterUpload(event: ChangeEvent<HTMLInputElement>) {
    const input = event.currentTarget;
    const file = input.files?.[0];
    input.value = "";
    if (!file || !project) return;
    if (!/\.(tif|tiff)$/i.test(file.name)) {
      setError("Selecciona un GeoTIFF (.tif o .tiff). Para varias teselas, utiliza la opción de mosaico ZIP.");
      return;
    }
    setUploadBusy(true); setError("");
    try {
      const created = await uploadLayer(auth.token, project.id, file);
      await addUploadedLayer(created);
    } catch (err) { setError(err instanceof Error ? err.message : "No se pudo cargar el GeoTIFF"); }
    finally { setUploadBusy(false); }
  }

  async function handleMosaicUpload(event: ChangeEvent<HTMLInputElement>) {
    const input = event.currentTarget;
    const file = input.files?.[0];
    input.value = "";
    if (!file || !project) return;
    if (!/\.zip$/i.test(file.name)) { setMosaicUploadError("Selecciona un ZIP con las teselas GeoTIFF de una misma exportación."); return; }
    setUploadBusy(true); setMosaicUploadBusy(true); setMosaicUploadError(""); setError("");
    try {
      const created = await uploadMosaic(auth.token, project.id, file);
      await addUploadedLayer(created);
    } catch (err) {
      setMosaicUploadError(err instanceof Error ? err.message : "No se pudo cargar el mosaico GeoTIFF");
    }
    finally { setUploadBusy(false); setMosaicUploadBusy(false); }
  }

  async function handleDatasetUpload(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file || !project) return;
    setDatasetUploadBusy(true); setError("");
    try {
      const created = await uploadDataset(auth.token, project.id, file, targetColumn);
      setDatasets((current) => [created, ...current]);
      if (!trainingDatasetId) setTrainingDatasetId(created.id);
    } catch (err) { setError(err instanceof Error ? err.message : "No se pudo cargar el dataset"); }
    finally { setDatasetUploadBusy(false); event.target.value = ""; }
  }

  async function handleDatasetDownload(dataset: Dataset) {
    if (!project || datasetDownloadBusyId !== null) return;
    setDatasetDownloadBusyId(dataset.id);
    setError("");
    try {
      const blob = await downloadDataset(auth.token, project.id, dataset.id);
      const objectUrl = URL.createObjectURL(blob);
      const link = document.createElement("a");
      const safeName = dataset.name.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^\.+|\.+$/g, "") || `dataset-${dataset.id}`;
      link.href = objectUrl;
      link.download = /\.csv$/i.test(safeName) ? safeName : `${safeName}.csv`;
      document.body.append(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
    } catch (err) {
      setError(err instanceof Error ? err.message : "No se pudo descargar el CSV");
    } finally {
      setDatasetDownloadBusyId(null);
    }
  }

  function openDatasetRename(dataset: Dataset) {
    setDatasetRenameName(dataset.name);
    setDatasetRenameError("");
    setDatasetRenameTarget(dataset);
  }

  async function handleRenameDataset(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!project || !datasetRenameTarget) return;
    const name = datasetRenameName.trim();
    if (!name || name.length > 180) {
      setDatasetRenameError("Escribe un nombre de hasta 180 caracteres.");
      return;
    }
    if (name === datasetRenameTarget.name) {
      setDatasetRenameTarget(null);
      return;
    }
    setRenamingDatasetId(datasetRenameTarget.id);
    setDatasetRenameError("");
    try {
      const updated = await renameDataset(auth.token, project.id, datasetRenameTarget.id, name);
      setDatasets((current) => current.map((dataset) => dataset.id === updated.id ? updated : dataset));
      setDatasetRenameTarget(null);
    } catch (err) {
      setDatasetRenameError(err instanceof Error ? err.message : "No se pudo cambiar el nombre del dataset.");
    } finally {
      setRenamingDatasetId(null);
    }
  }

  async function handleModelUpload(event: ChangeEvent<HTMLInputElement>) {
    const input = event.currentTarget;
    const file = input.files?.[0];
    input.value = "";
    if (!file || !project) return;
    setModelUploadBusy(true); setError("");
    try {
      const created = await uploadModelArtifact(auth.token, project.id, file);
      setImportedModels((items) => [created, ...items.filter((item) => item.id !== created.id)]);
      setPredictionModelSelection(`artifact:${created.id}`);
      setPredictionThreshold(String(created.threshold));
    } catch (err) { setError(err instanceof Error ? err.message : "No se pudo importar el modelo"); }
    finally { setModelUploadBusy(false); }
  }

  async function handleCreateModelEvaluation(event: FormEvent) {
    event.preventDefault();
    if (!project || !evaluationPredictionId || !evaluationReferenceLayerId || !evaluationIndependent) return;
    if (!eligibleEvaluationPredictions.some((item) => item.id === evaluationPredictionId)) { setError("La evaluación espacial disponible requiere una predicción binaria con capa de probabilidad."); return; }
    const labelField = evaluationLabelField.trim();
    const positiveLabel = evaluationPositiveLabel.trim();
    const negativeLabel = evaluationNegativeMode === "explicit" ? evaluationNegativeLabel.trim() : null;
    if (!labelField || !positiveLabel || (evaluationNegativeMode === "explicit" && !negativeLabel)) {
      setError("Completa el campo, la etiqueta positiva y la negativa, o elige agrupar las demás clases.");
      return;
    }
    if (evaluationNegativeMode === "explicit" && positiveLabel === negativeLabel) {
      setError("Las etiquetas positiva y negativa deben ser distintas.");
      return;
    }
    setEvaluationBusy(true); setError("");
    try {
      const created = await createModelEvaluation(auth.token, project.id, {
        prediction_id: evaluationPredictionId,
        reference_layer_id: evaluationReferenceLayerId,
        label_field: labelField,
        positive_label: positiveLabel,
        negative_label: negativeLabel,
        all_other_labels_negative: evaluationNegativeMode === "other",
        labels_independent: evaluationIndependent,
      });
      setEvaluationJobs((items) => [created, ...items.filter((item) => item.id !== created.id)].slice(0, 25));
    } catch (err) { setError(err instanceof Error ? err.message : "No se pudo iniciar la validación espacial"); }
    finally { setEvaluationBusy(false); }
  }

  async function confirmDeleteModelEvaluation() {
    const target = evaluationDeleteTarget;
    if (!target || !project) return;
    setEvaluationDeletingId(target.id);
    setError("");
    try {
      await deleteModelEvaluation(auth.token, project.id, target.id);
      setEvaluationJobs((items) => items.filter((item) => item.id !== target.id));
      setEvaluationDeleteTarget(null);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : err instanceof Error ? err.message : "No se pudo eliminar el registro de evaluación");
    } finally {
      setEvaluationDeletingId(null);
    }
  }

  async function handleTraining(event: FormEvent) {
    event.preventDefault();
    if (!project || !trainingDatasetId) return;
    setTrainingBusy(true); setError("");
    try {
      const classes = [...new Set([...selectedClasses, ...selectedClassesText.split(",").map((label) => label.trim()).filter(Boolean)])];
      if (classificationMode === "multiclass" && classes.length === 1) { setError("Selecciona al menos dos clases o deja la selección vacía para usar todas."); return; }
      const created = await createTraining(auth.token, project.id, {
        dataset_id: trainingDatasetId,
        algorithm_id: trainingAlgorithm,
        classification_mode: classificationMode,
        ...(classificationMode === "multiclass" && selectedTrainingTarget ? { target_column: selectedTrainingTarget } : {}),
        ...(classificationMode === "multiclass" && classes.length ? { selected_classes: classes } : {}),
        test_size: 0.3,
        auto_tune: true,
        cv_folds: trainingPreset === "efficient" ? 3 : 5,
        search_iterations: trainingPreset === "efficient" ? 8 : 20,
        optimize_threshold: classificationMode === "binary",
        tuning_metric: "f1",
        hyperparams: { random_state: 42 },
      });
      setExperiments((current) => [created, ...current]);
      setActiveExperimentIds((current) => [...new Set([created.id, ...current])]);
      if (classificationMode === "multiclass" && created.parameters.classification_mode !== "multiclass") setError("El servidor no confirmó el modo multiclase. El trabajo fue creado, pero no se debe asumir que usará multiclase; revisa su configuración.");
      else if (classificationMode === "multiclass" && classes.length && (!Array.isArray(created.parameters.selected_classes) || classes.length !== created.parameters.selected_classes.length || !classes.every((label) => (created.parameters.selected_classes as unknown[]).includes(label)))) setError("El servidor no confirmó la selección de clases. El trabajo fue creado; revisa su configuración antes de utilizar el modelo.");
    } catch (err) { setError(err instanceof Error ? err.message : "No se pudo iniciar el entrenamiento"); }
    finally { setTrainingBusy(false); }
  }

  async function handleCancelTraining(experiment: Experiment) {
    if (!project || !["queued", "running"].includes(experiment.status) || trainingCancelBusyId) return;
    setTrainingCancelBusyId(experiment.id);
    setError("");
    try {
      const updated = await cancelTraining(auth.token, project.id, experiment.id);
      setExperiments((items) => items.map((item) => item.id === updated.id ? updated : item));
      setTrainingJobs((items) => {
        const previous = items[updated.job_id];
        return previous ? { ...items, [updated.job_id]: { ...previous, status: updated.status, parameters: { ...previous.parameters, stage: updated.status === "cancelled" ? "Entrenamiento cancelado" : "Cancelando entrenamiento" } } } : items;
      });
      if (updated.status === "cancelling") setActiveExperimentIds((items) => [...new Set([...items, updated.id])]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "No se pudo cancelar el entrenamiento");
    } finally {
      setTrainingCancelBusyId(null);
    }
  }

  async function handleGeeCredentials(event: ChangeEvent<HTMLInputElement>) {
    const input = event.currentTarget;
    const file = input.files?.[0];
    input.value = "";
    if (!file || !project) return;
    setGeeBusy(true); setError("");
    try {
      const status = await uploadGeeCredentials(auth.token, project.id, geeProjectId, file);
      setGeeStatus(status);
      setGeeCredentialMode("service");
      setGeeAssetInfo(null);
      if (status.message && status.status !== "connected") setError(status.message);
    } catch (err) { setError(err instanceof Error ? err.message : "No se pudieron guardar las credenciales GEE"); }
    finally { setGeeBusy(false); }
  }

  async function handleGeeTest() {
    if (!project) return;
    setGeeBusy(true); setError("");
    try {
      const status = await testGeeConnection(auth.token, project.id, "service");
      setGeeStatus(status);
    } catch (err) { setError(err instanceof Error ? err.message : "No se pudo probar la conexión GEE"); }
    finally { setGeeBusy(false); }
  }

  async function handleGeeConnectDrive() {
    if (!project || !geeProjectId.trim()) return;
    setGeeBusy(true); setError("");
    try {
      const result = await startGeeDriveAuthorization(auth.token, project.id, geeProjectId.trim());
      sessionStorage.setItem("gee_oauth_project", String(project.id));
      window.location.assign(result.authorization_url);
    } catch (err) { setError(err instanceof Error ? err.message : "No se pudo iniciar la conexión Google"); setGeeBusy(false); }
  }

  async function handleGeeDisconnectDrive() {
    if (!project) return;
    setGeeBusy(true); setError("");
    try {
      await disconnectGeeDrive(auth.token, project.id);
      setGeeDriveStatus(await getGeeDriveStatus(auth.token, project.id));
      setGeeStatus(await getGeeStatus(auth.token, project.id));
    } catch (err) { setError(err instanceof Error ? err.message : "No se pudo desconectar Google"); }
    finally { setGeeBusy(false); }
  }

  async function handleGeeAssetInspect() {
    if (!project || !geeAssetId.trim()) return;
    setGeeAssetBusy(true); setError("");
    try {
      const asset = await inspectGeeAsset(auth.token, project.id, geeAssetId.trim(), geeCredentialMode);
      setGeeAssetInfo(asset);
      if (asset.bounds && asset.bounds.length === 4) setFitBounds([[asset.bounds[1], asset.bounds[0]], [asset.bounds[3], asset.bounds[2]]]);
    } catch (err) { setError(err instanceof Error ? err.message : "No se pudo consultar el asset GEE"); }
    finally { setGeeAssetBusy(false); }
  }

  async function handleGeeStackAssetInspect() {
    if (!project || !geeStackAssetId.trim()) return;
    setGeeStackAssetBusy(true); setError("");
    try {
      const asset = await inspectGeeAsset(auth.token, project.id, geeStackAssetId.trim(), geeCredentialMode);
      setGeeStackAssetInfo(asset);
      if (asset.bounds && asset.bounds.length === 4) setFitBounds([[asset.bounds[1], asset.bounds[0]], [asset.bounds[3], asset.bounds[2]]]);
    } catch (err) { setError(err instanceof Error ? err.message : "No se pudo consultar el asset GEE"); }
    finally { setGeeStackAssetBusy(false); }
  }

  async function handleGeeStack(event: FormEvent) {
    event.preventDefault();
    const sourceLayerId = geeStackSourceType === "drawn" ? geeDrawnLayerId : geeStackLayerId;
    const sourceLayerReady = sourceLayerId !== null && layers.some((layer) => layer.id === sourceLayerId && (geeStackSourceType === "drawn" ? isGeeAoiLayer(layer) : layer.layer_type === "vector" && !isGeeAoiLayer(layer)));
    const bufferMeters = Number(geeStackBufferM);
    if (!Number.isInteger(bufferMeters) || bufferMeters < 0 || bufferMeters > 10000) {
      setError("El buffer debe ser un número entero entre 0 y 10.000 metros.");
      return;
    }
    if (!project || (geeStackSourceType === "drawn" && aoiDrawMode !== "idle") || (geeStackSourceType === "asset" ? !geeStackAssetId.trim() : !sourceLayerReady)) return;
    setGeeBusy(true); setError("");
    try {
      const payload = {
        ...(geeStackSourceType === "asset" ? { asset_id: geeStackAssetId.trim() } : { layer_id: sourceLayerId! }),
        reference_year: Number(geeImageYear),
        export_mode: geeImageExportMode,
        buffer_m: bufferMeters,
        feature_contract: geeStackFeatureContract,
        feature_suffix: "23",
        cloud_filter: Number(geeImageCloudFilter),
        scale: Number(geeImageScale),
      };
      const fingerprint = JSON.stringify({ project_id: project.id, google_email: geeDriveStatus?.google_email, gee_project_id: geeProjectId, ...payload });
      const attemptStorageKey = `geocrop:gee-drive-export:${auth.user.id}:${project.id}`;
      let attempt = driveExportAttemptRef.current;
      if (attempt?.fingerprint !== fingerprint) {
        try {
          const stored = JSON.parse(sessionStorage.getItem(attemptStorageKey) || "null") as { fingerprint?: string; key?: string } | null;
          if (stored?.fingerprint === fingerprint && typeof stored.key === "string") attempt = { fingerprint, key: stored.key };
        } catch { /* Continue with an in-memory idempotency key if storage is unavailable. */ }
        if (attempt?.fingerprint !== fingerprint) attempt = { fingerprint, key: crypto.randomUUID() };
        driveExportAttemptRef.current = attempt;
        try { sessionStorage.setItem(attemptStorageKey, JSON.stringify(attempt)); } catch { /* Session storage is optional. */ }
      }
      const job = await createGeeDriveExport(auth.token, project.id, payload, attempt.key);
      try { sessionStorage.removeItem(attemptStorageKey); } catch { /* The completed request is still usable without storage. */ }
      driveExportAttemptRef.current = null;
      setGeeJob(job); setGeeJobs((items) => [job, ...items.filter((item) => item.id !== job.id)].slice(0, 10)); setGeeJobId(job.id);
      if (geeStackFeatureContract !== DEFAULT_FEATURE_CONTRACT && job.parameters.feature_contract !== geeStackFeatureContract) setError("El servidor no confirmó el perfil Sentinel-2 + Sentinel-1 para esta exportación. Revisa el trabajo antes de usar la imagen.");
      else if ((Number(geeImageCloudFilter) !== 30 && job.parameters.cloud_filter !== Number(geeImageCloudFilter)) || (Number(geeImageScale) !== 10 && job.parameters.scale !== Number(geeImageScale))) setError("El servidor no confirmó el filtro de nubes o la resolución solicitados. Revisa el trabajo antes de usar la imagen.");
    } catch (err) { setError(err instanceof Error ? err.message : "No se pudo iniciar la exportación a Drive"); }
    finally { setGeeBusy(false); }
  }

  async function handleGeeDataset(event?: FormEvent) {
    event?.preventDefault();
    if (!project || (geeSourceType === "layer" ? !geeLayerId || !layers.some((layer) => layer.id === geeLayerId && layer.layer_type === "vector" && !isGeeAoiLayer(layer)) : !geeAssetId.trim())) return;
    const tesseraProfile = isTesseraDatasetFeatureContract(geeDatasetFeatureContract);
    if (tesseraProfile && !geeTesseraCoordinateConsent) return;
    setGeeBusy(true); setError("");
    try {
      const source = {
        ...(geeSourceType === "layer" ? { layer_id: geeLayerId! } : { asset_id: geeAssetId.trim() }),
        cloud_filter: Number(geeCloudFilter),
        scale: Number(geeScale),
        points_per_feature: Number(geePointsPerFeature),
        label_property: geeLabelProperty.trim(),
        positive_label: geePositiveLabel.trim(),
        credential_mode: geeCredentialMode,
      };
      let job: Job;
      if (tesseraProfile) {
        setGeeTesseraCoordinateConsent(false);
        job = await createTesseraDataset(auth.token, project.id, {
          ...source,
          feature_contract: geeDatasetFeatureContract,
          classification_mode: geeTesseraClassificationMode,
          reference_year: 2024,
          feature_suffix: "23",
          allow_coordinate_transfer: true,
        });
      } else {
        job = await createGeeDataset(auth.token, project.id, {
          ...source,
          reference_year: Number(geeReferenceYear),
          feature_suffix: "23",
          feature_contract: geeDatasetFeatureContract,
        });
      }
      setGeeJob(job); setGeeJobs((items) => [job, ...items.filter((item) => item.id !== job.id)].slice(0, 10)); setGeeJobId(job.id);
      if (!tesseraProfile && geeDatasetFeatureContract !== DEFAULT_FEATURE_CONTRACT && job.parameters.feature_contract !== geeDatasetFeatureContract) setError("El servidor no confirmó el perfil Sentinel-2 + Sentinel-1 para este dataset. Revisa el trabajo antes de entrenar.");
    } catch (err) { setError(err instanceof Error ? err.message : "No se pudo iniciar la creación del dataset"); }
    finally { setGeeBusy(false); }
  }

  async function handleCancelGeeJob(job: Job) {
    if (!project || !["queued", "running", "cancelling"].includes(job.status)) return;
    setGeeCancelBusyId(job.id);
    setError("");
    try {
      const updated = await cancelGeeJob(auth.token, job.id);
      setGeeJob(updated);
      setGeeJobs((items) => [updated, ...items.filter((item) => item.id !== updated.id)].slice(0, 10));
      if (["queued", "running", "cancelling"].includes(updated.status)) {
        setGeeJobId(updated.id);
      } else {
        const refreshedJobs = await listGeeJobs(auth.token, project.id);
        setGeeJobs(refreshedJobs);
        const nextActive = refreshedJobs.find((item) => ["queued", "running", "cancelling"].includes(item.status)) || null;
        setGeeJob(nextActive || updated);
        setGeeJobId(nextActive?.id || null);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "No se pudo cancelar la operación GEE");
    } finally {
      setGeeCancelBusyId(null);
    }
  }

  async function handlePrediction(event: FormEvent) {
    event.preventDefault();
    if (!project || !predictionLayerId || !predictionModelSelection || predictions.some((item) => ["queued", "running", "cancelling"].includes(item.status))) return;
    const threshold = Number(predictionThreshold);
    if (!selectedPredictionIsMulticlass && (!Number.isFinite(threshold) || threshold < 0 || threshold > 1)) {
      setError("El umbral debe estar entre 0 y 1.");
      return;
    }
    setPredictionBusy(true); setError("");
    try {
      const [kind, id] = predictionModelSelection.split(":", 2);
      const modelInput = kind === "artifact" ? { model_artifact_id: id } : { experiment_id: id };
      const created = await createPrediction(auth.token, project.id, { input_layer_id: predictionLayerId, ...modelInput, ...(!selectedPredictionIsMulticlass ? { threshold } : {}) });
      setPredictions((current) => [created, ...current]);
      setPredictionJob(null);
      setActivePredictionId(created.id);
    } catch (err) { setError(err instanceof Error ? err.message : "No se pudo iniciar la predicción"); }
    finally { setPredictionBusy(false); }
  }

  async function handleTesseraPreparation() {
    if (
      !project || !predictionLayerId || !selectedPredictionArtifactId || !tesseraModelSelected
      || !tesseraCoordinateConsent || tesseraPreparationBusy
      || ["queued", "running", "cancelling"].includes(tesseraPreparationJob?.status || "")
    ) return;
    setTesseraPreparationBusy(true);
    setError("");
    try {
      const job = await createTesseraPreparation(auth.token, project.id, {
        input_layer_id: predictionLayerId,
        model_artifact_id: selectedPredictionArtifactId,
        allow_coordinate_transfer: true,
      });
      setTesseraPreparationJob(job);
      setActiveTesseraPreparationId(job.id);
      setTesseraCoordinateConsent(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "No se pudo iniciar la preparación TESSERA");
    } finally {
      setTesseraPreparationBusy(false);
    }
  }

  async function handleCancelTesseraPreparation() {
    if (!tesseraPreparationJob || !["queued", "running", "cancelling"].includes(tesseraPreparationJob.status) || tesseraCancelBusy) return;
    setTesseraCancelBusy(true);
    setError("");
    try {
      const updated = await cancelJob(auth.token, tesseraPreparationJob.id);
      setTesseraPreparationJob(updated);
      if (!["queued", "running", "cancelling"].includes(updated.status)) setActiveTesseraPreparationId(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "No se pudo cancelar la preparación TESSERA");
    } finally {
      setTesseraCancelBusy(false);
    }
  }

  async function handleCancelPrediction() {
    const currentPrediction = predictions[0] || null;
    if (!auth || !currentPrediction || !["queued", "running"].includes(currentPrediction.status) || predictionCancelBusy) return;
    setPredictionCancelBusy(true);
    setError("");
    try {
      const updated = await cancelPrediction(auth.token, currentPrediction.id);
      setPredictions((items) => items.map((item) => item.id === updated.id ? updated : item));
      setPredictionJob((job) => job?.id === updated.job_id
        ? { ...job, status: "cancelling", parameters: { ...job.parameters, stage: "Cancelación solicitada; GeoCrop se detendrá en el siguiente punto seguro" } }
        : job);
      setActivePredictionId(updated.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : "No se pudo cancelar la predicción");
    } finally {
      setPredictionCancelBusy(false);
    }
  }

  async function confirmDeletePrediction() {
    const target = predictionDeleteTarget;
    if (!target || !project) return;
    setPredictionDeleting(true);
    setError("");
    try {
      await deletePrediction(auth.token, target.id);
      const outputIds = new Set([
        target.probability_layer_id,
        target.binary_layer_id,
        target.class_layer_id,
        target.vector_layer_id,
        ...layers.filter((layer) => layer.metadata.prediction_id === target.id).map((layer) => layer.id),
      ].filter((id): id is number => typeof id === "number"));
      setPredictions((items) => items.filter((item) => item.id !== target.id));
      setLayers((items) => items.filter((layer) => !outputIds.has(layer.id)));
      setLayerOrderIds((items) => items.filter((id) => !outputIds.has(id)));
      setActiveLayerIds((items) => items.filter((id) => !outputIds.has(id)));
      setGeojson((items) => { const next = { ...items }; outputIds.forEach((id) => delete next[id]); return next; });
      setRasterPreviews((items) => { const next = { ...items }; outputIds.forEach((id) => { if (next[id]) URL.revokeObjectURL(next[id]); delete next[id]; }); return next; });
      setHighResolutionLayerIds((items) => items.filter((id) => !outputIds.has(id)));
      setRasterAppliedBands((items) => { const next = { ...items }; outputIds.forEach((id) => delete next[id]); return next; });
      if (selectedLayerId !== null && outputIds.has(selectedLayerId)) setSelectedLayerId(null);
      if (evaluationPredictionId === target.id) setEvaluationPredictionId("");
      if (activePredictionId === target.id) setActivePredictionId(null);
      setPredictionDeleteTarget(null);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : err instanceof Error ? err.message : "No se pudo eliminar la predicción");
    } finally {
      setPredictionDeleting(false);
    }
  }

  function openLayerPicker() {
    if (!project) {
      setShowProjectForm(true);
      return;
    }
    layerInputRef.current?.click();
  }

  function beginAoiDrawing() {
    if (!project) { setShowProjectForm(true); return; }
    setActiveMapTool(null);
    setGeeStackSourceType("drawn");
    setGeeStackBufferM("0");
    setAoiVertices([]);
    setAoiLatitude("");
    setAoiLongitude("");
    setAoiDrawMode("drawing");
    setError("");
  }

  function addAoiVertex([lat, lng]: AoiVertex) {
    if (!Number.isFinite(lat) || !Number.isFinite(lng) || Math.abs(lat) > 90 || Math.abs(lng) > 180) {
      setError("El punto está fuera de WGS84 (latitud ±90°, longitud ±180°). Acerca el mapa a la zona de interés.");
      return;
    }
    setAoiVertices((current) => current.length && current[current.length - 1][0] === lat && current[current.length - 1][1] === lng ? current : [...current, [lat, lng]]);
    setError("");
  }

  function addAoiVertexFromCoordinates() {
    if (!aoiLatitude.trim() || !aoiLongitude.trim()) {
      setError("Indica la latitud y la longitud del vértice.");
      return;
    }
    const latitude = Number(aoiLatitude);
    const longitude = Number(aoiLongitude);
    if (!Number.isFinite(latitude) || !Number.isFinite(longitude) || Math.abs(latitude) > 90 || Math.abs(longitude) > 180) {
      setError("Usa latitud entre −90 y 90 y longitud entre −180 y 180 grados.");
      return;
    }
    addAoiVertex([latitude, longitude]);
    setAoiLatitude("");
    setAoiLongitude("");
  }

  function closeAoiDrawing() {
    const problem = validateAoi(aoiVertices);
    if (problem) { setError(problem); return; }
    setAoiDrawMode("closed");
    setError("");
  }

  async function uploadDrawnAoi() {
    if (!project || aoiDrawMode !== "closed") return;
    const problem = validateAoi(aoiVertices);
    if (problem) { setError(problem); return; }
    const ring = aoiVertices.map(([lat, lng]) => [lng, lat]);
    const aoiGeojson = {
      type: "FeatureCollection",
      features: [{ type: "Feature", properties: {}, geometry: { type: "Polygon", coordinates: [[...ring, ring[0]]] } }],
    };
    const file = new File([JSON.stringify(aoiGeojson)], `gee-aoi-${crypto.randomUUID()}.geojson`, { type: "application/geo+json" });
    setAoiUploadBusy(true); setUploadBusy(true); setError("");
    try {
      const created = await uploadLayer(auth.token, project.id, file);
      await addUploadedLayer(created, "drawn");
      setAoiVertices([]);
      setAoiDrawMode("idle");
    } catch (err) { setError(err instanceof Error ? err.message : "No se pudo guardar el AOI como capa GeoJSON"); }
    finally { setAoiUploadBusy(false); setUploadBusy(false); }
  }

  function openMosaicPicker() {
    if (!project) { setShowProjectForm(true); return; }
    mosaicInputRef.current?.click();
  }

  function openRasterPicker() {
    if (!project) { setShowProjectForm(true); return; }
    rasterInputRef.current?.click();
  }

  function openDatasetPicker() {
    if (!project) {
      setShowProjectForm(true);
      return;
    }
    datasetInputRef.current?.click();
  }

  async function loadVector(layer: Layer) {
    if (isViewportVector(layer)) return;
    if (geojson[layer.id]) return;
    const pending = pendingVectorLoads.current.get(layer.id);
    if (pending) return pending;
    const epoch = layerLoadEpoch.current;
    const request = (async () => {
      const response = await fetch(layerUrl(layer), { headers: { Authorization: `Bearer ${auth.token}` } });
      if (!response.ok) throw new Error("No se pudo leer el GeoJSON");
      const payload = await response.json();
      if (epoch === layerLoadEpoch.current) {
        setGeojson((current) => epoch === layerLoadEpoch.current ? { ...current, [layer.id]: payload } : current);
      }
    })();
    pendingVectorLoads.current.set(layer.id, request);
    try { await request; }
    finally { if (pendingVectorLoads.current.get(layer.id) === request) pendingVectorLoads.current.delete(layer.id); }
  }

  async function loadRasterPreview(layer: Layer, bands?: number[], force = false) {
    if (!layer.preview_url || (!force && rasterPreviews[layer.id])) return;
    const epoch = layerLoadEpoch.current;
    const response = await fetch(layerUrl(layer, true, bands), { headers: { Authorization: `Bearer ${auth.token}` } });
    if (!response.ok) throw new Error("No se pudo leer el preview raster");
    const blob = await response.blob();
    if (epoch !== layerLoadEpoch.current) return;
    const nextPreview = URL.createObjectURL(blob);
    setRasterPreviews((current) => {
      if (epoch !== layerLoadEpoch.current) {
        URL.revokeObjectURL(nextPreview);
        return current;
      }
      if (current[layer.id]) URL.revokeObjectURL(current[layer.id]);
      return { ...current, [layer.id]: nextPreview };
    });
  }

  async function applyRasterPreviewBands(layer: Layer, bands: number[]) {
    if (bands.length !== 3 || bands.some((band) => !Number.isInteger(band) || band < 1)) return;
    setPreviewBusyLayerId(layer.id);
    setError("");
    try {
      await loadRasterPreview(layer, bands, true);
      setPreviewBandSelections((current) => ({ ...current, [layer.id]: bands }));
      setRasterAppliedBands((current) => ({ ...current, [layer.id]: bands }));
    } catch (err) {
      setError(err instanceof Error ? err.message : "No se pudo actualizar la composición RGB");
    } finally {
      setPreviewBusyLayerId(null);
    }
  }

  function openLayerRename(layer: Layer) {
    setLayerRenameName(layer.name);
    setLayerRenameError("");
    setLayerRenameTarget(layer);
  }

  async function handleRenameLayer(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!layerRenameTarget) return;
    const name = layerRenameName.trim();
    if (!name) {
      setLayerRenameError("Escribe un nombre para la capa.");
      return;
    }
    if (name.length > 180) {
      setLayerRenameError("El nombre no puede superar los 180 caracteres.");
      return;
    }
    if (name === layerRenameTarget.name) {
      setLayerRenameTarget(null);
      return;
    }

    setRenamingLayerId(layerRenameTarget.id);
    setLayerRenameError("");
    try {
      const updated = await renameLayer(auth.token, layerRenameTarget.id, name);
      setLayers((current) => current.map((layer) => layer.id === updated.id ? updated : layer));
      setSelectedMapFeature((current) => current?.layer.id === updated.id ? { ...current, layer: updated } : current);
      setLayerRenameTarget(null);
    } catch (err) {
      setLayerRenameError(err instanceof ApiError ? err.message : err instanceof Error ? err.message : "No se pudo cambiar el nombre de la capa.");
    } finally {
      setRenamingLayerId(null);
    }
  }

  async function confirmDeleteLayer() {
    if (!layerDeleteTarget?.length) return;
    const targets = layerDeleteTarget;
    const targetIds = targets.map((layer) => layer.id);
    setRemovingLayerId(targetIds[0]);
    setError("");
    try {
      await deleteLayers(auth.token, targetIds);
      for (const targetId of targetIds) {
        const preview = rasterPreviews[targetId];
        if (preview) URL.revokeObjectURL(preview);
      }
      setLayers((current) => current.filter((layer) => !targetIds.includes(layer.id)));
      setLayerOrderIds((current) => current.filter((id) => !targetIds.includes(id)));
      setActiveLayerIds((current) => current.filter((id) => !targetIds.includes(id)));
      setGeojson((current) => { const next = { ...current }; targetIds.forEach((id) => delete next[id]); return next; });
      setRasterPreviews((current) => { const next = { ...current }; targetIds.forEach((id) => delete next[id]); return next; });
      setHighResolutionLayerIds((current) => current.filter((id) => !targetIds.includes(id)));
      setRasterAppliedBands((current) => { const next = { ...current }; targetIds.forEach((id) => delete next[id]); return next; });
      setPreviewBandSelections((current) => { const next = { ...current }; targetIds.forEach((id) => delete next[id]); return next; });
      if (selectedLayerId !== null && targetIds.includes(selectedLayerId)) setSelectedLayerId(null);
      if (predictionLayerId !== null && targetIds.includes(predictionLayerId)) setPredictionLayerId(null);
      setGeeLayerId((current) => current !== null && targetIds.includes(current) ? null : current);
      setGeeDrawnLayerId((current) => current !== null && targetIds.includes(current) ? null : current);
      setSelectedForRemovalIds((current) => current.filter((id) => !targetIds.includes(id)));
      setLayerSelectionMode(false);
      setLayerDeleteTarget(null);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : err instanceof Error ? err.message : "No se pudo eliminar la capa");
    } finally {
      setRemovingLayerId(null);
    }
  }

  async function confirmDeleteResource() {
    if (!resourceDeleteTarget || !project) return;
    const target = resourceDeleteTarget;
    setResourceDeleting(true);
    setError("");
    try {
      if (target.kind === "dataset") {
        await deleteDataset(auth.token, project.id, target.dataset.id);
        const remaining = datasets.filter((dataset) => dataset.id !== target.dataset.id);
        setDatasets(remaining);
        if (trainingDatasetId === target.dataset.id) setTrainingDatasetId(remaining[0]?.id ?? null);
      } else if (target.kind === "experiment") {
        await deleteExperiment(auth.token, project.id, target.experiment.id);
        setExperiments((items) => items.filter((experiment) => experiment.id !== target.experiment.id));
        setActiveExperimentIds((current) => current.filter((id) => id !== target.experiment.id));
        if (predictionModelSelection === `experiment:${target.experiment.id}`) setPredictionModelSelection(null);
      } else {
        await deleteImportedModel(auth.token, project.id, target.model.id);
        setImportedModels((items) => items.filter((model) => model.id !== target.model.id));
        if (predictionModelSelection === `artifact:${target.model.id}`) setPredictionModelSelection(null);
      }
      setResourceDeleteTarget(null);
    } catch (err) {
      setResourceDeleteTarget(null);
      setError(err instanceof ApiError ? err.message : err instanceof Error ? err.message : "No se pudo eliminar el recurso");
    } finally {
      setResourceDeleting(false);
    }
  }

  function toggleLayerSelectionMode() {
    setLayerSelectionMode((current) => !current);
    setSelectedForRemovalIds([]);
  }

  function toggleLayerForRemoval(layer: Layer) {
    setSelectedForRemovalIds((current) => current.includes(layer.id)
      ? current.filter((id) => id !== layer.id)
      : [...current, layer.id]);
  }

  function selectVisibleLayers(layerIds: number[]) {
    setSelectedForRemovalIds((current) => {
      const selectedVisible = layerIds.every((id) => current.includes(id));
      return selectedVisible
        ? current.filter((id) => !layerIds.includes(id))
        : [...new Set([...current, ...layerIds])];
    });
  }

  function confirmLayersForRemoval(targets: Layer[]) {
    if (targets.length) setLayerDeleteTarget(targets);
  }

  function toggleLayer(layer: Layer) {
    const isActive = activeLayerIds.includes(layer.id);
    setActiveLayerIds((current) => isActive ? current.filter((id) => id !== layer.id) : [...current, layer.id]);
    if (!isActive) {
      const bounds = getLayerBounds(layer);
      if (bounds) setFitBounds(bounds);
    }
    if (!isActive && layer.layer_type === "vector") loadVector(layer).catch((err) => setError(err.message));
    if (!isActive && layer.layer_type === "raster") loadRasterPreview(layer).catch((err) => setError(err.message));
  }

  function moveLayer(layerId: number, direction: -1 | 1, visibleLayerIds: number[]) {
    const visibleIndex = visibleLayerIds.indexOf(layerId);
    const neighborId = visibleLayerIds[visibleIndex + direction];
    if (visibleIndex < 0 || neighborId === undefined) return;

    const nextOrder = orderedLayers.map((layer) => layer.id);
    const sourceIndex = nextOrder.indexOf(layerId);
    const neighborIndex = nextOrder.indexOf(neighborId);
    if (sourceIndex < 0 || neighborIndex < 0) return;
    nextOrder.splice(sourceIndex, 1);
    const insertionIndex = nextOrder.indexOf(neighborId) + (direction > 0 ? 1 : 0);
    nextOrder.splice(insertionIndex, 0, layerId);
    setLayerOrderIds(nextOrder);
    if (project) {
      try {
        localStorage.setItem(layerOrderStorageKey(auth.user.id, project.id), JSON.stringify(nextOrder));
      } catch {
        // El orden sigue vigente durante esta sesión aunque el navegador no
        // permita guardar preferencias locales.
      }
    }
  }

  function moveLayerTo(layerId: number, targetId: number, position: "before" | "after") {
    if (layerId === targetId) return;
    const nextOrder = orderedLayers.map((layer) => layer.id);
    const sourceIndex = nextOrder.indexOf(layerId);
    if (sourceIndex < 0 || !nextOrder.includes(targetId)) return;
    nextOrder.splice(sourceIndex, 1);
    const targetIndex = nextOrder.indexOf(targetId);
    if (targetIndex < 0) return;
    nextOrder.splice(targetIndex + (position === "after" ? 1 : 0), 0, layerId);
    setLayerOrderIds(nextOrder);
    if (project) {
      try { localStorage.setItem(layerOrderStorageKey(auth.user.id, project.id), JSON.stringify(nextOrder)); }
      catch { /* El orden queda aplicado durante esta sesión. */ }
    }
  }

  const handleMapFeatureSelect = useCallback((layer: Layer, feature: unknown) => {
    setSelectedMapFeature({ layer, feature });
  }, []);
  const handleRasterTileError = useCallback(() => {
    setError("No se pudo cargar una tesela de alta resolución; se mantiene la vista previa del GeoTIFF.");
  }, []);
  const handleVectorOverviewStatus = useCallback((layerId: number, message: string) => {
    setViewportMessages((current) => ({ ...current, [layerId]: message }));
  }, []);

  function selectLayer(layer: Layer) {
    setSelectedLayerId(layer.id);
    const bounds = getLayerBounds(layer);
    if (bounds) setFitBounds(bounds);
    if (layer.layer_type === "vector" && !isViewportVector(layer) && !geojson[layer.id]) loadVector(layer).catch((err) => setError(err.message));
    if (layer.layer_type === "raster" && !isDerivedPredictionRaster(layer)) setPredictionLayerId(layer.id);
  }

  const selectedLayer = layers.find((layer) => layer.id === selectedLayerId) || null;
  const selectedLayerOverviewMessage = selectedLayer ? viewportMessages[selectedLayer.id] : undefined;
  const selectedViewportEntry = selectedLayer && isViewportVector(selectedLayer) ? viewportGeojson[selectedLayer.id] : undefined;
  const selectedViewportEntryMatches = selectedViewportEntry?.bounds === mapViewport;
  const selectedLayerGeojson = selectedLayer?.layer_type === "vector"
    ? isViewportVector(selectedLayer)
      ? selectedViewportEntryMatches ? selectedViewportEntry.data : undefined
      : geojson[selectedLayer.id]
    : undefined;
  const selectedLayerDataPartial = Boolean(selectedViewportEntryMatches && selectedViewportEntry?.partial);
  const orderedLayers = useMemo(() => {
    const rank = new Map(layerOrderIds.map((id, index) => [id, index]));
    const sourceRank = new Map(layers.map((layer, index) => [layer.id, index]));
    return [...layers].sort((first, second) => {
      const firstRank = rank.get(first.id);
      const secondRank = rank.get(second.id);
      if (firstRank === undefined && secondRank === undefined) return (sourceRank.get(first.id) || 0) - (sourceRank.get(second.id) || 0);
      if (firstRank === undefined) return -1;
      if (secondRank === undefined) return 1;
      return firstRank - secondRank;
    });
  }, [layers, layerOrderIds]);
  const layerPanes = useMemo(() => renderPaneAssignments(orderedLayers), [orderedLayers]);
  const activeLayers = useMemo(() => orderedLayers.filter((layer) => activeLayerIds.includes(layer.id)), [orderedLayers, activeLayerIds]);
  const viewportLayers = useMemo(() => {
    const layersToLoad = activeLayers.filter(isViewportVector);
    if (selectedLayer && isViewportVector(selectedLayer) && !layersToLoad.some((layer) => layer.id === selectedLayer.id)) {
      layersToLoad.push(selectedLayer);
    }
    return layersToLoad;
  }, [activeLayers, selectedLayer]);
  const viewportLayerKey = viewportLayers.map((layer) => `${layer.id}:${layer.checksum_sha256}`).join("|");
  useEffect(() => {
    if (!mapViewport || !viewportLayerKey) { setViewportGeojson({}); setViewportMessages({}); return; }
    const controller = new AbortController();
    setViewportMessages(Object.fromEntries(viewportLayers.map((layer) => [layer.id, "Cargando geometrías del área visible…"])));
    const timer = window.setTimeout(() => {
      let nextLayerIndex = 0;
      const featureBudgetPerLayer = Math.min(2_000, Math.max(1, Math.floor(4_000 / viewportLayers.length)));
      const byteBudgetPerLayer = Math.max(32 * 1024, Math.min(2 * 1024 * 1024, Math.floor((4 * 1024 * 1024) / viewportLayers.length)));
      const loadViewportLayer = async (layer: Layer) => {
        try {
          let response: Response;
          for (;;) {
            const query = new URLSearchParams({ bbox: mapViewport, limit: String(featureBudgetPerLayer), max_bytes: String(byteBudgetPerLayer) });
            response = await fetch(`${API_BASE}/api/v1/layers/${layer.id}/viewport?${query}`, { headers: { Authorization: `Bearer ${auth.token}` }, signal: controller.signal });
            if (response.status !== 202) break;
            const info = await response.json();
            if (controller.signal.aborted) return;
            setViewportMessages((current) => ({ ...current, [layer.id]: typeof info.message === "string" ? info.message : "Preparando índice espacial…" }));
            await new Promise<void>((resolve) => window.setTimeout(resolve, 2000));
            if (controller.signal.aborted) return;
          }
          if (!response.ok) {
            if (controller.signal.aborted) return;
            let message = "No se pudo cargar el área visible.";
            try { const payload = await response.json(); if (typeof payload.detail === "string") message = payload.detail; } catch { /* retain a short fallback */ }
            if (response.status === 413) {
              setViewportGeojson((current) => {
                if (!(layer.id in current)) return current;
                const next = { ...current };
                delete next[layer.id];
                return next;
              });
              if (!controller.signal.aborted) setViewportMessages((current) => ({
                ...current,
                [layer.id]: "La cobertura completa permanece visible; acerca para consultar límites, etiquetas y atributos con detalle.",
              }));
              return;
            }
            throw new Error(message);
          }
          const data = await response.json();
          if (controller.signal.aborted) return;
          const isPartial = response.headers.get("X-GeoCrop-Partial") === "true";
          const renderedCount = Number(response.headers.get("X-GeoCrop-Rendered-Features") || 0);
          setViewportGeojson((current) => ({ ...current, [layer.id]: { bounds: mapViewport, data, partial: isPartial } }));
          setViewportMessages((current) => ({
            ...current,
            [layer.id]: isPartial
            ? "Cobertura completa visible. Acerca o desplaza el mapa para consultar límites y etiquetas con detalle."
              : renderedCount > 1_000
                ? `Vista optimizada: ${renderedCount.toLocaleString("es-CL")} geometrías. Acerca para activar etiquetas y selección.`
                : "",
          }));
        } catch (err) {
          if (!controller.signal.aborted) setViewportMessages((current) => ({ ...current, [layer.id]: err instanceof Error ? err.message : "No se pudo cargar el área visible." }));
        }
      };
      const worker = async () => {
        while (!controller.signal.aborted) {
          const index = nextLayerIndex++;
          if (index >= viewportLayers.length) return;
          await loadViewportLayer(viewportLayers[index]);
        }
      };
      void Promise.all(Array.from({ length: Math.min(3, viewportLayers.length) }, () => worker()));
    }, 250);
    return () => { window.clearTimeout(timer); controller.abort(); };
  }, [mapViewport, viewportLayerKey, auth.token]);
  const latestPrediction = predictions[0] || null;
  const selectedTrainingDataset = datasets.find((dataset) => dataset.id === trainingDatasetId);
  const selectedTrainingDatasetMode = selectedTrainingDataset?.schema.classification_mode || "binary";
  useEffect(() => { setClassificationMode(selectedTrainingDatasetMode); }, [trainingDatasetId, selectedTrainingDatasetMode]);
  const trainingDatasetUsesTessera = isTesseraDatasetFeatureContract(String(selectedTrainingDataset?.schema.feature_contract || "") as DatasetFeatureContract);
  const selectedDatasetUsesTesseraOnly = geeDatasetFeatureContract === "cerezo_tessera_v1_1_dclimate_2024_128_v1";
  const trainingColumns = (selectedTrainingDataset?.schema.columns || []).map((column) => typeof column === "string" ? column : column.name).filter(Boolean);
  const selectedTrainingTarget = trainingTargetOverride || (trainingColumns.includes("especie_original") ? "especie_original" : selectedTrainingDataset?.schema.target_column || "");
  const trainingClassDistribution = selectedTrainingTarget === "especie_original"
    ? selectedTrainingDataset?.schema.source_label_distribution || selectedTrainingDataset?.schema.class_distribution_sample
    : selectedTrainingDataset?.schema.target_column === selectedTrainingTarget ? selectedTrainingDataset?.schema.class_distribution : undefined;
  const availableTrainingClasses = Object.keys(trainingClassDistribution || {});
  const [predictionModelKind, predictionModelId] = (predictionModelSelection || "").split(":", 2);
  const selectedPredictionExperiment = predictionModelKind === "experiment" ? experiments.find((item) => item.id === predictionModelId) : undefined;
  const selectedPredictionArtifact = predictionModelKind === "artifact" ? importedModels.find((item) => item.id === predictionModelId) : undefined;
  const selectedPredictionModelLabel = selectedPredictionExperiment
    ? predictionExperimentLabel(
      selectedPredictionExperiment,
      algorithms.find((algorithm) => algorithm.id === selectedPredictionExperiment.algorithm_id)?.display_name || selectedPredictionExperiment.algorithm_id,
      datasets.find((dataset) => dataset.id === selectedPredictionExperiment.dataset_id),
    )
    : selectedPredictionArtifact
      ? importedPredictionModelLabel(selectedPredictionArtifact, algorithms.find((algorithm) => algorithm.id === selectedPredictionArtifact.algorithm_id)?.display_name || selectedPredictionArtifact.algorithm_id)
      : "";
  const experimentFeatureContract = selectedPredictionExperiment?.parameters.feature_contract;
  const selectedTesseraContract = (typeof experimentFeatureContract === "string" ? experimentFeatureContract : selectedPredictionArtifact?.feature_contract) || "";
  const selectedPredictionArtifactId = selectedPredictionExperiment?.model_artifact_id || selectedPredictionArtifact?.id || "";
  const selectedPredictionIsMulticlass = selectedPredictionExperiment?.parameters.classification_mode === "multiclass" || selectedPredictionArtifact?.classification_mode === "multiclass";
  const latestPredictionIsMulticlass = latestPrediction ? isMulticlassPrediction(latestPrediction, layers, experiments, importedModels) : false;
  const eligibleEvaluationPredictions = predictions.filter((item) => item.status === "succeeded" && item.probability_layer_id && !isMulticlassPrediction(item, layers, experiments, importedModels));
  const predictionInProgress = predictionBusy || predictions.some((item) => ["queued", "running", "cancelling"].includes(item.status));
  const currentPredictionJob = latestPrediction?.job_id === predictionJob?.id ? predictionJob : null;
  const predictionProgressPercent = latestPrediction?.status === "succeeded"
    ? 100
    : Math.round(Math.min(1, Math.max(0, currentPredictionJob?.progress || 0)) * 100);
  const predictionStage = String(currentPredictionJob?.parameters.stage || (latestPrediction?.status === "queued" ? "Esperando inicio del proceso" : "Preparando la predicción"));
  const predictionInputLayer = layers.find((layer) => layer.id === predictionLayerId) || null;
  const tesseraModelSelected = selectedTesseraContract.includes("tessera_v1_1_dclimate_2024");
  const predictionRasterContract = String(predictionInputLayer?.metadata.feature_contract || "");
  const expectedTesseraBandCount = selectedTesseraContract.endsWith("_188_v1") ? 188 : 128;
  const predictionRasterIsTesseraReady = tesseraModelSelected
    && predictionRasterContract === selectedTesseraContract
    && Number(predictionInputLayer?.metadata.count) === expectedTesseraBandCount
    && String(predictionInputLayer?.metadata.tessera_dataset_version) === "1.1-dclimate"
    && Number(predictionInputLayer?.metadata.tessera_year) === 2024;
  const tesseraPreparationInProgress = ["queued", "running", "cancelling"].includes(tesseraPreparationJob?.status || "");
  const tesseraSourceBandCount = Number(predictionInputLayer?.metadata.count || 0);
  const tesseraPreparationJobMatches = Boolean(tesseraPreparationJob
    && tesseraPreparationJob.parameters.model_artifact_id === selectedPredictionArtifactId
    && (Number(tesseraPreparationJob.parameters.input_layer_id) === predictionLayerId
      || Number(tesseraPreparationJob.parameters.result_layer_id) === predictionLayerId));
  const predictionMosaicTileCount = predictionInputLayer ? mosaicTileCount(predictionInputLayer) : null;
  const geeLabelLayers = layers.filter((layer) => layer.layer_type === "vector" && !isGeeAoiLayer(layer));
  const geeAoiLayers = layers.filter(isGeeAoiLayer);
  const geeLayerReady = geeLabelLayers.some((layer) => layer.id === geeLayerId);
  const geeDrawnLayerReady = aoiDrawMode === "idle" && geeAoiLayers.some((layer) => layer.id === geeDrawnLayerId);
  const geeStackLayerReady = geeLabelLayers.some((layer) => layer.id === geeStackLayerId);
  const geeStackSourceReady = geeStackSourceType === "asset" ? Boolean(geeStackAssetId.trim()) : geeStackSourceType === "drawn" ? geeDrawnLayerReady : geeStackLayerReady;
  const geeDatasetSourceReady = geeSourceType === "asset" ? Boolean(geeAssetId.trim()) : geeLayerReady;
  const datasetGenerationJobTypes = ["gee_dataset_download", "tessera_dataset_generation"];
  const geeDatasetStatusJob = geeJob && datasetGenerationJobTypes.includes(geeJob.job_type) ? geeJob : geeJobs.find((job) => datasetGenerationJobTypes.includes(job.job_type)) || null;
  const geeStackStatusJob = geeJob?.job_type === "gee_stack_drive_export" ? geeJob : geeJobs.find((job) => job.job_type === "gee_stack_drive_export") || null;
  const activeGeeOperation = [geeJob, ...geeJobs].find((job) => job && ["queued", "running", "cancelling"].includes(job.status)) || null;
  const hasActiveGeeOperation = activeGeeOperation !== null;
  const hasPredictionRaster = layers.some((layer) => layer.layer_type === "raster" && !isDerivedPredictionRaster(layer));
  const hasReadyPredictionModel = experiments.some((experiment) => experiment.status === "succeeded") || importedModels.length > 0;
  const hasActiveTraining = experiments.some((experiment) => ["queued", "running", "cancelling"].includes(experiment.status));
  const canRunPrediction = hasPredictionRaster && hasReadyPredictionModel;
  const evaluationReferenceLayers = layers.filter((layer) => layer.layer_type === "vector" && !layer.metadata.prediction_id && !isGeeAoiLayer(layer));
  const selectedEvaluationReference = evaluationReferenceLayers.find((layer) => layer.id === evaluationReferenceLayerId) || null;
  const evaluationFeatureAnalysis = useMemo(() => analyzeFeatureProperties(
    selectedEvaluationReference ? geojson[selectedEvaluationReference.id] : undefined,
    selectedEvaluationReference?.metadata.properties,
  ), [selectedEvaluationReference, geojson]);
  const evaluationLabelFields = evaluationFeatureAnalysis.fields.map((field) => field.name);
  const evaluationFieldCategories = evaluationFeatureAnalysis.fields.find((field) => field.name === evaluationLabelField)?.categories || [];
  const selectedFeatureProperties = selectedMapFeature ? recordValue(recordValue(selectedMapFeature.feature).properties) : {};
  const measurementMeters = measureLineMeters(measurementPoints);
  const measurementLabel = measurementMeters >= 1000 ? `${(measurementMeters / 1000).toFixed(2)} km` : `${measurementMeters.toFixed(1)} m`;
  const notificationFeed = useMemo(
    () => buildNotificationFeed(geeJobs, experiments, trainingJobs, project?.name || "Proyecto actual"),
    [geeJobs, experiments, trainingJobs, project?.name],
  );
  const visibleNotifications = notificationFeed.filter((item) => !dismissedNotificationKeys.includes(item.key));
  const unreadNotificationCount = visibleNotifications.filter((item) => !item.active && !readNotificationKeys.includes(item.key)).length;
  const detectionSetupMessage = !hasPredictionRaster && !hasReadyPredictionModel
    ? "Sube un GeoTIFF o mosaico ZIP y entrena o importa un modelo para habilitar la detección."
    : !hasPredictionRaster
      ? "Sube un GeoTIFF o mosaico ZIP para usarlo con un modelo disponible."
      : "Entrena o importa un modelo portable para habilitar la detección.";

  if (busy) return <div className="loading-screen"><Activity className="spin" /> Cargando workspace…</div>;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-mark"><Layers3 size={20} /><span>GEOCROP <em>STUDIO</em></span></div>
        <div className="topbar-project"><span className="muted">Proyecto</span><select value={project?.id || ""} onChange={(e) => setProject(projects.find((item) => item.id === Number(e.target.value)) || null)} disabled={!projects.length || aoiUploadBusy}>{projects.map((item) => <option value={item.id} key={item.id}>{item.name}</option>)}</select><button className="icon-button" title="Nuevo proyecto" onClick={() => setShowProjectForm(true)} disabled={aoiUploadBusy}><Plus size={17} /></button></div>
        <div className="topbar-user">
          <div className="notification-center">
            <button
              type="button"
              ref={notificationTriggerRef}
              className="icon-button notification-trigger"
              aria-label={`Notificaciones${unreadNotificationCount ? `, ${unreadNotificationCount} sin leer` : ""}`}
              aria-expanded={notificationCenterOpen}
              aria-controls="notification-popover"
              onClick={() => {
                const opening = !notificationCenterOpen;
                if (opening) {
                  setReadNotificationKeys((current) => [...new Set([
                    ...current,
                    ...visibleNotifications.filter((item) => !item.active).map((item) => item.key),
                  ])].slice(-300));
                }
                setNotificationCenterOpen(opening);
              }}
            >
              <Bell size={17} aria-hidden="true" />
              {unreadNotificationCount > 0 && <span className="notification-badge" aria-hidden="true">{unreadNotificationCount > 99 ? "99+" : unreadNotificationCount}</span>}
            </button>
            {notificationCenterOpen && <section id="notification-popover" className="notification-popover" aria-label="Centro de notificaciones">
              <div className="notification-popover-heading">
                <div><strong>Notificaciones</strong><small>Estados guardados de GEE y entrenamientos</small></div>
                <button type="button" className="icon-button" aria-label="Cerrar notificaciones" onClick={() => setNotificationCenterOpen(false)}><X size={15} /></button>
              </div>
              <div className="notification-list">
                {!visibleNotifications.length && <p className="notification-empty">No hay notificaciones guardadas para este proyecto.</p>}
                {visibleNotifications.map((item) => <article className={`notification-item ${item.active ? "active" : item.status === "Error" || item.status === "Cancelada" ? "failed" : item.status === "Interrumpido" ? "interrupted" : ""}`} key={item.key}>
                  <div className="notification-item-heading"><strong>{item.title}</strong><span>{item.status}</span></div>
                  <p>{item.description}</p>
                  <small>{item.projectName} · Actualizado {timeSinceUpdate(item.updatedAt)}</small>
                  <button type="button" className="notification-dismiss" aria-label={`Quitar notificación: ${item.title}`} onClick={() => setDismissedNotificationKeys((current) => [...new Set([...current, item.key])].slice(-300))}>Quitar</button>
                </article>)}
              </div>
              {!!visibleNotifications.length && <div className="notification-popover-footer"><button type="button" className="text-button compact" onClick={() => {
                setDismissedNotificationKeys((current) => [...new Set([...current, ...visibleNotifications.map((item) => item.key)])].slice(-300));
              }}>Limpiar historial</button></div>}
            </section>}
          </div>
          <span className="avatar"><UserRound size={15} /></span><span>{auth.user.display_name}</span>{auth.user.role === "admin" && <button className="admin-users-button" onClick={() => setShowUserAdmin(true)}><UserRound size={14} /> Usuarios</button>}<button className="icon-button" title="Cerrar sesión" onClick={onLogout}><LogOut size={16} /></button>
        </div>
      </header>
      <div className="workspace-grid">
        <aside className="left-panel">
          <div className="panel-heading"><div><p className="eyebrow">Proyecto activo</p><h2>{project?.name || "Sin proyecto"}</h2><span className="panel-subtitle">{project ? "Tus datos quedan aislados aquí" : "Crea uno para activar el workspace"}</span></div><Database size={19} /></div>
          <CollapsiblePanelSection title="Flujo de entrenamiento" sectionClassName="data-section" headerEnd={<div className="dataset-actions"><input className="target-input" aria-label="Columna target opcional" value={targetColumn} onChange={(event) => setTargetColumn(event.target.value)} placeholder="target opcional" /><button type="button" className={`upload-button ${!project ? "needs-project" : ""}`} title="Subir mi dataset CSV" onClick={openDatasetPicker}><Upload size={15} />{datasetUploadBusy ? "Procesando…" : "Subir CSV"}</button><input ref={datasetInputRef} className="file-input" type="file" accept=".csv,text/csv" onChange={handleDatasetUpload} disabled={datasetUploadBusy} /></div>}>
            <div className="workflow-steps" aria-label="Pasos del flujo de entrenamiento"><span className={project ? "active" : ""}>1 Proyecto</span><span className={datasets.length ? "active" : ""}>2 Dataset</span><span className={trainingDatasetId ? "active" : ""}>3 Algoritmo</span><span>4 Entrenar</span></div>
            {project && <details className="dataset-generation-panel"><summary><Database size={14} />Crear dataset con GEE</summary><div className="dataset-generation-content">
              <p className="dataset-builder-note">Genera muestras desde la fuente espacial indicada aquí. La conexión y permisos se configuran en “Google Earth Engine”. Para usar un dataset propio, selecciona “Subir CSV” arriba.</p>
              <div className="dataset-source-control">
                <div className="training-label">Polígonos para el dataset <span>Usa polígonos con atributos de clase o especie.</span></div>
                <label className="gee-label">Origen de los polígonos<select value={geeSourceType} onChange={(event) => { setGeeSourceType(event.target.value as "layer" | "asset"); setGeeAssetInfo(null); setGeeTesseraCoordinateConsent(false); }}><option value="layer">SHP / ZIP o capa vectorial cargada</option><option value="asset">Asset de Earth Engine</option></select></label>
                {geeSourceType === "layer" ? <>
                  {geeLabelLayers.length ? <label className="gee-label">Capa vectorial etiquetada<select value={geeLayerReady ? geeLayerId! : ""} onChange={(event) => { setGeeLayerId(Number(event.target.value) || null); setGeeTesseraCoordinateConsent(false); }}><option value="">Elegir polígonos…</option>{geeLabelLayers.map((layer) => <option key={layer.id} value={layer.id}>{layer.name} · {String(layer.metadata.feature_count ?? "vector")}</option>)}</select></label> : <div className="empty-mini"><span>Sube el SHP/ZIP con polígonos etiquetados y sus archivos auxiliares.</span></div>}
                  <button type="button" className="secondary-button compact" onClick={openLayerPicker} disabled={uploadBusy || !project}><Upload size={13} />{uploadBusy ? "Cargando polígono…" : "Subir SHP / ZIP"}</button>
                </> : <>
                  <label className="gee-label">Asset GEE con polígonos etiquetados<input value={geeAssetId} onChange={(event) => { setGeeAssetId(event.target.value); setGeeTesseraCoordinateConsent(false); }} placeholder="projects/.../assets/CEREZO_2022_MAULE_CC" /></label>
                  <button type="button" className="text-button compact gee-inspect" onClick={handleGeeAssetInspect} disabled={geeAssetBusy || !geeAssetId.trim()}><Search size={13} />{geeAssetBusy ? "Consultando…" : "Inspeccionar asset"}</button>
                  {geeAssetInfo && <div className="gee-asset-summary"><strong>{geeAssetInfo.title}</strong><span>{geeAssetInfo.type} · {geeAssetInfo.feature_count ?? geeAssetInfo.band_names.length ?? 0} elementos/bandas</span></div>}
                </>}
              </div>
              <div className="dataset-source-summary"><span>Fuente de entrenamiento</span><strong>{geeSourceType === "asset" ? geeAssetId.trim() || "Sin asset configurado" : geeLabelLayers.find((layer) => layer.id === geeLayerId)?.name || "Selecciona una capa con polígonos etiquetados"}</strong><small>El área para crear la imagen de predicción se selecciona por separado en Detección.</small></div>
              <form className="gee-stack-form dataset-gee-form" onSubmit={handleGeeDataset}>
                <div className="training-label">Parámetros de muestreo <span>Selecciona el perfil de imágenes para el ciclo anual</span></div>
                <DatasetFeatureContractSelect value={geeDatasetFeatureContract} onChange={(value) => { setGeeDatasetFeatureContract(value); setGeeTesseraCoordinateConsent(false); }} />
                {isTesseraDatasetFeatureContract(geeDatasetFeatureContract) && <label className="gee-label">Tipo de dataset TESSERA<select value={geeTesseraClassificationMode} onChange={(event) => setGeeTesseraClassificationMode(event.target.value as ClassificationMode)} disabled={geeBusy || hasActiveGeeOperation}><option value="binary">Binario · cerezo frente al resto</option><option value="multiclass">Multiclase · conservar cada especie</option></select><small>En multiclase, cada etiqueta de «{geeLabelProperty || "ESPECIE"}» queda como clase propia. Se conservan los nombres originales para que puedas elegir clases al entrenar; revisa mayúsculas, espacios y variantes de escritura antes de generar el dataset.</small></label>}
                <div className="gee-grid">
                  <label className="gee-label">Año de imágenes<input type="number" min="2015" max="2100" value={isTesseraDatasetFeatureContract(geeDatasetFeatureContract) ? "2024" : geeReferenceYear} onChange={(event) => setGeeReferenceYear(event.target.value)} disabled={isTesseraDatasetFeatureContract(geeDatasetFeatureContract)} /></label>
                  <label className="gee-label">Nubes máximas %<input type="number" min="0" max="100" value={geeCloudFilter} onChange={(event) => setGeeCloudFilter(event.target.value)} disabled={selectedDatasetUsesTesseraOnly} /></label>
                  <label className="gee-label">Resolución m<input type="number" min="10" max="1000" value={geeScale} onChange={(event) => setGeeScale(event.target.value)} disabled={selectedDatasetUsesTesseraOnly} /></label>
                </div>
                {selectedDatasetUsesTesseraOnly && <p className="dataset-builder-note">El perfil Tessera de 128 variables usa embeddings anuales ya calculados; el filtro de nubes y la resolución Sentinel no aplican. Los puntos se generan sobre los polígonos etiquetados.</p>}
                <label className="gee-label">Campo con especie/clase<input value={geeLabelProperty} onChange={(event) => setGeeLabelProperty(event.target.value)} /></label>
                {(!isTesseraDatasetFeatureContract(geeDatasetFeatureContract) || geeTesseraClassificationMode === "binary") && <label className="gee-label">Valor de la clase positiva<input value={geePositiveLabel} onChange={(event) => setGeePositiveLabel(event.target.value)} /></label>}
                <label className="gee-label">Puntos por polígono<input type="number" min="1" max="500" value={geePointsPerFeature} onChange={(event) => { setGeePointsPerFeature(event.target.value); setGeeTesseraCoordinateConsent(false); }} /></label>
                {isTesseraDatasetFeatureContract(geeDatasetFeatureContract) && <label className="evaluation-attestation"><input type="checkbox" checked={geeTesseraCoordinateConsent} onChange={(event) => setGeeTesseraCoordinateConsent(event.target.checked)} disabled={geeBusy || hasActiveGeeOperation} /><span>Autorizo esta generación: GeoCrop procesa las coordenadas localmente para leer los bloques necesarios del catálogo público TESSERA (data.source.coop). Las solicitudes HTTP pueden revelar qué bloques geográficos se consultaron; el servicio no recibe las etiquetas, los valores Sentinel, el CSV ni el ID del asset.</span></label>}
                {isTesseraDatasetFeatureContract(geeDatasetFeatureContract) && geeTesseraClassificationMode === "multiclass" ? <p className="dataset-builder-note">El dataset conservará las especies identificadas en «{geeLabelProperty || "ESPECIE"}» como etiquetas independientes. La columna auxiliar «clase» conserva CEREZO=1/resto=0; el entrenamiento multiclase usa «especie_original». Revisa las etiquetas y procura tener al menos tres polígonos por especie para permitir entrenamiento y validación espacial.</p> : <p className="dataset-builder-note">Para reducir falsos positivos, incluye polígonos etiquetados de casas, caminos, suelo desnudo y otros cultivos como negativos. Todo valor distinto de la clase positiva se aprende como “no cerezo”; mantén polígonos completos separados para validar.</p>}
                {(!geeStatus || geeStatus.status === "unconfigured") && <p className="dataset-builder-note">Conecta y configura Earth Engine en la sección “Google Earth Engine” para generar el CSV.</p>}
                {hasActiveGeeOperation && <small className="gee-operation-note">GEE está ocupado con {geeJobTitle(activeGeeOperation!)}. Cancela esa operación o espera a que termine para iniciar otra.</small>}
                <button className="primary-button compact-button" disabled={geeBusy || hasActiveGeeOperation || !geeStatus || geeStatus.status === "unconfigured" || !geeDatasetSourceReady || !geeLabelProperty.trim() || ((!isTesseraDatasetFeatureContract(geeDatasetFeatureContract) || geeTesseraClassificationMode === "binary") && !geePositiveLabel.trim()) || (isTesseraDatasetFeatureContract(geeDatasetFeatureContract) && !geeTesseraCoordinateConsent)}>{geeBusy ? "Iniciando…" : hasActiveGeeOperation ? "GEE ocupado" : isTesseraDatasetFeatureContract(geeDatasetFeatureContract) ? "Generar dataset de embeddings TESSERA" : "Generar dataset CSV con GEE"}</button>
              </form>
            </div></details>}
            <GeeJobStatusPanel job={geeDatasetStatusJob} recentJobs={geeJobs.filter((job) => datasetGenerationJobTypes.includes(job.job_type))} onCancel={handleCancelGeeJob} cancelBusyId={geeCancelBusyId} />
            {!project && <div className="empty-mini"><Database size={18} /><span>Crea un proyecto para activar la carga de CSV y la selección de algoritmo.</span><button onClick={() => setShowProjectForm(true)}>Crear proyecto</button></div>}
            {project && !datasets.length && <div className="empty-mini"><Database size={18} /><span>Genera un CSV con GEE o carga tu propio CSV; después elige el algoritmo que quieres comparar.</span><button onClick={openDatasetPicker}>Seleccionar CSV</button></div>}
            {datasets.length > 0 && <>
              <div className="dataset-list">{datasets.map((dataset) => {
                const linkedCount = experiments.filter((experiment) => experiment.dataset_id === dataset.id).length;
                const featureCount = dataset.schema.feature_count ?? dataset.schema.numeric_features?.filter((feature) => !["clase", "polygon_id", "system:index"].includes(feature)).length ?? 0;
                return <div className="dataset-entry" key={dataset.id}>
                  <button type="button" className={`dataset-row ${trainingDatasetId === dataset.id ? "selected" : ""}`} onClick={() => { setTrainingDatasetId(dataset.id); setTrainingTargetOverride(""); setSelectedClasses([]); setSelectedClassesText(""); setClassificationMode(dataset.schema.classification_mode || "binary"); }}><strong>{dataset.name}</strong><small>{dataset.schema.profile_sampled ? "≥ " : ""}{(dataset.schema.row_count_sample ?? 0).toLocaleString("es-CL")} filas · {featureCount} variables{dataset.schema.group_count_sample ? ` · ${dataset.schema.profile_sampled ? "≥ " : ""}${dataset.schema.group_count_sample} parcelas` : ""}</small><span>Target: {dataset.schema.target_column || "por definir"}</span>{linkedCount > 0 && <small className="resource-dependency-note">{linkedCount} modelo(s)/experimento(s) asociado(s); elimínalos primero.</small>}</button>
                  <button type="button" className="resource-rename-button" aria-label={`Renombrar dataset ${dataset.name}`} title="Cambiar nombre del dataset" onClick={() => openDatasetRename(dataset)}><Pencil size={14} /></button>
                  <button type="button" className="resource-download-button" aria-label={`Descargar CSV ${dataset.name}`} title="Descargar CSV para inspección" disabled={datasetDownloadBusyId !== null} onClick={() => void handleDatasetDownload(dataset)}><ArrowDown size={14} /></button>
                  <button type="button" className="resource-delete-button" aria-label={`Eliminar dataset ${dataset.name}`} title={linkedCount ? "Elimina primero los modelos asociados" : "Eliminar dataset"} disabled={linkedCount > 0 || resourceDeleting} onClick={() => setResourceDeleteTarget({ kind: "dataset", dataset })}><Trash2 size={14} /></button>
                </div>;
              })}</div>
              <form className="training-form" onSubmit={handleTraining}>
                <label className="training-label" htmlFor="classification-mode">Tipo de clasificación</label>
                <select id="classification-mode" value={classificationMode} onChange={(event) => { setClassificationMode(event.target.value as ClassificationMode); setTrainingTargetOverride(""); setSelectedClasses([]); setSelectedClassesText(""); }} disabled={hasActiveTraining || trainingBusy}><option value="binary">Binaria</option><option value="multiclass">Multiclase</option></select>
                {trainingDatasetUsesTessera && <small className="training-hint">Este perfil TESSERA admite entrenamiento binario o multiclase. Para conservar las especies, usa «especie_original» como columna de clase y deja la selección vacía para incluirlas todas.</small>}
                {classificationMode === "multiclass" && <>
                  <label className="training-label" htmlFor="training-target">Columna de clase <span>Por defecto se usa especie_original cuando está disponible.</span></label>
                  {trainingColumns.length ? <select id="training-target" value={selectedTrainingTarget} onChange={(event) => { setTrainingTargetOverride(event.target.value); setSelectedClasses([]); setSelectedClassesText(""); }} required><option value="">Selecciona una columna…</option>{trainingColumns.map((column) => <option key={column} value={column}>{column}</option>)}</select> : <input id="training-target" value={selectedTrainingTarget} onChange={(event) => { setTrainingTargetOverride(event.target.value); setSelectedClasses([]); setSelectedClassesText(""); }} placeholder="Nombre de columna" required />}
                  {availableTrainingClasses.length > 0 && <fieldset className="training-class-selection"><legend>Clases a incluir (opcional)</legend>{availableTrainingClasses.map((label) => <label key={label}><input type="checkbox" checked={selectedClasses.includes(label)} onChange={(event) => setSelectedClasses((current) => event.target.checked ? [...current, label] : current.filter((item) => item !== label))} /><span>{label} · {trainingClassDistribution?.[label]} muestras{selectedTrainingDataset?.schema.profile_sampled ? " en la muestra" : ""}</span></label>)}</fieldset>}
                  <label className="training-label">{availableTrainingClasses.length ? "Añadir otras clases (opcional)" : "Clases a incluir (opcional)"}<input value={selectedClassesText} onChange={(event) => setSelectedClassesText(event.target.value)} placeholder="CEREZO, MANZANO, PERAL" /><span>Escribe los nombres exactos separados por comas.{selectedTrainingDataset?.schema.profile_sampled && availableTrainingClasses.length ? " La lista anterior puede no incluir todas las clases." : ""}</span></label>
                  <small className="training-hint">Si eliges clases, solo se usan las indicadas; las demás se excluyen del entrenamiento y no forman una clase «otros». Deja la selección vacía para usar todas. Al predecir, cada píxel válido se asigna a una clase conocida, incluso si en realidad pertenece a otra categoría.</small>
                  <small className="training-hint">Incluye suficientes muestras y, cuando corresponda, polígonos por cada clase para entrenamiento y validación. El servidor debe admitir multiclase; la distribución mostrada del dataset puede corresponder a otra columna.</small>
                </>}
                <label className="training-label" htmlFor="algorithm-select">Algoritmo de entrenamiento <span>elige el candidato a comparar</span></label>
                <div className="training-controls"><select id="algorithm-select" value={trainingAlgorithm} onChange={(event) => setTrainingAlgorithm(event.target.value)}>{algorithms.map((algorithm) => <option key={algorithm.id} value={algorithm.id} disabled={!algorithm.available}>{algorithm.display_name}{algorithm.available ? "" : " · no disponible"}</option>)}</select><button className="primary-button compact-button" disabled={!trainingDatasetId || trainingBusy || hasActiveTraining || !algorithms.some((algorithm) => algorithm.id === trainingAlgorithm && algorithm.available)}>{trainingBusy ? "Iniciando…" : hasActiveTraining ? "Entrenando…" : "Entrenar"}</button></div>
                <label className="training-label" htmlFor="training-preset">Costo de búsqueda <span>reduce la espera o explora más configuraciones</span></label>
                <select id="training-preset" value={trainingPreset} onChange={(event) => setTrainingPreset(event.target.value as "efficient" | "detailed")} disabled={hasActiveTraining || trainingBusy}>
                  <option value="efficient">Eficiente · 3 folds × 8 configuraciones</option>
                  <option value="detailed">Detallada · 5 folds × 20 configuraciones</option>
                </select>
                <small className="training-hint">Target «{classificationMode === "multiclass" ? selectedTrainingTarget || "por definir" : selectedTrainingDataset?.schema.target_column || targetColumn || "por definir"}» · {classificationMode === "binary" ? "optimización F1 y calibración del umbral" : "clasificación multiclase, sin ajuste de umbral"}. Solo se ejecuta un entrenamiento a la vez para evitar competir por CPU.</small>
              </form>
            </>}
            <div className="algorithm-list" aria-label="Algoritmos disponibles">{algorithms.map((algorithm) => <span className={`algorithm-chip ${algorithm.available ? "available" : "unavailable"}`} key={algorithm.id} title={algorithm.reason || algorithm.display_name}>{algorithm.available ? "●" : "○"} {algorithm.display_name}</span>)}</div>
            {project && <div className="imported-models-section">
              <div className="training-label">Usar un modelo ya entrenado <span>Importa un modelo compatible con GeoCrop y predice sin entrenar aquí.</span></div>
              <input ref={modelInputRef} className="visually-hidden-input" type="file" accept=".pkl,.zip,application/zip,application/octet-stream" onChange={handleModelUpload} />
              <button type="button" className="secondary-button compact" onClick={() => modelInputRef.current?.click()} disabled={modelUploadBusy}>{modelUploadBusy ? "Validando modelo…" : "Subir modelo entrenado (.pkl o .zip)"}</button>
              <small className="training-hint">El modelo debe incluir los nombres y el orden de sus variables, compatibles con la imagen de entrada. Admite clasificadores binarios y multiclase compatibles; para perfiles distintos del Sentinel-2 histórico se requiere información del perfil. La conversión del .pkl se aísla y no tiene red; sube solo archivos propios/de confianza.</small>
              {importedModels.map((model) => {
                const protectedModel = predictions.some((prediction) => prediction.model_artifact_id === model.id);
                return <div className="imported-model-entry" key={model.id}>
                  <div className="imported-model-row"><div><strong>{model.display_name}</strong><small>{model.algorithm_id} · {model.feature_names.length} bandas · {model.classification_mode === "multiclass" ? `${(model.class_names || []).length} clases` : `umbral ${model.threshold.toFixed(2)}`}</small><small>SHA-256 {model.checksum_sha256.slice(0, 12)}… · informe {model.reported_metrics_source ? `aportado: ${model.reported_metrics_source}` : "no adjunto"}</small></div><button type="button" className="resource-delete-button" title={protectedModel ? "Se conserva porque una predicción lo utiliza" : "Eliminar modelo importado"} aria-label={`Eliminar modelo ${model.display_name}`} disabled={protectedModel || resourceDeleting} onClick={() => setResourceDeleteTarget({ kind: "imported_model", model })}><Trash2 size={14} /></button></div>
                  {Object.keys(model.reported_metrics || {}).length > 0 && <details className="model-report-details"><summary>Reporte adjunto</summary><ModelReport metrics={model.reported_metrics} /></details>}
                </div>;
              })}
            </div>}
            {experiments.length > 0 && <div className="experiment-list"><div className="training-label">Modelos y experimentos</div>{experiments.map((experiment) => {
              const isRunning = ["queued", "running", "cancelling"].includes(experiment.status);
              const isMulticlassExperiment = experiment.parameters.classification_mode === "multiclass" || recordValue(experiment.metrics.report).classification_mode === "multiclass";
              const isUsedByPrediction = Boolean(experiment.model_artifact_id && predictions.some((prediction) => prediction.model_artifact_id === experiment.model_artifact_id));
              const interruptionReason = experiment.metrics.interruption_reason;
              const job = trainingJobs[experiment.job_id];
              const progress = Math.min(100, Math.max(0, Math.round((job?.progress || 0) * 100)));
              const stage = typeof job?.parameters.stage === "string" ? job.parameters.stage : experiment.status === "queued" ? "Esperando para comenzar" : "Preparando entrenamiento";
              return <div className="experiment-entry" key={experiment.id}>
                <div className={`experiment-row ${isRunning ? "is-running" : ""}`}>
                  <span className={`experiment-status ${experiment.status}`}>{experiment.status === "succeeded" ? "✓" : experiment.status === "failed" ? "!" : "·"}</span>
                  <div className="experiment-main">
                    <strong>{experiment.algorithm_id}</strong>
                    {isRunning ? <>
                      <div className="training-progress-label"><span>{stage}</span><strong>{progress}%</strong></div>
                      <div className="training-progress-track" role="progressbar" aria-label={`Avance de entrenamiento ${experiment.algorithm_id}`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={progress}><span style={{ width: `${progress}%` }} /></div>
                      <small>{experiment.status === "cancelling" ? "Deteniendo el proceso de entrenamiento…" : job?.updated_at ? `Actividad detectada ${timeSinceUpdate(job.updated_at)}` : experiment.status === "queued" ? "En cola del servidor" : "Esperando la primera actualización"}</small>
                    </> : <small>{experiment.status === "succeeded" ? isMulticlassExperiment ? "Modelo multiclase · consulta el reporte disponible" : `F1 ${((experiment.metrics.f1_score || 0) * 100).toFixed(1)}% · Acc ${((experiment.metrics.accuracy || 0) * 100).toFixed(1)}%` : typeof interruptionReason === "string" ? interruptionReason : isUsedByPrediction ? "Modelo protegido por predicción guardada" : String(experiment.metrics.error || experiment.status)}</small>}
                  </div>
                  {["queued", "running"].includes(experiment.status) && <button type="button" className="secondary-button compact training-cancel-button" aria-label={`Cancelar entrenamiento ${experiment.algorithm_id}`} disabled={trainingCancelBusyId === experiment.id} onClick={() => handleCancelTraining(experiment)}>{trainingCancelBusyId === experiment.id ? "Cancelando…" : "Cancelar"}</button>}
                  <button type="button" className="resource-delete-button" aria-label={`Eliminar experimento/modelo ${experiment.algorithm_id}`} title={isRunning ? "No se puede eliminar mientras entrena" : isUsedByPrediction ? "El modelo está asociado a una predicción guardada" : "Eliminar experimento/modelo"} disabled={isRunning || isUsedByPrediction || resourceDeleting} onClick={() => setResourceDeleteTarget({ kind: "experiment", experiment })}><Trash2 size={14} /></button>
                </div>
                {experiment.status === "succeeded" && <details className="model-report-details"><summary>Reporte y gráficas del modelo</summary>{isMulticlassExperiment ? <MulticlassReport metrics={experiment.metrics} /> : <ModelReport metrics={experiment.metrics} />}</details>}
              </div>;
            })}</div>}
          </CollapsiblePanelSection>
          <CollapsiblePanelSection title="Google Earth Engine" icon={<Cloud size={15} />} headerEnd={<button ref={geeHelpTriggerRef} type="button" className="gee-help-trigger" aria-label="Ver instrucciones para conectar Google Earth Engine" aria-haspopup="dialog" aria-expanded={geeConnectionHelpOpen} aria-controls={geeConnectionHelpOpen ? "gee-connection-help-dialog" : undefined} title="Instrucciones de conexión" onClick={() => setGeeConnectionHelpOpen(true)}><Info size={14} aria-hidden="true" /></button>} sectionClassName="gee-section" initiallyCollapsed>
            {!project && <div className="empty-mini"><Cloud size={18} /><span>Crea un proyecto para configurar una conexión GEE.</span></div>}
            {project && <>
              <div className={`gee-connection ${geeStatus?.status === "connected" ? "connected" : ""}`}><span><span className="status-dot" />{geeStatus?.status === "connected" ? "Conectado" : geeStatus?.status === "configured" ? "Configurado" : "Sin configurar"}</span><small>{geeStatus?.source || "—"}{geeStatus?.service_account_email ? ` · ${geeStatus.service_account_email}` : ""}</small></div>
              <label className="gee-label">Proyecto Google Cloud para ejecutar<input value={geeProjectId} onChange={(event) => setGeeProjectId(event.target.value)} placeholder="ej. cerezos-batch" /></label>
              <small className="gee-task-note">Es el proyecto Cloud habilitado/registrado para que Earth Engine ejecute los cálculos. Google aplica sus permisos, cuotas y posible facturación; no lo define el JSON OAuth y puede ser distinto del proyecto propietario del asset.</small>
              <div className={`gee-drive-connection ${geeDriveStatus?.connected ? "connected" : ""}`}>
                <strong>{geeDriveStatus?.connected ? "Cuenta Google autorizada" : "Cuenta Google sin conectar"}</strong>
                <small>{geeDriveStatus?.connected ? `${geeDriveStatus.google_email} · GEE ${geeDriveStatus.gee_project_id}` : geeDriveStatus?.message || "Autoriza tu cuenta Google para recibir imágenes grandes."}</small>
                <div className="gee-actions">{geeDriveStatus?.connected ? <><button type="button" className="secondary-button compact" onClick={handleGeeConnectDrive} disabled={geeBusy || !geeProjectId.trim()}><KeyRound size={13} />Cambiar cuenta/proyecto</button><button type="button" className="secondary-button compact" onClick={handleGeeDisconnectDrive} disabled={geeBusy}>Desconectar</button></> : <button type="button" className="primary-button compact-button" onClick={handleGeeConnectDrive} disabled={geeBusy || !geeDriveStatus?.configured || !geeProjectId.trim()}><KeyRound size={13} />Conectar Google y Drive</button>}</div>
              </div>
              {geeDriveStatus?.connected && <small className="gee-task-note">El consentimiento Google quedó guardado. La primera solicitud validará que Earth Engine esté habilitado para este proyecto y que tu cuenta pueda leer el polígono; las cuotas las determina Google.</small>}
              {geeDriveStatus && project && <GeeOAuthClientSettings token={auth.token} projectId={project.id} status={geeDriveStatus} onStatusChange={setGeeDriveStatus} />}
              <details className="gee-credential-help"><summary>Opción avanzada: usar cuenta de servicio</summary><div><p>La cuenta Google conectada es la opción normal. La clave JSON solo se usa para operaciones GEE que admiten cuenta de servicio y no concede acceso automático a tu Drive personal.</p>{geeCredentialMode === "service" && <div className="gee-service-mode"><span>Modo activo: cuenta de servicio</span><button type="button" className="text-button compact" onClick={() => { setGeeCredentialMode("auto"); setGeeAssetInfo(null); }}>Volver a usar mi cuenta Google</button></div>}<div className="gee-actions"><button type="button" className="secondary-button compact" onClick={() => geeCredentialInputRef.current?.click()} disabled={geeBusy || !geeProjectId.trim()}><KeyRound size={13} />Cargar clave JSON</button><input ref={geeCredentialInputRef} className="file-input" type="file" accept=".json,application/json" onChange={handleGeeCredentials} disabled={geeBusy} /><button type="button" className="secondary-button compact" onClick={handleGeeTest} disabled={geeBusy || !geeStatus || geeStatus.status === "unconfigured"}><RefreshCw size={13} />Probar GEE</button></div></div></details>
            </>}
          </CollapsiblePanelSection>
          <CollapsiblePanelSection title="Detección de vegetación" sectionClassName="detection-section">
            <p className="detection-intro">Sube primero el GeoTIFF o el ZIP con todas las teselas de la misma exportación. Si necesitas crear la imagen con Earth Engine, abre “Importar imagen desde GEE” y luego carga aquí los archivos que recibas en Drive.</p>
            <div className="prediction-input-options" role="group" aria-label="Forma de cargar la imagen para predecir">
              <div className="prediction-input-choice"><div><strong>Un GeoTIFF</strong><small>Para una imagen individual o una sola tesela.</small></div><button type="button" className="secondary-button compact" onClick={openRasterPicker} disabled={uploadBusy}>{uploadBusy ? "Cargando imagen…" : "Seleccionar TIFF"}</button></div>
              <div className="prediction-input-choice"><div><strong>Mosaico de teselas (ZIP)</strong><small>Incluye todos los TIFF de una misma exportación; no mezcles fechas.</small></div><button type="button" className="secondary-button compact" onClick={openMosaicPicker} disabled={uploadBusy}>{mosaicUploadBusy ? "Cargando mosaico…" : uploadBusy ? "Carga en curso…" : "Seleccionar ZIP"}</button></div>
            </div>
            {mosaicUploadError && <div className="mosaic-upload-error" role="alert"><span>{mosaicUploadError}</span><button type="button" aria-label="Cerrar error de mosaico" onClick={() => setMosaicUploadError("")}><X size={14} /></button></div>}
            <details className="detection-gee-import">
              <summary>Importar imagen desde GEE <span>Solicita el stack del perfil elegido y recíbelo en Drive.</span></summary>
              <div className="detection-gee-import-content">
                <form className="gee-stack-form detection-stack-form" onSubmit={handleGeeStack}>
                  <div className="dataset-source-control gee-export-source-control">
                    <div className="training-label">Zona para la imagen <span>Esta selección es independiente del dataset de entrenamiento.</span></div>
                    <label className="gee-label">Origen del área<select value={geeStackSourceType} disabled={aoiDrawMode !== "idle" || aoiUploadBusy} onChange={(event) => {
                      const sourceType = event.target.value as "layer" | "asset" | "drawn";
                      setGeeStackSourceType(sourceType);
                      setGeeStackBufferM(sourceType === "drawn" ? "0" : "1000");
                      if (sourceType === "asset") setGeeStackAssetInfo(null);
                    }}><option value="drawn">Dibujar un polígono en el mapa</option><option value="layer">Capa vectorial cargada</option><option value="asset">Asset de Earth Engine</option></select></label>
                    {geeStackSourceType === "drawn" ? <div className="gee-drawn-source">
                      {geeAoiLayers.length > 0 && <label className="gee-label">AOI guardado<select value={geeDrawnLayerReady ? geeDrawnLayerId! : ""} onChange={(event) => setGeeDrawnLayerId(Number(event.target.value) || null)} disabled={aoiDrawMode !== "idle" || aoiUploadBusy}><option value="">Elegir AOI…</option>{geeAoiLayers.map((layer) => <option key={layer.id} value={layer.id}>{layer.name}</option>)}</select></label>}
                      <button type="button" className="secondary-button compact" onClick={beginAoiDrawing} disabled={aoiUploadBusy}>{aoiDrawMode === "idle" ? "Dibujar nuevo polígono" : "Reiniciar dibujo en el mapa"}</button>
                      {aoiDrawMode === "idle" && !geeDrawnLayerReady && <small>Dibuja y confirma el polígono en el mapa para usarlo como área de exportación.</small>}
                    </div> : geeStackSourceType === "layer" ? <>
                      {geeLabelLayers.length > 0 ? <label className="gee-label">Capa vectorial<select value={geeStackLayerReady ? geeStackLayerId! : ""} onChange={(event) => setGeeStackLayerId(Number(event.target.value) || null)}><option value="">Elegir capa…</option>{geeLabelLayers.map((layer) => <option key={layer.id} value={layer.id}>{layer.name} · {String(layer.metadata.feature_count ?? "vector")}</option>)}</select></label> : <div className="empty-mini"><span>Sube una capa vectorial desde el flujo de entrenamiento para usar su extensión aquí.</span></div>}
                    </> : <>
                      <label className="gee-label">Asset GEE de la zona<input value={geeStackAssetId} onChange={(event) => { setGeeStackAssetId(event.target.value); setGeeStackAssetInfo(null); }} placeholder="projects/.../assets/AREA_DE_INTERES" /></label>
                      <button type="button" className="text-button compact gee-inspect" onClick={handleGeeStackAssetInspect} disabled={geeStackAssetBusy || !geeStackAssetId.trim()}><Search size={13} />{geeStackAssetBusy ? "Consultando…" : "Inspeccionar asset"}</button>
                      {geeStackAssetInfo && <div className="gee-asset-summary"><strong>{geeStackAssetInfo.title}</strong><span>{geeStackAssetInfo.type} · {geeStackAssetInfo.feature_count ?? geeStackAssetInfo.band_names.length ?? 0} elementos/bandas</span></div>}
                    </>}
                  </div>
                  <div className="dataset-source-summary"><span>Área seleccionada</span><strong>{geeStackSourceType === "drawn" ? geeAoiLayers.find((layer) => layer.id === geeDrawnLayerId)?.name || "Dibuja un AOI en el mapa" : geeStackSourceType === "layer" ? geeLabelLayers.find((layer) => layer.id === geeStackLayerId)?.name || "Selecciona una capa vectorial" : geeStackAssetId.trim() || "Ingresa el asset GEE"}</strong><small>La geometría define el área que GEE procesará para esta imagen.</small></div>
                  <label className="gee-label">Año de la temporada<input type="number" min="2015" max="2100" value={geeImageYear} onChange={(event) => setGeeImageYear(event.target.value)} required /></label>
                  <FeatureContractSelect value={geeStackFeatureContract} onChange={setGeeStackFeatureContract} />
                  <div className="gee-grid"><label className="gee-label">Nubes máximas %<input type="number" min="0" max="100" step="any" value={geeImageCloudFilter} onChange={(event) => setGeeImageCloudFilter(event.target.value)} required /></label><label className="gee-label">Resolución m<input type="number" min="10" max="1000" step="1" value={geeImageScale} onChange={(event) => setGeeImageScale(event.target.value)} required /></label></div>
                  <small className="gee-task-note">Para igualar la receta del CSV, usa el mismo perfil, filtro de nubes y resolución. El sufijo de variables es 23 en ambos formularios.</small>
                  <label className="gee-label">Buffer alrededor del área (m)<input type="number" min="0" max="10000" step="1" value={geeStackBufferM} onChange={(event) => setGeeStackBufferM(event.target.value)} required /><small>{geeStackSourceType === "drawn" ? "Por defecto 0 m: GEE respetará el polígono dibujado." : "Por defecto 1.000 m para conservar el margen usado en las exportaciones actuales."}</small></label>
                  <label className="gee-label">Salida solicitada a GEE<select value={geeImageExportMode} onChange={(event) => setGeeImageExportMode(event.target.value as "automatic" | "single_file")}><option value="automatic">Automática: GEE decide si entrega un TIFF o teselas</option><option value="single_file">Intentar un solo GeoTIFF</option></select></label>
                  <p className="gee-task-note">La zona se selecciona en esta sección y no necesita polígonos etiquetados. La temporada abarca de junio del año elegido a abril del siguiente y se exporta a <code>EarthEngine</code> de {geeDriveStatus?.google_email || "tu cuenta Google conectada"}. En modo automático, GEE puede dividir el resultado en teselas. La opción de un solo archivo es un intento sujeto a los límites de tamaño de GEE; si falla, vuelve a solicitarlo en automático. Drive entrega los TIFF, no un ZIP: descarga el TIFF único o todas las teselas y, para estas últimas, súbelas agrupadas como mosaico ZIP.</p>
                  {!geeDriveStatus?.connected && <small className="dataset-builder-note">Conecta Google y Drive en “Google Earth Engine” para iniciar esta exportación.</small>}
                  {hasActiveGeeOperation && <small className="gee-operation-note">GEE está ocupado con {geeJobTitle(activeGeeOperation!)}. Cancela esa operación o espera a que termine para iniciar otra.</small>}
                  <button className="primary-button compact-button" disabled={geeBusy || hasActiveGeeOperation || !geeDriveStatus?.connected || !geeStackSourceReady || !Number.isInteger(Number(geeStackBufferM)) || Number(geeStackBufferM) < 0 || Number(geeStackBufferM) > 10000}>{geeBusy ? "Iniciando…" : hasActiveGeeOperation ? "GEE ocupado" : `Exportar stack de ${geeStackFeatureContract === DEFAULT_FEATURE_CONTRACT ? 50 : 60} bandas a Drive`}</button>
                </form>
                <GeeJobStatusPanel job={geeStackStatusJob} recentJobs={geeJobs.filter((job) => job.job_type === "gee_stack_drive_export")} onCancel={handleCancelGeeJob} cancelBusyId={geeCancelBusyId} />
              </div>
            </details>
            {canRunPrediction ? <form className="prediction-form" onSubmit={handlePrediction}>
              <div className="training-label">Predicción raster <span>{selectedPredictionIsMulticlass ? "Clasifica la imagen con las clases del modelo." : "Genera probabilidad, máscara y polígonos sobre el GeoTIFF elegido."}</span></div>
              <div className="prediction-controls">
                <select aria-label="Raster de entrada" value={predictionLayerId || ""} onChange={(event) => { setPredictionLayerId(Number(event.target.value) || null); setTesseraCoordinateConsent(false); }} disabled={tesseraPreparationInProgress}><option value="">Elegir GeoTIFF o mosaico…</option>{predictionRasterLayersNewestFirst(layers).map((layer) => <option key={layer.id} value={layer.id}>{predictionRasterOptionLabel(layer)}</option>)}</select>
                <small className="dataset-builder-note">Las cargas más recientes aparecen primero. El número y la fecha distinguen imágenes con nombres similares.</small>
                <select aria-label="Modelo para predicción" value={predictionModelSelection || ""} onChange={(event) => {
                  const selection = event.target.value || null;
                  setPredictionModelSelection(selection);
                  setTesseraCoordinateConsent(false);
                  if (!selection) { setPredictionThreshold("0.5"); return; }
                  const [kind, id] = selection.split(":", 2);
                  const imported = kind === "artifact" ? importedModels.find((model) => model.id === id) : null;
                  const experiment = kind === "experiment" ? experiments.find((item) => item.id === id) : null;
                  const reportThreshold = recordValue(recordValue(recordValue(experiment?.metrics).report).threshold).value;
                  const storedThreshold = imported?.threshold ?? recordValue(experiment?.metrics).decision_threshold ?? reportThreshold;
                  const resolvedThreshold = Number(storedThreshold);
                  setPredictionThreshold(String(Number.isFinite(resolvedThreshold) && resolvedThreshold >= 0 && resolvedThreshold <= 1 ? resolvedThreshold : 0.5));
                }} disabled={tesseraPreparationInProgress}><option value="">Elegir modelo…</option>{experiments.filter((experiment) => experiment.status === "succeeded").map((experiment) => <option key={experiment.id} value={`experiment:${experiment.id}`}>{predictionExperimentLabel(experiment, algorithms.find((algorithm) => algorithm.id === experiment.algorithm_id)?.display_name || experiment.algorithm_id, datasets.find((dataset) => dataset.id === experiment.dataset_id))}</option>)}{importedModels.map((model) => <option key={model.id} value={`artifact:${model.id}`}>{importedPredictionModelLabel(model, algorithms.find((algorithm) => algorithm.id === model.algorithm_id)?.display_name || model.algorithm_id)}</option>)}</select>
              </div>
              {selectedPredictionModelLabel && <div className="prediction-model-summary" aria-live="polite"><strong>Modelo seleccionado</strong><span>{selectedPredictionModelLabel}</span><small>F1/Acc corresponden a la validación interna; en multiclase se muestra F1 macro. En modelos importados, las métricas son las informadas en el paquete.</small></div>}
              {tesseraModelSelected && <div className="mosaic-coverage tessera-preparation-panel">
                <strong>Modelo TESSERA · v1.1/dClimate · 2024</strong>
                {predictionRasterIsTesseraReady ? <span>Este GeoTIFF ya coincide con el contrato del modelo. Puedes ejecutar la predicción directamente.</span> : <>
                  <span>{expectedTesseraBandCount === 188 ? "Para predecir, se conservarán las 60 bandas Sentinel‑2 + Sentinel‑1 y se añadirán 128 embeddings TESSERA (188 variables en total)." : "Para predecir, hay que añadir 128 embeddings TESSERA a la grilla del TIFF Sentinel‑2 + Sentinel‑1 de 60 bandas."} GeoCrop usará el año validado en este piloto: 2024.</span>
                  {predictionLayerId && tesseraSourceBandCount !== 60 && <span>El raster elegido tiene {tesseraSourceBandCount || 0} bandas. Selecciona el GeoTIFF original Sentinel‑2 + Sentinel‑1 de 60 bandas.</span>}
                  {predictionInputLayer && <label className="evaluation-attestation"><input type="checkbox" checked={tesseraCoordinateConsent} onChange={(event) => setTesseraCoordinateConsent(event.target.checked)} disabled={tesseraPreparationInProgress} /><span>Autorizo la consulta: GeoCrop procesa las coordenadas localmente para leer los bloques necesarios del catálogo público TESSERA (data.source.coop). Las solicitudes HTTP pueden revelar qué bloques geográficos se consultaron; el servicio no recibe los píxeles, bandas, etiquetas ni nombres de archivo.</span></label>}
                  <button type="button" className="secondary-button compact" onClick={handleTesseraPreparation} disabled={!predictionLayerId || !selectedPredictionArtifactId || tesseraSourceBandCount !== 60 || !tesseraCoordinateConsent || tesseraPreparationBusy || tesseraPreparationInProgress}>
                    {tesseraPreparationBusy ? "Enviando preparación…" : tesseraPreparationInProgress ? "Preparación en curso…" : "Preparar GeoTIFF con TESSERA"}
                  </button>
                </>}
                {tesseraPreparationJobMatches && tesseraPreparationInProgress && <div className={`prediction-status ${tesseraPreparationJob?.status === "cancelling" ? "cancelling" : "running"}`} role="status" aria-live="polite" aria-atomic="true" aria-busy="true">
                  <div className="prediction-status-heading"><span className="prediction-spinner" aria-hidden="true" /><strong>Preparando imagen · {Math.round(tesseraPreparationJob!.progress * 100)}%</strong><button type="button" className="prediction-cancel-button" onClick={handleCancelTesseraPreparation} disabled={tesseraCancelBusy || tesseraPreparationJob?.status === "cancelling"} aria-label="Cancelar preparación TESSERA" title="Cancelar preparación TESSERA"><X size={12} aria-hidden="true" /><span>{tesseraCancelBusy ? "Solicitando…" : tesseraPreparationJob?.status === "cancelling" ? "Cancelando…" : "Cancelar"}</span></button></div>
                  <div className="prediction-progress" role="progressbar" aria-label="Avance de preparación TESSERA" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(tesseraPreparationJob!.progress * 100)}><span style={{ width: `${Math.round(tesseraPreparationJob!.progress * 100)}%` }} /></div>
                  <p>{String(tesseraPreparationJob!.parameters.stage || "Preparando embeddings")}</p>
                </div>}
                {tesseraPreparationJobMatches && tesseraPreparationJob?.status === "failed" && <div className="prediction-status failed" role="status"><strong>No se pudo preparar la imagen TESSERA.</strong><p>{tesseraPreparationJob.error_message || "Revisa el GeoTIFF y vuelve a intentarlo."}</p></div>}
                {predictionRasterIsTesseraReady && tesseraPreparationJobMatches && tesseraPreparationJob?.status === "succeeded" && <span>Imagen preparada y seleccionada. Pulsa «Ejecutar predicción» cuando quieras continuar.</span>}
                {tesseraPreparationJobMatches && tesseraPreparationJob?.status === "cancelled" && <span>Preparación cancelada; puedes volver a iniciarla si lo deseas.</span>}
              </div>}
              {selectedPredictionIsMulticlass ? <small className="training-hint">La clasificación multiclase no usa un umbral elegido aquí. La confianza máxima no debe interpretarse como probabilidad calibrada.</small> : <label className="training-label prediction-threshold-control">Umbral de detección<input aria-label="Umbral de detección" type="number" min="0" max="1" step="0.01" value={predictionThreshold} onChange={(event) => setPredictionThreshold(event.target.value)} required /><span>Se inicia con el umbral del modelo. Subirlo suele reducir detecciones, pero puede omitir cerezas; compáralo con polígonos de referencia confirmados.</span></label>}
              {predictionMosaicTileCount !== null && <div className="mosaic-coverage" role="note"><strong>Mosaico cargado · {predictionMosaicTileCount} {predictionMosaicTileCount === 1 ? "tesela" : "teselas"}</strong><span>La predicción cubrirá el mosaico completo de las teselas incluidas. Verifica que el ZIP contenga todas las teselas de Drive para cubrir toda la zona exportada.</span></div>}
              {predictionInputLayer && isIsolatedGeeTile(predictionInputLayer) && <div className="prediction-tile-warning" role="note"><strong>GeoTIFF aislado · cobertura parcial</strong><span>Este archivo es solo una tesela espacial de la exportación GEE. La predicción cubrirá esta parte, no la zona completa. Sube todas las teselas juntas como mosaico ZIP para cubrir la exportación.</span></div>}
              <button className="primary-button compact-button" disabled={!predictionLayerId || !predictionModelSelection || predictionInProgress || tesseraPreparationInProgress || (tesseraModelSelected && !predictionRasterIsTesseraReady)}>{predictionBusy ? "Enviando solicitud…" : predictionInProgress ? "Predicción en curso…" : tesseraPreparationInProgress ? "Esperando preparación TESSERA…" : tesseraModelSelected && !predictionRasterIsTesseraReady ? "Prepara el GeoTIFF para predecir" : "Ejecutar predicción"}</button>
              {(predictionBusy || latestPrediction) && <div className={"prediction-status " + (predictionBusy ? "running" : latestPrediction?.status || "")} role="status" aria-live="polite" aria-atomic="true" aria-busy={predictionInProgress}>
                <div className="prediction-status-heading"><span className={predictionInProgress ? "prediction-spinner" : "prediction-status-dot"} aria-hidden="true" /><strong>{predictionBusy ? "Enviando a GeoCrop…" : predictionStatusLabel(latestPrediction?.status || "")}</strong>{!predictionBusy && latestPrediction && ["queued", "running"].includes(latestPrediction.status) && <button type="button" className="prediction-cancel-button" onClick={handleCancelPrediction} disabled={predictionCancelBusy} aria-label="Cancelar predicción" title="Cancelar predicción"><X size={12} aria-hidden="true" /><span>{predictionCancelBusy ? "Solicitando…" : "Cancelar"}</span></button>}</div>
                <p>{predictionBusy ? "Preparando la solicitud." : latestPrediction?.status === "queued" ? "La predicción está en cola y comenzará en breve." : latestPrediction?.status === "running" ? "GeoCrop está procesando el GeoTIFF. Puedes cancelar; se detendrá en el siguiente punto seguro." : latestPrediction?.status === "cancelling" ? "Se recibió la solicitud. GeoCrop está deteniendo el proceso y limpiando los archivos parciales." : latestPrediction?.status === "cancelled" ? "Predicción cancelada. Los resultados parciales se descartaron." : latestPrediction?.status === "succeeded" ? latestPredictionIsMulticlass ? "Predicción completada. Consulta las capas disponibles." : "Resultados listos: " + (latestPrediction.summary.polygon_count ?? 0) + " polígonos. Consulta las capas disponibles." : latestPrediction?.status === "failed" ? String(latestPrediction.summary.error || "La predicción no pudo completarse.") : ""}</p>
                {latestPrediction?.status === "succeeded" && layers.some((layer) => layer.id === latestPrediction.vector_layer_id && isLargePredictionVector(layer) && !activeLayerIds.includes(layer.id)) && <p>La capa de polígonos es grande. Para verla, actívala desde «Capas»; puede tardar en dibujarse.</p>}
                {predictionBusy ? <p className="prediction-progress-label">Enviando solicitud…</p> : predictionInProgress && <>
                  <div className="prediction-progress-label"><span>{predictionStage}</span><strong>{predictionProgressPercent}%</strong></div>
                  <div className="prediction-progress" role="progressbar" aria-label="Avance de la predicción" aria-valuemin={0} aria-valuemax={100} aria-valuenow={predictionProgressPercent} aria-valuetext={`${predictionProgressPercent}% · ${predictionStage}`}><span style={{ width: `${predictionProgressPercent}%` }} /></div>
                </>}
              </div>}
              {predictions.length > 0 && <details className="prediction-history"><summary>Historial de predicciones ({predictions.length})</summary><div className="prediction-history-list">{predictions.map((item) => {
                const active = ["queued", "running", "cancelling"].includes(item.status);
                return <div className="prediction-history-row" key={item.id}><div><strong>{predictionStatusLabel(item.status)}</strong><small>{new Date(item.created_at).toLocaleString()} · {item.id.slice(0, 8)}</small></div><button type="button" className="resource-delete-button" aria-label={`Eliminar predicción ${item.id.slice(0, 8)}`} title={active ? "Espera a que termine o cancélala antes de eliminarla" : "Eliminar predicción y sus resultados"} disabled={active || predictionDeleting} onClick={() => setPredictionDeleteTarget(item)}><Trash2 size={13} /></button></div>;
              })}</div></details>}
            </form> : <div className="empty-mini"><Activity size={18} /><span>{detectionSetupMessage}</span></div>}
            <details className="spatial-evaluation-section" onToggle={(event) => setEvaluationOpen(event.currentTarget.open)}>
              <summary>Evaluar calidad con referencia independiente <span>Compara los valores de probabilidad con polígonos que tienen etiquetas de terreno verificadas.</span></summary>
              <div className="evaluation-explainer"><strong>¿Qué hace?</strong><p>Contrasta el raster de probabilidad de una predicción binaria con los polígonos de una capa vectorial. Informa precisión, recall, F1, especificidad, exactitud balanceada y curvas ROC/precisión-recall. No vuelve a entrenar el modelo.</p><ol><li>Elige una predicción terminada y una capa de referencia.</li><li>Selecciona el campo con las especies/etiquetas y la clase positiva.</li><li>Para cerezo, puedes tratar todas las demás etiquetas no vacías como negativas.</li></ol><p>Solo cuenta píxeles válidos dentro de los polígonos; las zonas sin etiqueta, solapes y NoData se excluyen. Usa referencia independiente del entrenamiento y del ajuste del umbral para que las métricas midan generalización.</p></div>
              <form className="spatial-evaluation-form" onSubmit={handleCreateModelEvaluation}>
                <label className="training-label">Predicción binaria a evaluar<select value={eligibleEvaluationPredictions.some((item) => item.id === evaluationPredictionId) ? evaluationPredictionId : ""} onChange={(event) => setEvaluationPredictionId(event.target.value)} required><option value="">Selecciona predicción completada…</option>{eligibleEvaluationPredictions.map((item) => <option key={item.id} value={item.id}>{new Date(item.created_at).toLocaleString()} · {item.id.slice(0, 8)}</option>)}</select></label>
                <label className="training-label">Capa vectorial de referencia<select value={evaluationReferenceLayerId || ""} onChange={(event) => { const nextId = Number(event.target.value) || null; setEvaluationReferenceLayerId(nextId); const layer = evaluationReferenceLayers.find((item) => item.id === nextId); const fields = Array.isArray(layer?.metadata.properties) ? layer.metadata.properties.map(String) : []; setEvaluationLabelField(fields.find((field) => LABEL_FIELD_PRIORITY.test(field)) || fields[0] || ""); if (layer && !geojson[layer.id]) loadVector(layer).catch((err) => setError(err.message)); }} required><option value="">Selecciona polígonos etiquetados…</option>{evaluationReferenceLayers.map((layer) => <option key={layer.id} value={layer.id}>{layer.name}</option>)}</select></label>
                <label className="training-label">Campo con las etiquetas<select value={evaluationLabelField} onChange={(event) => setEvaluationLabelField(event.target.value)} required><option value="">Selecciona campo…</option>{evaluationLabelFields.map((field) => <option key={field} value={field}>{field}</option>)}</select></label>
                {evaluationReferenceLayerId && <small className="evaluation-label-values">{!geojson[evaluationReferenceLayerId] ? "Leyendo etiquetas de la capa…" : evaluationFieldCategories.length ? `Valores en este campo: ${evaluationFieldCategories.slice(0, 8).map((item) => item.label).join(", ")}${evaluationFieldCategories.length > 8 ? ", …" : ""}` : "No hay valores de clase detectables en este campo. Revisa que hayas elegido la columna correcta."}</small>}
                <div className="evaluation-class-inputs"><label className="training-label">Etiqueta positiva<input value={evaluationPositiveLabel} onChange={(event) => setEvaluationPositiveLabel(event.target.value)} required /></label><label className="training-label">Cómo definir negativos<select value={evaluationNegativeMode} onChange={(event) => setEvaluationNegativeMode(event.target.value as "explicit" | "other")}><option value="other">Todas las demás etiquetas</option><option value="explicit">Una etiqueta específica</option></select></label></div>
                {evaluationNegativeMode === "explicit" ? <label className="training-label">Etiqueta negativa<input value={evaluationNegativeLabel} onChange={(event) => setEvaluationNegativeLabel(event.target.value)} required /></label> : <p className="evaluation-negative-rule">La etiqueta positiva “{evaluationPositiveLabel || "…"}” será clase 1. Cada otro valor no vacío del campo será clase 0; los valores vacíos se excluirán.</p>}
                <label className="evaluation-attestation"><input type="checkbox" checked={evaluationIndependent} onChange={(event) => setEvaluationIndependent(event.target.checked)} required /><span>Confirmo que los polígonos positivo y negativo están revisados y no se usaron para entrenar, ajustar el umbral ni elegir este modelo.</span></label>
                <small className="training-hint">El umbral aplicado es el guardado en esta predicción. Esta prueba técnica verifica la comparación; la calidad científica depende de que la referencia sea realmente independiente.</small>
                <button className="secondary-button compact" disabled={evaluationBusy || !evaluationPredictionId || !evaluationReferenceLayerId || !evaluationLabelField.trim() || !evaluationPositiveLabel.trim() || (evaluationNegativeMode === "explicit" && (!evaluationNegativeLabel.trim() || evaluationPositiveLabel.trim() === evaluationNegativeLabel.trim())) || !evaluationIndependent}>{evaluationBusy ? "Iniciando evaluación…" : "Evaluar predicción"}</button>
              </form>
              {evaluationJobs.slice(0, 5).map((job) => <div className="evaluation-history-row" key={job.id}><details className="evaluation-history-entry"><summary><span>{job.status === "succeeded" ? "✓" : job.status === "failed" ? "!" : "·"} Validación · {new Date(job.created_at).toLocaleString()}</span><small>{job.status === "succeeded" ? String(recordValue(job.parameters.report).status || "completada") : job.status === "running" ? `${Math.round(job.progress * 100)}% · ${String(job.parameters.stage || "en proceso")}` : job.status}</small></summary><SpatialEvaluationReport job={job} /></details><button type="button" className="evaluation-delete-button" onClick={() => setEvaluationDeleteTarget(job)} disabled={evaluationDeletingId === job.id || ["queued", "running", "cancelling"].includes(job.status)} title={["queued", "running", "cancelling"].includes(job.status) ? "Espera a que termine para eliminar el registro" : "Eliminar registro del historial"} aria-label={`Eliminar evaluación ${new Date(job.created_at).toLocaleString()}`}><Trash2 size={14} /></button></div>)}
            </details>
          </CollapsiblePanelSection>
          <CollapsiblePanelSection title="Herramientas" sectionClassName="tools-section" initiallyCollapsed>
            <button type="button" className={`tool-row ${activeMapTool === "measure" ? "active" : ""}`} aria-pressed={activeMapTool === "measure"} disabled={aoiDrawMode !== "idle"} onClick={() => setActiveMapTool((current) => current === "measure" ? null : "measure")}><Ruler size={15} /><span className="tool-key">M</span><span>Medir distancia</span><small>{activeMapTool === "measure" ? "Clic en el mapa" : "Activar"}</small></button>
            {measurementPoints.length > 0 && <div className="map-tool-readout"><strong>{measurementLabel}</strong><span>{measurementPoints.length} puntos · distancia sobre la superficie terrestre</span><button type="button" onClick={() => setMeasurementPoints([])}>Borrar medición</button></div>}
            <button type="button" className={`tool-row ${activeMapTool === "select" ? "active" : ""}`} aria-pressed={activeMapTool === "select"} disabled={aoiDrawMode !== "idle" || !activeLayers.some((layer) => layer.layer_type === "vector")} onClick={() => setActiveMapTool((current) => current === "select" ? null : "select")}><MousePointer2 size={15} /><span className="tool-key">S</span><span>Seleccionar entidades</span><small>{activeMapTool === "select" ? "Clic en polígono" : "Activar"}</small></button>
            {selectedMapFeature && <div className="map-tool-readout selected-feature-readout"><div><strong>{selectedMapFeature.layer.name}</strong><button type="button" aria-label="Limpiar entidad seleccionada" onClick={() => setSelectedMapFeature(null)}><X size={13} /></button></div><dl>{Object.entries(selectedFeatureProperties).slice(0, 10).map(([field, value]) => <Fragment key={field}><dt>{field}</dt><dd title={displayFeatureValue(value)}>{displayFeatureValue(value)}</dd></Fragment>)}</dl><small>Se muestran hasta 10 atributos.</small></div>}
            <p className="tool-note">La medición usa distancia geodésica aproximada entre vértices. La selección funciona sobre entidades de capas vectoriales visibles; al seleccionar una se muestran sus atributos.</p>
          </CollapsiblePanelSection>
        </aside>
        <main className="map-stage">
          <div className="map-toolbar"><div className="map-toolbar-status"><span className="status-dot" /> <strong>{project ? "Visor geoespacial" : "Crea un proyecto"}</strong><span className="muted"> · {activeLayers.length} capas visibles</span></div><div className="map-actions"><button type="button" className={`map-tool-button ${layerPanelOpen ? "active" : ""}`} onClick={() => setLayerPanelOpen((open) => !open)} aria-pressed={layerPanelOpen}><Layers3 size={15} />Capas</button><label className="map-base-control"><select aria-label="Mapa base" value={mapBase} onChange={(event) => setMapBase(event.target.value as "streets" | "satellite")}><option value="streets">Callejero</option><option value="satellite">Satélite</option></select></label><span className="crs-badge">EPSG:4326</span><button type="button" className="secondary-button compact" title="Encuadrar todas las capas visibles" onClick={() => {
            const extents = activeLayers.map(getLayerExtent).filter((extent): extent is [number, number, number, number] => extent !== null);
            if (extents.length) {
              const west = Math.min(...extents.map(([value]) => value));
              const south = Math.min(...extents.map(([, value]) => value));
              const east = Math.max(...extents.map(([, , value]) => value));
              const north = Math.max(...extents.map(([, , , value]) => value));
              setFitBounds([[south, west], [north, east]]);
            } else setFitBounds(null);
            setGlobalViewRevision((revision) => revision + 1);
          }}>Ajustar vista</button></div></div>
          <input ref={layerInputRef} className="file-input" type="file" accept=".geojson,.json,.tif,.tiff,.zip" onChange={handleUpload} disabled={uploadBusy} />
          <input ref={rasterInputRef} className="file-input" type="file" accept=".tif,.tiff,image/tiff" aria-label="GeoTIFF individual para predicción" onChange={handleRasterUpload} disabled={uploadBusy} />
          <input ref={mosaicInputRef} className="file-input" type="file" accept=".zip,application/zip,application/x-zip-compressed" aria-label="ZIP de mosaico GeoTIFF" onChange={handleMosaicUpload} disabled={uploadBusy} />
          <MapContainer center={[-33.45, -70.65]} zoom={5} className="map-container" zoomControl={false} scrollWheelZoom={true} wheelPxPerZoomLevel={120} zoomSnap={0.25} zoomDelta={1} preferCanvas={true}><TileLayer attribution={mapBase === "satellite" ? 'Tiles &copy; Esri — Sources: Esri, Maxar, Earthstar Geographics, and the GIS User Community' : '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'} url={mapBase === "satellite" ? "https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}" : "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"} /><ZoomControl position="bottomright" /><ViewportObserver onChange={setMapViewport} /><FitBounds bounds={fitBounds} revision={globalViewRevision} /><AoiDrawingEvents active={aoiDrawMode === "drawing"} onVertex={addAoiVertex} /><MapToolEvents active={activeMapTool === "measure" && aoiDrawMode === "idle"} onMeasurePoint={(point) => setMeasurementPoints((current) => [...current, point])} /><LayerPaneStack layers={orderedLayers} />{activeLayers.map((layer) => {
            const layerIndex = orderedLayers.findIndex((item) => item.id === layer.id);
            const viewportEntry = isViewportVector(layer) ? viewportGeojson[layer.id] : undefined;
            const viewportEntryMatches = viewportEntry?.bounds === mapViewport;
            const completeViewportData = viewportEntryMatches && !viewportEntry?.partial ? viewportEntry.data : undefined;
            const layerData = layer.layer_type === "vector" ? (isViewportVector(layer) ? completeViewportData : geojson[layer.id]) : undefined;
            const featureCount = layerData && typeof layerData === "object" && "features" in layerData && Array.isArray((layerData as { features?: unknown }).features)
              ? (layerData as { features: unknown[] }).features.length
              : 0;
            const vectorInteractionsEnabled = featureCount > 0 && featureCount <= 2_000;
            const renderPane = layerPanes.get(layer.id);
            return <MapLayerRenderer
              key={layerPaneName(layer.id)}
              layer={layer}
              paneName={renderPane?.name || layerPaneName(layer.id)}
              paneZIndex={renderPane?.zIndex || 450 + 2 * (orderedLayers.length - layerIndex)}
              color={layerColorOverrides[layer.id] || defaultVectorColor(layer)}
              data={layerData}
              dataRevision={isViewportVector(layer) ? viewportGeojson[layer.id]?.bounds : undefined}
              previewUrl={layer.layer_type === "raster" ? rasterPreviews[layer.id] : undefined}
              inspectFeatures={selectedLayerId === layer.id && vectorInteractionsEnabled}
              selectionEnabled={activeMapTool === "select" && aoiDrawMode === "idle" && layer.layer_type === "vector" && vectorInteractionsEnabled}
              onFeatureSelect={handleMapFeatureSelect}
              featureView={vectorLayerViews[layer.id]}
              highResolutionEnabled={highResolutionLayerIds.includes(layer.id)}
              authToken={auth.token}
              previewBands={rasterAppliedBands[layer.id] || defaultPreviewBandIndexes(layer)}
              onRasterTileError={handleRasterTileError}
              onOverviewStatus={handleVectorOverviewStatus}
            />;
          })}{selectedMapFeature && aoiDrawMode === "idle" && <Pane name="tool-selection-highlight" style={{ zIndex: 840 }}><GeoJSON data={selectedMapFeature.feature as any} interactive={false} style={{ color: "#ecfaff", weight: 4, opacity: 1, fillColor: "#16d9ed", fillOpacity: 0.24 }} /></Pane>}{measurementPoints.length > 0 && aoiDrawMode === "idle" && <Pane name="tool-measurement" style={{ zIndex: 850 }}>
            {measurementPoints.length >= 2 && <Polyline positions={measurementPoints} interactive={false} pathOptions={{ color: "#ffe66d", weight: 3, dashArray: "7 5" }} />}
            {measurementPoints.map((point, index) => <CircleMarker key={`${index}-${point[0]}-${point[1]}`} center={point} radius={5} interactive={false} pathOptions={{ color: "#172126", fillColor: "#ffe66d", fillOpacity: 1, weight: 2 }} />)}
          </Pane>}{aoiDrawMode !== "idle" && <Pane name="aoi-draft" style={{ zIndex: 800 }}>
            {aoiDrawMode === "closed" && aoiVertices.length >= 3 ? <Polygon positions={aoiVertices} interactive={false} pathOptions={{ color: "#00c6e8", fillColor: "#00c6e8", fillOpacity: 0.23, weight: 3 }} /> : aoiVertices.length >= 2 ? <Polyline positions={aoiVertices} interactive={false} pathOptions={{ color: "#00c6e8", weight: 3, dashArray: "6 5" }} /> : null}
            {aoiVertices.map((vertex, index) => <CircleMarker key={`${index}-${vertex[0]}-${vertex[1]}`} center={vertex} radius={5} interactive={false} pathOptions={{ color: "#10252a", fillColor: "#00e2fa", fillOpacity: 1, weight: 2 }} />)}
          </Pane>}{!layers.length && aoiDrawMode === "idle" && <EmptyMap hasProject={Boolean(project)} onUpload={project ? openLayerPicker : () => setShowProjectForm(true)} />}</MapContainer>
          <div className="map-overlays">
            {viewportLayers.some((layer) => viewportMessages[layer.id]) && <div className="viewport-status" role="status">{viewportLayers.filter((layer) => viewportMessages[layer.id]).map((layer) => <p key={layer.id}><strong>{layer.name}:</strong> {viewportMessages[layer.id]}</p>)}</div>}
            {aoiDrawMode !== "idle" && <section className="map-panel aoi-drawing-panel" aria-label="Dibujo de AOI para GEE" onClick={(event) => event.stopPropagation()}>
              <strong>{aoiDrawMode === "drawing" ? "Dibuja el AOI en el mapa" : "AOI cerrado · revisa la zona"}</strong>
              <p>{aoiDrawMode === "drawing" ? "Añade vértices con clics en el mapa o ingresando coordenadas. Luego cierra el polígono." : "Confirma la zona para guardarla como una capa AOI y seleccionarla para la exportación a Drive desde Detección."}</p>
              <small role="status" aria-live="polite">{aoiVertices.length} {aoiVertices.length === 1 ? "vértice" : "vértices"} · WGS84 (EPSG:4326)</small>
              {aoiDrawMode === "drawing" && <div className="aoi-coordinate-entry">
                <label>Latitud<input type="number" min="-90" max="90" step="any" value={aoiLatitude} onChange={(event) => setAoiLatitude(event.target.value)} aria-label="Latitud del vértice" /></label>
                <label>Longitud<input type="number" min="-180" max="180" step="any" value={aoiLongitude} onChange={(event) => setAoiLongitude(event.target.value)} aria-label="Longitud del vértice" /></label>
                <button type="button" className="secondary-button compact" onClick={addAoiVertexFromCoordinates} disabled={aoiUploadBusy || !aoiLatitude.trim() || !aoiLongitude.trim()}>Agregar vértice</button>
              </div>}
              <div className="aoi-drawing-actions">
                <button type="button" className="secondary-button compact" onClick={() => { setAoiVertices((current) => current.slice(0, -1)); setAoiDrawMode("drawing"); }} disabled={!aoiVertices.length || aoiUploadBusy}>Deshacer vértice</button>
                <button type="button" className="secondary-button compact" onClick={() => { setAoiVertices([]); setAoiDrawMode("drawing"); }} disabled={!aoiVertices.length || aoiUploadBusy}>Borrar trazado</button>
                <button type="button" className="secondary-button compact" onClick={() => { setAoiVertices([]); setAoiLatitude(""); setAoiLongitude(""); setAoiDrawMode("idle"); }} disabled={aoiUploadBusy}>Cancelar</button>
                {aoiDrawMode === "drawing" ? <button type="button" className="primary-button compact-button" onClick={closeAoiDrawing} disabled={aoiUploadBusy}>Cerrar polígono</button> : <button type="button" className="primary-button compact-button" onClick={uploadDrawnAoi} disabled={aoiUploadBusy}>{aoiUploadBusy ? "Subiendo AOI…" : "Confirmar y subir AOI"}</button>}
              </div>
            </section>}
            {aoiDrawMode === "idle" && <MapSummary activeLayers={activeLayers.length} totalLayers={layers.length} readyModels={experiments.filter((experiment) => experiment.status === "succeeded").length} prediction={predictions[0] || null} />}
            {aoiDrawMode === "idle" && layerPanelOpen && <MapLayerPanel layers={orderedLayers} activeLayerIds={activeLayerIds} selectedLayerId={selectedLayerId} selectedForRemovalIds={selectedForRemovalIds} selectionMode={layerSelectionMode} project={project} uploadBusy={uploadBusy} removingLayerId={removingLayerId} onUpload={openLayerPicker} onCreateProject={() => setShowProjectForm(true)} onSelect={selectLayer} onToggle={toggleLayer} onRemove={(layer) => confirmLayersForRemoval([layer])} onMove={moveLayer} onMoveTo={moveLayerTo} onToggleSelectionMode={toggleLayerSelectionMode} onToggleSelected={toggleLayerForRemoval} onSelectVisible={selectVisibleLayers} onClearSelection={() => setSelectedForRemovalIds([])} onRemoveSelected={() => confirmLayersForRemoval(layers.filter((layer) => selectedForRemovalIds.includes(layer.id)))} />}
            {aoiDrawMode === "idle" && selectedLayer && <LayerInspector key={selectedLayer.id} layer={selectedLayer} onClose={() => setSelectedLayerId(null)} onRename={openLayerRename} layerColor={layerColorOverrides[selectedLayer.id] || defaultVectorColor(selectedLayer)} onLayerColorChange={(color) => {
              setLayerColorOverrides((current) => ({ ...current, [selectedLayer.id]: color }));
              if (project) saveLayerColor(auth.user.id, project.id, selectedLayer.id, color);
            }} previewBands={previewBandSelections[selectedLayer.id] || defaultPreviewBandIndexes(selectedLayer)} previewBusy={previewBusyLayerId === selectedLayer.id} onPreviewBandsChange={(bands) => setPreviewBandSelections((current) => ({ ...current, [selectedLayer.id]: bands }))} onApplyPreviewBands={applyRasterPreviewBands} highResolutionEnabled={highResolutionLayerIds.includes(selectedLayer.id)} onToggleHighResolution={(layer) => setHighResolutionLayerIds((current) => current.includes(layer.id) ? current.filter((id) => id !== layer.id) : [...current, layer.id])} geojsonData={selectedLayerGeojson} vectorView={vectorLayerViews[selectedLayer.id]} overviewMessage={selectedLayerOverviewMessage} dataPartial={selectedLayerDataPartial} onApplyVectorView={(layerId, view) => setVectorLayerViews((current) => ({ ...current, [layerId]: { ...view, revision: (current[layerId]?.revision || 0) + 1 } }))} />}
          </div>
          {error && <div className="toast-error" role="alert"><span>{error}</span><button type="button" aria-label="Cerrar aviso" onClick={() => setError("")}><X size={15} /></button></div>}
          {successToast && !error && <div key={successToast.id} className="toast-success" role="status" aria-live="polite" aria-atomic="true"><span aria-hidden="true">✓</span><div><strong>GeoTIFF listo para predecir</strong><span>{successToast.message}</span></div></div>}
          <footer className="statusbar"><span><span className="status-dot" /> API conectada</span><span>Mapa base: {mapBase === "satellite" ? "Satélite · Esri" : "Callejero · OpenStreetMap"}</span><span>Capas: {layers.length}</span><span>Extensión: automática por capa</span></footer>
        </main>
      </div>
      {resourceDeleteTarget && (() => {
        const isDataset = resourceDeleteTarget.kind === "dataset";
        const isExperiment = resourceDeleteTarget.kind === "experiment";
        const linkedExperiments = isDataset ? experiments.filter((experiment) => experiment.dataset_id === resourceDeleteTarget.dataset.id) : [];
        const selectedExperiment = isExperiment ? resourceDeleteTarget.experiment : null;
        const selectedImportedModel = resourceDeleteTarget.kind === "imported_model" ? resourceDeleteTarget.model : null;
        const isRunning = Boolean(selectedExperiment && (selectedExperiment.status === "queued" || selectedExperiment.status === "running"));
        const isUsedByPrediction = Boolean(selectedExperiment?.model_artifact_id && predictions.some((prediction) => prediction.model_artifact_id === selectedExperiment.model_artifact_id));
        const importedModelUsed = Boolean(selectedImportedModel && predictions.some((prediction) => prediction.model_artifact_id === selectedImportedModel.id));
        const title = isDataset ? resourceDeleteTarget.dataset.name : isExperiment ? `${selectedExperiment!.algorithm_id} · ${selectedExperiment!.status}` : selectedImportedModel!.display_name;
        const blocked = isDataset ? linkedExperiments.length > 0 : isExperiment ? isRunning || isUsedByPrediction : importedModelUsed;
        const resourceType = isDataset ? "dataset" : isExperiment ? "entrenamiento" : "modelo importado";
        return <div className="modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget && !resourceDeleting) setResourceDeleteTarget(null); }}><section className="modal-card delete-resource-dialog" role="dialog" aria-modal="true" aria-labelledby="delete-resource-title"><div className="modal-heading"><div><p className="eyebrow">Eliminar {resourceType}</p><h2 id="delete-resource-title">¿Eliminar “{title}”?</h2></div><button type="button" className="icon-button" aria-label="Cerrar confirmación" onClick={() => setResourceDeleteTarget(null)} disabled={resourceDeleting}><X /></button></div>
          <p className="delete-layer-copy">{isDataset ? "Se quitará el dataset de este proyecto y se limpiará su CSV local administrado por GeoCropAI." : isExperiment ? "Se quitarán el experimento y el archivo del modelo si ya no está referenciado por una predicción." : "Se quitará el paquete portable de este proyecto."}</p>
          {isDataset && linkedExperiments.length > 0 && <p className="resource-delete-warning">Este dataset todavía está asociado a {linkedExperiments.length} modelo(s)/experimento(s). Elimínalos primero para conservar la integridad del historial.</p>}
          {!isDataset && isRunning && <p className="resource-delete-warning">El entrenamiento sigue en curso y no se puede eliminar todavía.</p>}
          {!isDataset && isUsedByPrediction && <p className="resource-delete-warning">Una predicción guardada utiliza este modelo. Se conserva para mantener la trazabilidad.</p>}
          {selectedImportedModel && importedModelUsed && <p className="resource-delete-warning">Una predicción guardada utiliza este modelo. Se conserva para mantener la trazabilidad.</p>}
          <div className="modal-actions"><button ref={resourceDeleteCancelRef} type="button" className="secondary-button" onClick={() => setResourceDeleteTarget(null)} disabled={resourceDeleting}>Cancelar</button><button type="button" className="danger-button" onClick={confirmDeleteResource} disabled={resourceDeleting || blocked}>{resourceDeleting ? "Eliminando…" : "Eliminar definitivamente"}</button></div>
        </section></div>;
      })()}
      {predictionDeleteTarget && <div className="modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget && !predictionDeleting) setPredictionDeleteTarget(null); }}><section className="modal-card delete-resource-dialog" role="dialog" aria-modal="true" aria-labelledby="delete-prediction-title"><div className="modal-heading"><div><p className="eyebrow">Eliminar predicción</p><h2 id="delete-prediction-title">¿Eliminar la predicción {predictionDeleteTarget.id.slice(0, 8)}?</h2></div><button type="button" className="icon-button" aria-label="Cerrar confirmación" onClick={() => setPredictionDeleteTarget(null)} disabled={predictionDeleting}><X /></button></div><p className="delete-layer-copy">Se borrarán su registro y las capas/resultados que generó. La imagen de entrada, los datasets y los modelos se conservarán.</p><div className="modal-actions"><button type="button" className="secondary-button" onClick={() => setPredictionDeleteTarget(null)} disabled={predictionDeleting}>Cancelar</button><button type="button" className="danger-button" onClick={confirmDeletePrediction} disabled={predictionDeleting}>{predictionDeleting ? "Eliminando…" : "Eliminar predicción"}</button></div></section></div>}
      {evaluationDeleteTarget && <div className="modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget && !evaluationDeletingId) setEvaluationDeleteTarget(null); }}><section className="modal-card delete-resource-dialog" role="dialog" aria-modal="true" aria-labelledby="delete-evaluation-title"><div className="modal-heading"><div><p className="eyebrow">Eliminar registro</p><h2 id="delete-evaluation-title">¿Quitar esta evaluación del historial?</h2></div><button type="button" className="icon-button" aria-label="Cerrar confirmación" onClick={() => setEvaluationDeleteTarget(null)} disabled={evaluationDeletingId !== null}><X /></button></div><p className="delete-layer-copy">Se eliminará el reporte del historial. La predicción, el modelo y las capas del mapa no se modificarán.</p><div className="modal-actions"><button type="button" className="secondary-button" onClick={() => setEvaluationDeleteTarget(null)} disabled={evaluationDeletingId !== null}>Cancelar</button><button type="button" className="danger-button" onClick={confirmDeleteModelEvaluation} disabled={evaluationDeletingId !== null}>{evaluationDeletingId ? "Eliminando…" : "Eliminar registro"}</button></div></section></div>}
      {datasetRenameTarget && <div className="modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget && renamingDatasetId === null) setDatasetRenameTarget(null); }}><form className="modal-card layer-rename-dialog" role="dialog" aria-modal="true" aria-labelledby="dataset-rename-title" onSubmit={handleRenameDataset}><div className="modal-heading"><div><p className="eyebrow">Nombre del dataset</p><h2 id="dataset-rename-title">Renombrar dataset</h2></div><button type="button" className="icon-button" aria-label="Cerrar edición del nombre" onClick={() => setDatasetRenameTarget(null)} disabled={renamingDatasetId !== null}><X /></button></div><p className="delete-layer-copy" id="dataset-rename-description">El CSV, las muestras y los modelos asociados se conservan.</p><label className="layer-rename-field" htmlFor="dataset-rename-name">Nombre del dataset<input ref={datasetRenameInputRef} id="dataset-rename-name" type="text" value={datasetRenameName} onChange={(event) => { setDatasetRenameName(event.target.value); setDatasetRenameError(""); }} maxLength={180} required aria-describedby={datasetRenameError ? "dataset-rename-description dataset-rename-error" : "dataset-rename-description"} aria-invalid={Boolean(datasetRenameError)} disabled={renamingDatasetId !== null} /></label><small className="layer-rename-counter">{datasetRenameName.length}/180 caracteres</small>{datasetRenameError && <p className="layer-rename-error" id="dataset-rename-error" role="alert">{datasetRenameError}</p>}<div className="modal-actions"><button type="button" className="secondary-button" onClick={() => setDatasetRenameTarget(null)} disabled={renamingDatasetId !== null}>Cancelar</button><button type="submit" className="primary-button" disabled={renamingDatasetId !== null || !datasetRenameName.trim() || datasetRenameName.trim() === datasetRenameTarget.name}>{renamingDatasetId === datasetRenameTarget.id ? "Guardando…" : "Guardar nombre"}</button></div></form></div>}
      {layerRenameTarget && <div className="modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget && renamingLayerId === null) setLayerRenameTarget(null); }}><form className="modal-card layer-rename-dialog" role="dialog" aria-modal="true" aria-labelledby="layer-rename-title" onSubmit={handleRenameLayer}><div className="modal-heading"><div><p className="eyebrow">Nombre visible de la capa</p><h2 id="layer-rename-title">Renombrar capa</h2></div><button type="button" className="icon-button" aria-label="Cerrar edición del nombre" onClick={() => setLayerRenameTarget(null)} disabled={renamingLayerId !== null}><X /></button></div><p className="delete-layer-copy" id="layer-rename-description">El cambio solo modifica el nombre que aparece en GeoCrop. El archivo geoespacial y sus datos se conservan.</p><label className="layer-rename-field" htmlFor="layer-rename-name">Nombre de la capa<input ref={layerRenameInputRef} id="layer-rename-name" type="text" value={layerRenameName} onChange={(event) => { setLayerRenameName(event.target.value); setLayerRenameError(""); }} maxLength={180} required aria-describedby={layerRenameError ? "layer-rename-description layer-rename-error" : "layer-rename-description"} aria-invalid={Boolean(layerRenameError)} disabled={renamingLayerId !== null} /></label><small className="layer-rename-counter">{layerRenameName.length}/180 caracteres</small>{layerRenameError && <p className="layer-rename-error" id="layer-rename-error" role="alert">{layerRenameError}</p>}<div className="modal-actions"><button type="button" className="secondary-button" onClick={() => setLayerRenameTarget(null)} disabled={renamingLayerId !== null}>Cancelar</button><button type="submit" className="primary-button" disabled={renamingLayerId !== null || !layerRenameName.trim() || layerRenameName.trim() === layerRenameTarget.name}>{renamingLayerId === layerRenameTarget.id ? "Guardando…" : "Guardar nombre"}</button></div></form></div>}
      {layerDeleteTarget && <div className="modal-backdrop"><section className="modal-card delete-layer-dialog" role="dialog" aria-modal="true" aria-labelledby="delete-layer-title"><div className="modal-heading"><div><p className="eyebrow">{layerDeleteTarget.length > 1 ? "Eliminar capas" : "Eliminar capa"}</p><h2 id="delete-layer-title">{layerDeleteTarget.length > 1 ? `¿Eliminar ${layerDeleteTarget.length} capas?` : `¿Quitar “${layerDeleteTarget[0].name}”?`}</h2></div><button type="button" className="icon-button" aria-label="Cerrar confirmación" onClick={() => setLayerDeleteTarget(null)} disabled={removingLayerId !== null}><X /></button></div>{layerDeleteTarget.length > 1 && <ul className="delete-layer-list">{layerDeleteTarget.slice(0, 4).map((layer) => <li key={layer.id} title={layer.name}>{layer.name}</li>)}{layerDeleteTarget.length > 4 && <li>y {layerDeleteTarget.length - 4} más…</li>}</ul>}<p className="delete-layer-copy">Se quitarán las capas seleccionadas de este proyecto y se limpiarán sus archivos locales no compartidos. La operación se cancela completa si alguna capa está protegida por una predicción guardada.</p><div className="modal-actions"><button ref={deleteCancelRef} type="button" className="secondary-button" onClick={() => setLayerDeleteTarget(null)} disabled={removingLayerId !== null}>Cancelar</button><button type="button" className="danger-button" onClick={confirmDeleteLayer} disabled={removingLayerId !== null}>{removingLayerId !== null ? "Eliminando…" : layerDeleteTarget.length > 1 ? `Eliminar ${layerDeleteTarget.length} capas` : "Eliminar capa"}</button></div></section></div>}
      {showProjectForm && <div className="modal-backdrop" onMouseDown={(e) => { if (e.target === e.currentTarget) setShowProjectForm(false); }}><form className="modal-card" onSubmit={handleCreateProject}><div className="modal-heading"><div><p className="eyebrow">Nuevo contexto</p><h2>Crear proyecto</h2></div><button type="button" className="icon-button" onClick={() => setShowProjectForm(false)}><X /></button></div><label>Nombre<input value={projectName} onChange={(e) => setProjectName(e.target.value)} required minLength={2} autoFocus /></label><label>Descripción <span className="optional">opcional</span><textarea value={projectDescription} onChange={(e) => setProjectDescription(e.target.value)} rows={3} /></label><div className="modal-actions"><button type="button" className="secondary-button" onClick={() => setShowProjectForm(false)}>Cancelar</button><button className="primary-button">Crear proyecto</button></div></form></div>}
      {geeConnectionHelpOpen && <GeeConnectionHelpDialog redirectUri={geeDriveStatus?.redirect_uri || null} oauthClientSource={geeDriveStatus?.oauth_client_source || null} onClose={() => setGeeConnectionHelpOpen(false)} />}
      {showUserAdmin && <UserAdminDialog auth={auth} onClose={() => setShowUserAdmin(false)} />}
    </div>
  );
}

export default function App() {
  const [auth, setAuth] = useState<AuthState>(() => { try { return JSON.parse(localStorage.getItem("geocrop_session") || "null"); } catch { return null; } });
  if (!auth) return <LoginScreen onAuth={setAuth} />;
  const session = auth;
  async function handleLogout() { try { await logout(session.token); } finally { localStorage.removeItem("geocrop_session"); setAuth(null); } }
  return <Workspace auth={session} onLogout={handleLogout} />;
}
