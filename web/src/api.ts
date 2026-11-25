export type User = { id: number; email: string; display_name: string; role: "admin" | "usuario"; is_active: boolean; created_at: string };
export type Project = {
  id: number;
  name: string;
  slug: string;
  description?: string | null;
  owner_id: number;
  created_at: string;
};
export type Layer = {
  id: number;
  project_id: number;
  name: string;
  layer_type: "vector" | "raster";
  source_filename: string;
  size_bytes: number;
  checksum_sha256: string;
  metadata: Record<string, unknown>;
  visible: boolean;
  opacity: number;
  created_at: string;
  content_url: string;
  preview_url?: string | null;
};
export type ClassificationMode = "binary" | "multiclass";
export type GeeFeatureContract = "cerezo_sentinel2_50_v1" | "cerezo_sentinel2_sentinel1_60_v1";
export type TesseraDatasetFeatureContract = "cerezo_tessera_v1_1_dclimate_2024_128_v1" | "cerezo_s2s1_tessera_v1_1_dclimate_2024_188_v1";
export type Dataset = {
  id: number;
  project_id: number;
  name: string;
  size_bytes: number;
  checksum_sha256: string;
  schema: { columns?: (string | { name: string })[]; column_count?: number; row_count_sample?: number; feature_count?: number; target_column?: string | null; numeric_features?: string[]; feature_contract?: string; classification_mode?: ClassificationMode; class_names?: string[]; class_distribution?: Record<string, number>; class_distribution_sample?: Record<string, number>; source_label_distribution?: Record<string, number>; group_column?: string | null; group_count_sample?: number; grouped_validation_ready?: boolean; profile_sampled?: boolean };
  created_at: string;
};
export type Algorithm = { id: string; display_name: string; available: boolean; reason?: string | null; capabilities: string[] };
export type Experiment = {
  id: string;
  project_id: number;
  dataset_id: number;
  job_id: string;
  algorithm_id: string;
  status: "queued" | "running" | "succeeded" | "failed" | string;
  parameters: Record<string, unknown>;
  metrics: { accuracy?: number | null; f1_score?: number | null; roc_auc?: number | null; [key: string]: unknown };
  model_artifact_id?: string | null;
  promoted: boolean;
  created_at: string;
  updated_at: string;
};
export type ModelArtifact = {
  id: string;
  project_id: number;
  display_name: string;
  algorithm_id: string;
  feature_names: string[];
  feature_contract: string;
  classification_mode?: ClassificationMode;
  class_names?: string[];
  positive_class_label: unknown;
  threshold: number;
  checksum_sha256: string;
  size_bytes: number;
  reported_metrics: Record<string, unknown>;
  reported_metrics_source?: string | null;
  created_at: string;
};
export type Prediction = {
  id: string;
  project_id: number;
  job_id: string;
  input_layer_id: number;
  model_artifact_id: string;
  threshold: number;
  status: "queued" | "running" | "succeeded" | "failed" | string;
  summary: { positive_pixels?: number; polygon_count?: number; coverage_percent?: number; [key: string]: unknown };
  probability_layer_id?: number | null;
  binary_layer_id?: number | null;
  class_layer_id?: number | null;
  vector_layer_id?: number | null;
  created_at: string;
  updated_at: string;
};
export type Job = {
  id: string;
  project_id: number;
  job_type: string;
  status: "queued" | "running" | "succeeded" | "failed" | string;
  progress: number;
  parameters: Record<string, unknown>;
  error_code?: string | null;
  error_message?: string | null;
  created_at: string;
  updated_at: string;
};
export type GeeStatus = {
  status: "connected" | "configured" | "unconfigured" | string;
  project_id?: string | null;
  source: string;
  service_account_email?: string | null;
  message?: string | null;
};
export type GeeDriveStatus = {
  configured: boolean;
  connected: boolean;
  google_email?: string | null;
  gee_project_id?: string | null;
  oauth_client_source?: "platform" | "user" | null;
  has_custom_oauth_client: boolean;
  redirect_uri?: string | null;
  message?: string | null;
};
export type GeeAsset = {
  asset_id: string;
  type: string;
  title: string;
  feature_count?: number | null;
  band_names: string[];
  bounds?: number[] | null;
};
export type AuthResponse = {
  access_token: string;
  token_type: string;
  expires_at: string;
  user: User;
};

// En Docker la SPA usa el proxy /api del mismo origen; Vite lo redirige en dev.
const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, options: RequestInit = {}, token?: string): Promise<T> {
  const headers = new Headers(options.headers);
  if (options.body && !(options.body instanceof FormData) && !headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const response = await fetch(`${API_BASE}${path}`, { ...options, headers });
  if (!response.ok) {
    let message = `Error ${response.status}`;
    try {
      const body = await response.json();
      const detail = body.detail;
      message = typeof detail === "string"
        ? detail
        : detail?.message || body.error?.message || message;
    } catch {
      // La respuesta podría no ser JSON.
    }
    throw new ApiError(response.status, message);
  }
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

export function register(payload: { email: string; password: string; display_name: string }) {
  return request<AuthResponse>("/api/v1/auth/register", { method: "POST", body: JSON.stringify(payload) });
}
export function login(payload: { email: string; password: string }) {
  return request<AuthResponse>("/api/v1/auth/login", { method: "POST", body: JSON.stringify(payload) });
}
export function logout(token: string) {
  return request<void>("/api/v1/auth/logout", { method: "POST" }, token);
}
export function listUsers(token: string) { return request<User[]>("/api/v1/admin/users", {}, token); }
export function createUser(token: string, payload: { email: string; password: string; display_name: string; role: "admin" | "usuario" }) {
  return request<User>("/api/v1/admin/users", { method: "POST", body: JSON.stringify(payload) }, token);
}
export function updateUser(token: string, userId: number, payload: Partial<{ display_name: string; password: string; role: "admin" | "usuario"; is_active: boolean }>) {
  return request<User>(`/api/v1/admin/users/${userId}`, { method: "PATCH", body: JSON.stringify(payload) }, token);
}
export function listProjects(token: string) {
  return request<Project[]>("/api/v1/projects", {}, token);
}
export function createProject(token: string, payload: { name: string; description?: string }) {
  return request<Project>("/api/v1/projects", { method: "POST", body: JSON.stringify(payload) }, token);
}
export function listLayers(token: string, projectId: number) {
  return request<Layer[]>(`/api/v1/projects/${projectId}/layers`, {}, token);
}
export function renameLayer(token: string, layerId: number, name: string) {
  return request<Layer>(`/api/v1/layers/${layerId}`, { method: "PATCH", body: JSON.stringify({ name }) }, token);
}
export function deleteLayer(token: string, layerId: number) {
  return request<void>(`/api/v1/layers/${layerId}`, { method: "DELETE" }, token);
}
export function deleteLayers(token: string, layerIds: number[]) {
  return request<{ deleted_layer_ids: number[] }>("/api/v1/layers/bulk-delete", { method: "POST", body: JSON.stringify({ layer_ids: layerIds }) }, token);
}
export function uploadLayer(token: string, projectId: number, file: File) {
  if (/\.tiff?$/i.test(file.name)) {
    return request<Layer>(`/api/v1/projects/${projectId}/rasters`, {
      method: "POST", body: file,
      headers: { "Content-Type": "image/tiff", "X-File-Name": encodeURIComponent(file.name) },
    }, token);
  }
  const data = new FormData();
  data.append("file", file);
  return request<Layer>(`/api/v1/projects/${projectId}/layers`, { method: "POST", body: data }, token);
}
export function uploadMosaic(token: string, projectId: number, file: File) {
  return request<Layer>(`/api/v1/projects/${projectId}/rasters/mosaic`, {
    method: "POST", body: file,
    headers: { "Content-Type": "application/zip", "X-File-Name": encodeURIComponent(file.name) },
  }, token);
}
export function listDatasets(token: string, projectId: number) {
  return request<Dataset[]>(`/api/v1/projects/${projectId}/datasets`, {}, token);
}
export function renameDataset(token: string, projectId: number, datasetId: number, name: string) {
  return request<Dataset>(`/api/v1/projects/${projectId}/datasets/${datasetId}`, { method: "PATCH", body: JSON.stringify({ name }) }, token);
}
export async function downloadDataset(token: string, projectId: number, datasetId: number) {
  const headers = new Headers();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const response = await fetch(`${API_BASE}/api/v1/projects/${projectId}/datasets/${datasetId}/download`, { headers });
  if (!response.ok) {
    let message = `Error ${response.status}`;
    try {
      const body = await response.json();
      const detail = body.detail;
      message = typeof detail === "string" ? detail : detail?.message || body.error?.message || message;
    } catch {
      // La respuesta podría no ser JSON.
    }
    throw new ApiError(response.status, message);
  }
  return response.blob();
}
export function deleteDataset(token: string, projectId: number, datasetId: number) {
  return request<void>(`/api/v1/projects/${projectId}/datasets/${datasetId}`, { method: "DELETE" }, token);
}
export function uploadDataset(token: string, projectId: number, file: File, targetColumn?: string) {
  const data = new FormData();
  data.append("file", file);
  if (targetColumn?.trim()) data.append("target_column", targetColumn.trim());
  return request<Dataset>(`/api/v1/projects/${projectId}/datasets`, { method: "POST", body: data }, token);
}
export function listAlgorithms(token: string) {
  return request<Algorithm[]>("/api/v1/ml/algorithms", {}, token);
}
export function listExperiments(token: string, projectId: number) {
  return request<Experiment[]>(`/api/v1/projects/${projectId}/experiments`, {}, token);
}
export function deleteExperiment(token: string, projectId: number, experimentId: string) {
  return request<void>(`/api/v1/projects/${projectId}/experiments/${experimentId}`, { method: "DELETE" }, token);
}
export function listImportedModels(token: string, projectId: number) {
  return request<ModelArtifact[]>(`/api/v1/projects/${projectId}/model-artifacts`, {}, token);
}
export function uploadModelArtifact(token: string, projectId: number, file: File) {
  const data = new FormData();
  data.append("file", file);
  return request<ModelArtifact>(`/api/v1/projects/${projectId}/model-artifacts`, { method: "POST", body: data }, token);
}
export function deleteImportedModel(token: string, projectId: number, artifactId: string) {
  return request<void>(`/api/v1/projects/${projectId}/model-artifacts/${artifactId}`, { method: "DELETE" }, token);
}
export function createTraining(token: string, projectId: number, payload: { dataset_id: number; algorithm_id: string; classification_mode?: ClassificationMode; target_column?: string; selected_classes?: string[]; test_size: number; auto_tune?: boolean; cv_folds?: number; search_iterations?: number; optimize_threshold?: boolean; tuning_metric?: string; hyperparams: Record<string, unknown> }) {
  return request<Experiment>(`/api/v1/projects/${projectId}/training`, { method: "POST", body: JSON.stringify(payload) }, token);
}
export function cancelTraining(token: string, projectId: number, experimentId: string) {
  return request<Experiment>(`/api/v1/projects/${projectId}/experiments/${experimentId}/cancel`, { method: "POST" }, token);
}
export function getExperiment(token: string, experimentId: string) {
  return request<Experiment>(`/api/v1/experiments/${experimentId}`, {}, token);
}
export function listPredictions(token: string, projectId: number) {
  return request<Prediction[]>(`/api/v1/projects/${projectId}/predictions`, {}, token);
}
export function createPrediction(token: string, projectId: number, payload: { input_layer_id: number; experiment_id?: string; model_artifact_id?: string; threshold?: number }) {
  return request<Prediction>(`/api/v1/projects/${projectId}/predictions`, { method: "POST", body: JSON.stringify(payload) }, token);
}
export function listTesseraPreparations(token: string, projectId: number) {
  return request<Job[]>(`/api/v1/projects/${projectId}/tessera-preparations`, {}, token);
}
export function createTesseraPreparation(token: string, projectId: number, payload: { input_layer_id: number; model_artifact_id: string; allow_coordinate_transfer: boolean }) {
  return request<Job>(`/api/v1/projects/${projectId}/tessera-preparations`, { method: "POST", body: JSON.stringify(payload) }, token);
}
export function cancelPrediction(token: string, predictionId: string) {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 20000);
  return request<Prediction>(`/api/v1/predictions/${predictionId}/cancel`, { method: "POST", signal: controller.signal }, token)
    .catch((error: unknown) => {
      if (error instanceof Error && error.name === "AbortError") {
        throw new ApiError(408, "El servidor tardó en confirmar la cancelación. GeoCrop seguirá consultando el estado de la predicción.");
      }
      throw error;
    })
    .finally(() => window.clearTimeout(timeout));
}
export function deletePrediction(token: string, predictionId: string) {
  return request<void>(`/api/v1/predictions/${predictionId}`, { method: "DELETE" }, token);
}
export function listModelEvaluations(token: string, projectId: number) {
  return request<Job[]>(`/api/v1/projects/${projectId}/model-evaluations`, {}, token);
}
export function createModelEvaluation(token: string, projectId: number, payload: { prediction_id: string; reference_layer_id: number; label_field: string; positive_label: string; negative_label?: string | null; all_other_labels_negative?: boolean; labels_independent: boolean }) {
  return request<Job>(`/api/v1/projects/${projectId}/model-evaluations`, { method: "POST", body: JSON.stringify(payload) }, token);
}
export function deleteModelEvaluation(token: string, projectId: number, jobId: string) {
  return request<void>(`/api/v1/projects/${projectId}/model-evaluations/${jobId}`, { method: "DELETE" }, token);
}
export function getPrediction(token: string, predictionId: string) {
  return request<Prediction>(`/api/v1/predictions/${predictionId}`, {}, token);
}
export function getJob(token: string, jobId: string) {
  return request<Job>(`/api/v1/jobs/${jobId}`, {}, token);
}
export function cancelGeeJob(token: string, jobId: string) {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 20000);
  return request<Job>(`/api/v1/jobs/${jobId}/cancel`, { method: "POST", signal: controller.signal }, token)
    .catch((error: unknown) => {
      if (error instanceof Error && error.name === "AbortError") {
        throw new ApiError(408, "El servidor tardó en confirmar la cancelación. GeoCrop seguirá consultando el estado GEE.");
      }
      throw error;
    })
    .finally(() => window.clearTimeout(timeout));
}
export function cancelJob(token: string, jobId: string) {
  const controller = new AbortController();
  const timeout = window.setTimeout(() => controller.abort(), 20000);
  return request<Job>(`/api/v1/jobs/${jobId}/cancel`, { method: "POST", signal: controller.signal }, token)
    .catch((error: unknown) => {
      if (error instanceof Error && error.name === "AbortError") {
        throw new ApiError(408, "El servidor tardó en confirmar la cancelación. GeoCrop seguirá consultando el estado de la operación.");
      }
      throw error;
    })
    .finally(() => window.clearTimeout(timeout));
}
export function listGeeJobs(token: string, projectId: number) {
  return request<Job[]>(`/api/v1/projects/${projectId}/gee/jobs`, {}, token);
}
export function getGeeStatus(token: string, projectId: number) {
  return request<GeeStatus>(`/api/v1/projects/${projectId}/gee/status`, {}, token);
}
export function getGeeDriveStatus(token: string, projectId: number) {
  return request<GeeDriveStatus>(`/api/v1/projects/${projectId}/gee/drive`, {}, token);
}
export function startGeeDriveAuthorization(token: string, projectId: number, geeProjectId: string) {
  return request<{ authorization_url: string }>(`/api/v1/projects/${projectId}/gee/drive/authorization`, { method: "POST", body: JSON.stringify({ gee_project_id: geeProjectId }) }, token);
}
export function completeGeeDriveAuthorization(token: string, projectId: number, code: string, state: string) {
  return request<GeeDriveStatus>(`/api/v1/projects/${projectId}/gee/drive/complete`, { method: "POST", body: JSON.stringify({ code, state }) }, token);
}
export function disconnectGeeDrive(token: string, projectId: number) {
  return request<void>(`/api/v1/projects/${projectId}/gee/drive`, { method: "DELETE" }, token);
}
export function uploadGeeOAuthClient(token: string, projectId: number, file: File) {
  const data = new FormData();
  data.append("file", file);
  return request<GeeDriveStatus>(`/api/v1/projects/${projectId}/gee/drive/oauth-client`, { method: "POST", body: data }, token);
}
export function deleteGeeOAuthClient(token: string, projectId: number) {
  return request<GeeDriveStatus>(`/api/v1/projects/${projectId}/gee/drive/oauth-client`, { method: "DELETE" }, token);
}
export function uploadGeeCredentials(token: string, projectId: number, geeProjectId: string, file: File) {
  const data = new FormData();
  data.append("gee_project_id", geeProjectId.trim());
  data.append("file", file);
  return request<GeeStatus>(`/api/v1/projects/${projectId}/gee/credentials`, { method: "POST", body: data }, token);
}
export type GeeCredentialMode = "auto" | "google" | "service";
export function testGeeConnection(token: string, projectId: number, mode: GeeCredentialMode = "auto") {
  return request<GeeStatus>(`/api/v1/projects/${projectId}/gee/test?mode=${mode}`, { method: "POST" }, token);
}
export function inspectGeeAsset(token: string, projectId: number, assetId: string, credentialMode: GeeCredentialMode = "auto") {
  return request<GeeAsset>(`/api/v1/projects/${projectId}/gee/asset`, { method: "POST", body: JSON.stringify({ asset_id: assetId, credential_mode: credentialMode }) }, token);
}
export function createGeeStack(token: string, projectId: number, payload: { asset_id?: string; layer_id?: number; reference_year: number; feature_suffix: string; cloud_filter: number; scale: number }) {
  return request<Job>(`/api/v1/projects/${projectId}/gee/stack`, { method: "POST", body: JSON.stringify(payload) }, token);
}
export function createGeeDriveExport(token: string, projectId: number, payload: { asset_id?: string; layer_id?: number; reference_year: number; export_mode: "automatic" | "single_file"; buffer_m: number; feature_contract?: GeeFeatureContract; feature_suffix?: string; cloud_filter?: number; scale?: number }, idempotencyKey: string) {
  return request<Job>(`/api/v1/projects/${projectId}/gee/drive/exports`, { method: "POST", headers: { "Idempotency-Key": idempotencyKey }, body: JSON.stringify(payload) }, token);
}
export function createGeeDataset(token: string, projectId: number, payload: { asset_id?: string; layer_id?: number; reference_year: number; feature_suffix: string; cloud_filter: number; scale: number; points_per_feature: number; label_property: string; positive_label: string; credential_mode: GeeCredentialMode; feature_contract?: GeeFeatureContract }) {
  return request<Job>(`/api/v1/projects/${projectId}/gee/dataset`, { method: "POST", body: JSON.stringify(payload) }, token);
}
export function createTesseraDataset(token: string, projectId: number, payload: { asset_id?: string; layer_id?: number; feature_contract: TesseraDatasetFeatureContract; reference_year: 2024; feature_suffix: "23"; cloud_filter: number; scale: number; points_per_feature: number; label_property: string; positive_label: string; classification_mode: ClassificationMode; credential_mode: GeeCredentialMode; allow_coordinate_transfer: boolean }) {
  return request<Job>(`/api/v1/projects/${projectId}/tessera-datasets`, { method: "POST", body: JSON.stringify(payload) }, token);
}
export function layerUrl(layer: Layer, preview = false, bands?: number[]) {
  const path = preview && layer.preview_url ? layer.preview_url : layer.content_url;
  const params = new URLSearchParams();
  if (bands?.length === 3) params.set("bands", bands.join(","));
  const query = params.toString();
  return `${API_BASE}${path}${query ? `?${query}` : ""}`;
}
export { API_BASE };
