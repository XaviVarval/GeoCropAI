import type { Layer } from "./api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

export type CannabisClassLabel = "cannabis" | "otra_especie" | "sin_confirmar";
export type VerificationStatus = "unverified" | "field_confirmed" | "reference";
export type PixelPoint = [column: number, row: number];

export type CannabisSample = {
  id: number;
  layer_id: number;
  class_label: CannabisClassLabel;
  species_name: string;
  verification_status: VerificationStatus;
  notes: string;
  geometry_pixel: PixelPoint[];
  created_at?: string;
  updated_at?: string;
};

export type CannabisSamplePayload = Pick<
  CannabisSample,
  "layer_id" | "class_label" | "species_name" | "verification_status" | "notes" | "geometry_pixel"
>;

export type IndexBand = { index: number; name: string };
export type SpectralIndex = {
  id: string;
  name: string;
  category: string;
  roles: string[] | Record<string, string>;
  role_labels?: string[] | Record<string, string>;
  formula: string;
  description: string;
  available: boolean;
  reason?: string | null;
};
export type IndexCatalog = {
  bands: IndexBand[];
  scales: number[];
  offsets: number[];
  indices: SpectralIndex[];
  raster_metadata?: RasterProvenance | null;
  tiff_tags?: Record<string, string | number>;
  parsed_band_list?: number[];
};
export type RasterProvenance = {
  tiff_tags?: Record<string, string | number>;
  parsed_band_list?: number[];
  band_list?: number[];
  sensor_confirmed?: boolean;
  calibration_confirmed?: boolean;
};
export type SceneSensor = "unknown" | "worldview2" | "worldview3" | "fasat_charlie" | "other";
export type RadiometricUnit = "unknown" | "dn" | "radiance" | "toa_reflectance" | "surface_reflectance";
export type SpectralSignatureOutputMode = "summary" | "pixels";
export type SceneProfile = {
  layer_id: number;
  sensor: SceneSensor;
  product_id: string;
  acquisition_date: string;
  processing_level: string;
  radiometric_unit: RadiometricUnit;
  scale_factor: number;
  additive_offset: number;
  zero_is_nodata: boolean;
  band_mapping: Record<string, string>;
  notes: string;
};

export type TileQuery = {
  bands?: number[];
  index?: string;
  scaleFactor?: number;
  offset?: number;
  lFactor?: number;
};

function authHeaders(token: string, json = false): Headers {
  const headers = new Headers({ Authorization: `Bearer ${token}` });
  if (json) headers.set("Content-Type", "application/json");
  return headers;
}

async function readError(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (body && typeof body === "object") {
      const record = body as Record<string, unknown>;
      const detail = record.detail;
      if (typeof detail === "string") return detail;
      if (detail && typeof detail === "object" && "message" in detail && typeof detail.message === "string") return detail.message;
      const error = record.error;
      if (error && typeof error === "object" && "message" in error && typeof error.message === "string") return error.message;
    }
  } catch {
    // Some gateways return an empty or non-JSON error body.
  }
  return `Error ${response.status}: ${response.statusText || "falló la solicitud"}`;
}

async function requestJson<T>(path: string, token: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: new Headers([...authHeaders(token, init.body !== undefined), ...new Headers(init.headers)]),
  });
  if (!response.ok) throw new Error(await readError(response));
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

function projectSamplesUrl(projectId: number, layerId?: number): string {
  const query = layerId === undefined ? "" : `?layer_id=${encodeURIComponent(layerId)}`;
  return `/api/v1/cannabis/projects/${projectId}/samples${query}`;
}

export function listCannabisSamples(projectId: number, layerId: number, token: string): Promise<CannabisSample[]> {
  return requestJson(projectSamplesUrl(projectId, layerId), token);
}

export function createCannabisSample(projectId: number, payload: CannabisSamplePayload, token: string): Promise<CannabisSample> {
  return requestJson(projectSamplesUrl(projectId), token, { method: "POST", body: JSON.stringify(payload) });
}

export function updateCannabisSample(
  projectId: number,
  sampleId: number,
  payload: Partial<Omit<CannabisSamplePayload, "layer_id" | "geometry_pixel">>,
  token: string,
): Promise<CannabisSample> {
  return requestJson(`/api/v1/cannabis/projects/${projectId}/samples/${sampleId}`, token, {
    method: "PATCH",
    body: JSON.stringify(payload),
  });
}

export function deleteCannabisSample(projectId: number, sampleId: number, token: string): Promise<void> {
  return requestJson(`/api/v1/cannabis/projects/${projectId}/samples/${sampleId}`, token, { method: "DELETE" });
}

export function getIndexCatalog(projectId: number, layerId: number, token: string): Promise<IndexCatalog> {
  return requestJson(`/api/v1/cannabis/projects/${projectId}/layers/${layerId}/index-catalog`, token);
}

export function emptySceneProfile(layerId: number): SceneProfile {
  return {
    layer_id: layerId,
    sensor: "unknown",
    product_id: "",
    acquisition_date: "",
    processing_level: "",
    radiometric_unit: "unknown",
    scale_factor: 1,
    additive_offset: 0,
    zero_is_nodata: false,
    band_mapping: {},
    notes: "",
  };
}

export async function getSceneProfile(projectId: number, layerId: number, token: string): Promise<SceneProfile> {
  const path = `/api/v1/cannabis/projects/${projectId}/scenes/${layerId}`;
  const response = await fetch(`${API_BASE}${path}`, { headers: authHeaders(token) });
  if (response.status === 404) return emptySceneProfile(layerId);
  if (!response.ok) throw new Error(await readError(response));
  const saved = await response.json() as Partial<SceneProfile>;
  return { ...emptySceneProfile(layerId), ...saved, layer_id: layerId, band_mapping: saved.band_mapping ?? {} };
}

export function putSceneProfile(projectId: number, profile: SceneProfile, token: string): Promise<SceneProfile> {
  return requestJson(`/api/v1/cannabis/projects/${projectId}/scenes/${profile.layer_id}`, token, {
    method: "PUT",
    body: JSON.stringify(profile),
  });
}

export function cannabisTileUrl(
  projectId: number,
  layerId: number,
  zoom: number,
  tileX: number,
  tileY: number,
  query: TileQuery,
): string {
  const parameters = new URLSearchParams();
  if (query.bands?.length) parameters.set("bands", query.bands.join(","));
  if (query.index) parameters.set("index", query.index);
  if (query.scaleFactor !== undefined) parameters.set("scale_factor", String(query.scaleFactor));
  if (query.offset !== undefined) parameters.set("offset", String(query.offset));
  if (query.lFactor !== undefined) parameters.set("l_factor", String(query.lFactor));
  const suffix = parameters.size ? `?${parameters.toString()}` : "";
  return `${API_BASE}/api/v1/cannabis/projects/${projectId}/layers/${layerId}/tiles/${zoom}/${tileX}/${tileY}${suffix}`;
}

export async function downloadSpectralSignatures(
  projectId: number,
  layerId: number,
  token: string,
  outputMode: SpectralSignatureOutputMode,
  pointsPerPolygon = 100,
): Promise<void> {
  const parameters = new URLSearchParams({ output_mode: outputMode });
  if (outputMode === "pixels") parameters.set("points_per_polygon", String(pointsPerPolygon));
  const url = `${API_BASE}/api/v1/cannabis/projects/${projectId}/layers/${layerId}/spectral-signatures.csv?${parameters.toString()}`;
  const response = await fetch(url, {
    headers: authHeaders(token),
  });
  if (!response.ok) throw new Error(await readError(response));
  const disposition = response.headers.get("content-disposition") || "";
  const filename = disposition.match(/filename\*?=(?:UTF-8''|\")?([^\";]+)/i)?.[1];
  const safeFilename = filename ? decodeURIComponent(filename.replace(/\"/g, "")) : `cannabis_firmas_espectrales_${layerId}.csv`;
  const objectUrl = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.href = objectUrl;
  link.download = safeFilename;
  document.body.append(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}

export function rasterBandCount(layer: Layer): number {
  const metadata = layer.metadata;
  const count = Number(metadata.band_count ?? metadata.count ?? metadata.bands);
  if (Number.isInteger(count) && count > 0) return count;
  return Array.isArray(metadata.band_names) ? metadata.band_names.length : 0;
}

export function rasterDimensions(layer: Layer): { width: number; height: number } {
  const metadata = layer.metadata;
  return {
    width: Number(metadata.width ?? metadata.raster_width ?? 0),
    height: Number(metadata.height ?? metadata.raster_height ?? 0),
  };
}

export function rasterBandName(layer: Layer, bandIndex: number): string {
  const metadata = layer.metadata;
  const names = metadata.band_names ?? metadata.descriptions;
  if (Array.isArray(names) && typeof names[bandIndex - 1] === "string" && names[bandIndex - 1].trim()) {
    return names[bandIndex - 1].trim();
  }
  return `Banda ${bandIndex}`;
}

export function rasterScaleOffset(layer: Layer): { scale: number; offset: number; fromMetadata: boolean } {
  const metadata = layer.metadata;
  const scales = numericArray(metadata.scales ?? metadata.band_scales);
  const offsets = numericArray(metadata.offsets ?? metadata.band_offsets);
  const scale = scales.length && scales.every((value) => value === scales[0]) ? scales[0] : 1;
  const offset = offsets.length && offsets.every((value) => value === offsets[0]) ? offsets[0] : 0;
  return { scale, offset, fromMetadata: scales.length > 0 || offsets.length > 0 };
}

export function rasterProvenance(layer: Layer, catalog?: IndexCatalog | null): RasterProvenance {
  const metadata = layer.metadata;
  const directTags = isRecord(metadata.tiff_tags) ? metadata.tiff_tags : isRecord(metadata.tags) ? metadata.tags : {};
  const catalogProvenance = catalog?.raster_metadata ?? {};
  const tags = {
    ...directTags,
    ...(catalogProvenance.tiff_tags ?? {}),
    ...(catalog?.tiff_tags ?? {}),
  } as Record<string, string | number>;
  const description = String(tags.TIFFTAG_IMAGEDESCRIPTION ?? metadata.image_description ?? "");
  const parsedList = numericArray(catalogProvenance.parsed_band_list ?? catalogProvenance.band_list ?? catalog?.parsed_band_list ?? metadata.parsed_band_list ?? metadata.band_list);
  const bandListMatch = description.match(/bandList\s*=\s*\[([^\]]+)\]/i);
  const bandListFromDescription = bandListMatch
    ? bandListMatch[1].split(/[;,\s]+/).map((value) => Number(value.trim())).filter((value) => Number.isInteger(value) && value > 0)
    : [];
  return {
    tiff_tags: tags,
    parsed_band_list: parsedList.length ? parsedList : bandListFromDescription,
    sensor_confirmed: catalogProvenance.sensor_confirmed ?? (metadata.sensor_confirmed === true),
    calibration_confirmed: catalogProvenance.calibration_confirmed ?? (metadata.calibration_confirmed === true),
  };
}

function isRecord(value: unknown): value is Record<string, string | number> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function numericArray(value: unknown): number[] {
  if (!Array.isArray(value)) return [];
  return value.map(Number).filter(Number.isFinite);
}
