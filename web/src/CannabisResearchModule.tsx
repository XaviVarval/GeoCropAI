import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ChangeEvent, FormEvent } from "react";
import { createPortal } from "react-dom";
import * as L from "leaflet";
import { CircleMarker, MapContainer, Polygon, Polyline, ZoomControl, useMap, useMapEvents } from "react-leaflet";
import { Download, FlaskConical, Layers3, MapPin, Pencil, Save, Trash2, X } from "lucide-react";
import type { Layer } from "./api";
import {
  cannabisTileUrl,
  createCannabisSample,
  deleteCannabisSample,
  downloadSpectralSignatures,
  emptySceneProfile,
  getIndexCatalog,
  getSceneProfile,
  listCannabisSamples,
  rasterBandCount,
  rasterBandName,
  rasterDimensions,
  putSceneProfile,
  rasterProvenance,
  updateCannabisSample,
  type CannabisClassLabel,
  type CannabisSample,
  type CannabisSamplePayload,
  type IndexCatalog,
  type SceneProfile,
  type SpectralSignatureOutputMode,
  type TileQuery,
  type VerificationStatus,
} from "./cannabisResearchApi";
import "./CannabisResearchModule.css";

type PixelPoint = [number, number];

function rasterBounds(width: number, height: number): L.LatLngBoundsExpression {
  return [[-height, 0], [0, width]];
}

function FitResearchRaster({ width, height }: { width: number; height: number }) {
  const map = useMap();
  useEffect(() => { map.fitBounds(rasterBounds(width, height), { animate: false }); }, [map, width, height]);
  return null;
}

function AuthenticatedResearchTiles({ projectId, layerId, token, query, width, height, onError }: {
  projectId: number;
  layerId: number;
  token: string;
  query: TileQuery;
  width: number;
  height: number;
  onError: (message: string) => void;
}) {
  const map = useMap();
  const queryKey = JSON.stringify(query);
  useEffect(() => {
    const controllers = new Set<AbortController>();
    class ResearchGrid extends L.GridLayer {
      createTile(coords: L.Coords, done: L.DoneCallback): HTMLElement {
        const tile = document.createElement("img");
        tile.alt = "";
        const controller = new AbortController();
        controllers.add(controller);
        const url = cannabisTileUrl(projectId, layerId, coords.z, coords.x, coords.y, JSON.parse(queryKey) as TileQuery);
        fetch(url, { headers: { Authorization: `Bearer ${token}` }, signal: controller.signal })
          .then(async (response) => {
            if (response.status === 204) { done(undefined, tile); return; }
            if (!response.ok) throw new Error(`No se pudo leer la tesela (${response.status}).`);
            const objectUrl = URL.createObjectURL(await response.blob());
            tile.onload = () => { URL.revokeObjectURL(objectUrl); done(undefined, tile); };
            tile.onerror = () => { URL.revokeObjectURL(objectUrl); done(new Error("Tesela raster invalida"), tile); };
            tile.src = objectUrl;
          })
          .catch((error: Error) => {
            if (error.name !== "AbortError") { onError(error.message); done(error, tile); }
          })
          .finally(() => controllers.delete(controller));
        return tile;
      }
    }
    const grid = new ResearchGrid({
      tileSize: 256,
      noWrap: true,
      bounds: L.latLngBounds([[-height, 0], [0, width]]),
      minZoom: -12,
      maxZoom: 5,
      updateWhenZooming: false,
    });
    grid.addTo(map);
    return () => { controllers.forEach((controller) => controller.abort()); map.removeLayer(grid); };
  }, [map, projectId, layerId, token, queryKey, width, height, onError]);
  return null;
}

function DrawEvents({ enabled, width, height, onPoint }: {
  enabled: boolean;
  width: number;
  height: number;
  onPoint: (point: PixelPoint) => void;
}) {
  useMapEvents({
    click(event) {
      if (!enabled) return;
      const x = Math.min(width, Math.max(0, event.latlng.lng));
      const y = Math.min(height, Math.max(0, -event.latlng.lat));
      onPoint([x, y]);
    },
  });
  return null;
}

function ResearchCursorCoordinates() {
  const map = useMap();
  const [position, setPosition] = useState<PixelPoint | null>(null);
  useMapEvents({
    mousemove: ({ latlng }) => setPosition([latlng.lng, -latlng.lat]),
    mouseout: () => setPosition(null),
  });
  return createPortal(
    <div className="cr-cursor-readout" aria-label="Coordenadas de píxel del cursor" aria-live="off">
      {position ? `Píxel · X ${position[0].toFixed(1)} · Y ${position[1].toFixed(1)}` : "Píxel · mueve el cursor sobre la imagen"}
    </div>,
    map.getContainer(),
  );
}

function pixelToMap(point: PixelPoint): [number, number] {
  return [-point[1], point[0]];
}

function sampleColor(sample: CannabisSample): string {
  if (sample.class_label === "cannabis" && sample.verification_status === "field_confirmed") return "#ff9e52";
  if (sample.class_label === "cannabis") return "#f4d35e";
  if (sample.class_label === "otra_especie") return "#4dd7aa";
  return "#89a9ff";
}

const ROLE_LABELS: Record<string, string> = { red: "Rojo", green: "Verde", blue: "Azul", nir: "NIR", swir1: "SWIR 1 · rol del índice", swir2: "SWIR 2 · rol del índice" };
const PRODUCT_ID_PATTERN = /\b\d{8,}_[A-Z0-9]{2,}_P\d{3}\b/gi;

function normalizedName(value: string): string {
  return value.split(/[\\/]/).pop()?.replace(/\.[^.]+$/, "").toUpperCase().replace(/[^A-Z0-9]/g, "") || "";
}

function productIds(values: readonly string[]): string[] {
  return [...new Set(values.flatMap((value) => value.match(PRODUCT_ID_PATTERN) || []).map((value) => value.toUpperCase()))];
}

function sidecarIdentityMatch(productId: string, fileName: string, layer: Layer, rasterReference = ""): "match" | "mismatch" | "unverified" {
  const layerMetadataValues = ["product_id", "product_order_id", "source_product_id"]
    .map((key) => layer.metadata[key])
    .filter((value): value is string => typeof value === "string");
  const layerReferences = [layer.name, layer.source_filename, ...layerMetadataValues];
  const declaredIds = productIds([productId]);
  const fileIds = productIds([fileName]);
  const layerIds = productIds(layerReferences);
  if (declaredIds.length && fileIds.length && !declaredIds.some((id) => fileIds.includes(id))) return "mismatch";
  const sidecarIds = declaredIds.length ? declaredIds : fileIds;

  if (sidecarIds.length && layerIds.length) {
    return sidecarIds.some((id) => layerIds.includes(id)) ? "match" : "mismatch";
  }
  if (productId.trim()) {
    const normalizedProductId = normalizedName(productId);
    if (normalizedProductId.length >= 8 && layerReferences.some((reference) => normalizedName(reference).includes(normalizedProductId))) return "match";
    if (layerIds.length) return "mismatch";
  }

  const sidecarStem = normalizedName(fileName);
  if (sidecarStem && layerReferences.some((reference) => normalizedName(reference) === sidecarStem)) return "match";
  const referencedRasterStem = normalizedName(rasterReference);
  if (referencedRasterStem && layerReferences.some((reference) => normalizedName(reference) === referencedRasterStem)) return "match";
  return "unverified";
}

const WORLDVIEW3_VNIR_MULTI8_MAPPING: Record<string, string> = {
  blue: "2", green: "3", red: "5", nir: "7", swir1: "", swir2: "",
};

function worldView3VnirMapping(bandList: readonly number[], bandCount: number): Record<string, string> | null {
  if (bandCount !== 8 || bandList.length !== 8 || new Set(bandList).size !== 8 || !bandList.every((channel) => channel >= 2 && channel <= 9)) return null;
  // bandList is retained as evidence that this is a VNIR Multi-8 product; it is
  // not the TIFF plane order. Multi-8 planes follow the sensor's standard order.
  return { ...WORLDVIEW3_VNIR_MULTI8_MAPPING };
}

function rgbBandsFromMapping(mapping: Record<string, string>, bandCount: number): number[] | null {
  const rgb = [mapping.red, mapping.green, mapping.blue].map(Number);
  if (rgb.some((band) => !Number.isInteger(band) || band < 1 || band > bandCount) || new Set(rgb).size !== 3) return null;
  return rgb;
}

function fasatCharlieBandMapping(displayOrder: { red: string; green: string; blue: string }, bandCount: number): Record<string, string> | null {
  if (bandCount !== 4) return null;
  const red = Number(displayOrder.red);
  const green = Number(displayOrder.green);
  const blue = Number(displayOrder.blue);
  const visible = [red, green, blue];
  if (visible.some((band) => !Number.isInteger(band) || band < 1 || band > 4) || new Set(visible).size !== 3) return null;
  const nir = [1, 2, 3, 4].find((band) => !visible.includes(band));
  return nir ? { red: String(red), green: String(green), blue: String(blue), nir: String(nir), swir1: "", swir2: "" } : null;
}

function hasUnconfirmedSpecies(speciesName: string): boolean {
  const normalized = speciesName.trim();
  return !normalized || ["sin confirmar", "sin especie", "desconocida", "unknown", "n/a"].includes(normalized.toLocaleLowerCase());
}

function hasPendingCannabisTaxon(sample: Pick<CannabisSample, "class_label" | "verification_status" | "species_name">): boolean {
  return sample.class_label === "cannabis" && sample.verification_status === "field_confirmed" && hasUnconfirmedSpecies(sample.species_name);
}

export default function CannabisResearchModule({ projectId, layers, token, onClose }: {
  projectId: number;
  layers: Layer[];
  token: string;
  onClose: () => void;
}) {
  const rasterLayers = useMemo(() => layers.filter((layer) => layer.layer_type === "raster" && rasterDimensions(layer).width > 0), [layers]);
  const [layerId, setLayerId] = useState<number | null>(null);
  const layer = rasterLayers.find((item) => item.id === layerId) || rasterLayers[0];
  const selectedLayerIdRef = useRef<number | null>(null);
  selectedLayerIdRef.current = layer?.id ?? null;
  const [scene, setScene] = useState<SceneProfile>(emptySceneProfile(0));
  const [catalog, setCatalog] = useState<IndexCatalog | null>(null);
  const [samples, setSamples] = useState<CannabisSample[]>([]);
  const [selectedSampleId, setSelectedSampleId] = useState<number | null>(null);
  const [draft, setDraft] = useState<PixelPoint[] | null>(null);
  const [drawing, setDrawing] = useState(false);
  const [classLabel, setClassLabel] = useState<CannabisClassLabel>("sin_confirmar");
  const [speciesName, setSpeciesName] = useState("Sin confirmar");
  const [verification, setVerification] = useState<VerificationStatus>("unverified");
  const [notes, setNotes] = useState("");
  const [editingId, setEditingId] = useState<number | null>(null);
  const [sceneBusy, setSceneBusy] = useState(false);
  const [sampleBusy, setSampleBusy] = useState(false);
  const [error, setError] = useState("");
  const [savedMessage, setSavedMessage] = useState("");
  const [metadataMessage, setMetadataMessage] = useState("");
  const [metadataMismatch, setMetadataMismatch] = useState(false);
  const [mode, setMode] = useState<"rgb" | "index">("rgb");
  const [selectedIndex, setSelectedIndex] = useState("ndvi");
  const [lFactor, setLFactor] = useState(0.5);
  const [pointsPerPolygon, setPointsPerPolygon] = useState(100);
  const [csvOutputMode, setCsvOutputMode] = useState<SpectralSignatureOutputMode>("pixels");
  const [rgbBands, setRgbBands] = useState<number[]>([1, 2, 3]);

  const widthHeight = layer ? rasterDimensions(layer) : { width: 0, height: 0 };
  const bandCount = layer ? rasterBandCount(layer) : 0;
  const bands = catalog?.bands || Array.from({ length: bandCount }, (_, i) => ({ index: i + 1, name: layer ? rasterBandName(layer, i + 1) : `Banda ${i + 1}` }));
  const selectedIndexInfo = catalog?.indices.find((item) => item.id === selectedIndex);
  const roles = Array.isArray(selectedIndexInfo?.roles) ? selectedIndexInfo.roles : [];
  const mappedIndexBands = roles.map((role) => Number(scene.band_mapping[role] || 0));
  const indexMappingComplete = roles.length > 0 && mappedIndexBands.every((band) => band > 0 && band <= bandCount);
  const wv3PanSharpenAlgorithm = scene.notes.match(/panSharpenAlgorithm\s*=\s*([^;,\s]+)/i)?.[1];
  const query = useMemo<TileQuery>(() => {
    if (mode === "index" && selectedIndexInfo?.available && indexMappingComplete) {
      return { index: selectedIndex, bands: mappedIndexBands, lFactor };
    }
    return { bands: rgbBands };
  // queryKey consumers use a stable value and only change when display settings change.
  }, [mode, selectedIndex, selectedIndexInfo?.available, indexMappingComplete, lFactor, JSON.stringify(mappedIndexBands), JSON.stringify(rgbBands)]);

  const onTileError = useCallback((message: string) => setError(message), []);
  const onDrawPoint = useCallback((point: PixelPoint) => setDraft((current) => [...(current || []), point]), []);

  useEffect(() => {
    const closeOnEscape = (event: KeyboardEvent) => { if (event.key === "Escape") onClose(); };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [onClose]);

  useEffect(() => {
    if (!rasterLayers.length) { setLayerId(null); return; }
    if (!rasterLayers.some((item) => item.id === layerId)) setLayerId(rasterLayers[0].id);
  }, [rasterLayers, layerId]);

  const refreshSamples = useCallback(async (targetLayerId: number) => {
    const rows = await listCannabisSamples(projectId, targetLayerId, token);
    setSamples(rows);
  }, [projectId, token]);

  useEffect(() => {
    if (!layer) { setSamples([]); setCatalog(null); return; }
    let active = true;
    setError("");
    setCatalog(null);
    setMetadataMessage("");
    setMetadataMismatch(false);
    setSelectedSampleId(null);
    setDraft(null);
    setDrawing(false);
    Promise.all([getSceneProfile(projectId, layer.id, token), listCannabisSamples(projectId, layer.id, token)])
      .then(async ([profile, sampleRows]) => {
        if (!active) return;
        const priorAutomaticWv3Mapping = profile.sensor === "worldview3"
          && profile.notes.includes("WV-3 VNIR bandList=[")
          && bandCount === 8
          && (
            (profile.band_mapping.red === "1" && profile.band_mapping.green === "5" && profile.band_mapping.blue === "3" && profile.band_mapping.nir === "6")
            || (profile.band_mapping.red === "5" && profile.band_mapping.green === "3" && profile.band_mapping.blue === "2" && profile.band_mapping.nir === "6")
          );
        const correctedProfile = priorAutomaticWv3Mapping
          ? { ...profile, band_mapping: { ...profile.band_mapping, ...WORLDVIEW3_VNIR_MULTI8_MAPPING } }
          : profile;
        setScene(correctedProfile);
        setSamples(sampleRows);
        setRgbBands(rgbBandsFromMapping(correctedProfile.band_mapping, bandCount) || [1, Math.min(2, bandCount), Math.min(3, bandCount)]);
        if (priorAutomaticWv3Mapping) {
          setMetadataMessage("Corregí en pantalla el mapeo automático WV-3 anterior a Rojo 5, Verde 3, Azul 2 y NIR1 7. Revisa la imagen y pulsa «Guardar ficha y bandas» para conservarlo.");
        }
        const indexData = await getIndexCatalog(projectId, layer.id, token);
        if (active) {
          setCatalog(indexData);
          const preferred = indexData.indices.find((item) => item.id === "ndvi" && item.available) || indexData.indices.find((item) => item.available);
          if (preferred) setSelectedIndex(preferred.id);
        }
      })
      .catch((reason: Error) => { if (active) setError(reason.message); });
    return () => { active = false; };
  }, [projectId, layer?.id, token, bandCount]);

  const updateScene = (change: Partial<SceneProfile>) => setScene((current) => ({ ...current, ...change }));

  const importSceneMetadata = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    const targetLayer = layer;
    if (!file || !targetLayer) return;
    if (file.size > 10 * 1024 * 1024) { setError("El archivo de metadatos debe ser menor de 10 MiB."); return; }
    setMetadataMessage("");
    setMetadataMismatch(false);
    setError("");
    try {
      const text = await file.text();
      const xml = /\.(xml|dim)$/i.test(file.name) ? new DOMParser().parseFromString(text, "application/xml") : null;
      if (xml?.getElementsByTagName("parsererror").length) throw new Error("El sidecar XML/DIM no tiene un formato valido.");
      const xmlElements = xml ? Array.from(xml.getElementsByTagName("*")) : [];
      const xmlValue = (...wanted: string[]) => {
        const element = xmlElements.find((item) => wanted.some((name) => (item.localName || item.tagName).toLowerCase() === name.toLowerCase()));
        return element?.textContent?.trim() || "";
      };
      const keyValue = (...keys: string[]) => keys.map((key) => {
        const escapedKey = key.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
        return text.match(new RegExp(`(?:^|\\r?\\n)\\s*${escapedKey}\\s*=\\s*["']?([^"'\\r\\n;]+)`, "i"))?.[1]?.trim() || "";
      }).find(Boolean) || "";
      const readField = (xmlNames: string[], textKeys: string[]) => xmlValue(...xmlNames) || keyValue(...textKeys);
      const rasterReferenceElement = xmlElements.find((item) => (item.localName || item.tagName).toLowerCase() === "data_file_path");
      const rasterReference = rasterReferenceElement?.getAttribute("href") || rasterReferenceElement?.textContent?.trim() || "";
      const mission = readField(["MISSION", "MISSION_NAME"], ["mission"]);
      const satellite = readField(["SATID", "SATELLITE", "PLATFORM", "SPACECRAFT_NAME"], ["satId", "satellite", "platform"]);
      const instrument = readField(["INSTRUMENT", "INSTRUMENT_NAME", "SENSOR"], ["instrument", "sensor"]);
      let sensor: SceneProfile["sensor"] | undefined;
      const sensorEvidence = `${satellite} ${mission} ${instrument}`;
      if (/WV\s*0?3|WV03|WORLDVIEW\s*[- ]?3/i.test(sensorEvidence)) sensor = "worldview3";
      else if (/WV\s*0?2|WV02|WORLDVIEW\s*[- ]?2/i.test(sensorEvidence)) sensor = "worldview2";
      else if ((/^SSOT$/i.test(mission) || /FASAT/i.test(sensorEvidence)) && /NAOMI|SSOT|FASAT/i.test(sensorEvidence)) sensor = "fasat_charlie";
      const product = readField(["PRODUCTORDERID", "PRODUCT_ID", "PRODUCTID", "PRODUCT_NAME", "PRODUCTNAME"], ["productOrderId", "productId", "productName"]);
      const identity = sidecarIdentityMatch(product, file.name, targetLayer, rasterReference);
      if (selectedLayerIdRef.current !== targetLayer.id) {
        setMetadataMismatch(true);
        setMetadataMessage("Cambio la imagen seleccionada mientras se leia el sidecar. No se aplico ningun dato; vuelve a cargarlo para la imagen actual.");
        return;
      }
      if (identity !== "match") {
        setMetadataMismatch(true);
        setMetadataMessage(identity === "mismatch"
          ? `El producto del sidecar (${product || file.name}) no coincide con la imagen seleccionada (${targetLayer.name}). No se aplico ningun dato ni banda. Puedes continuar con la asignacion manual.`
          : `No pude confirmar que ${file.name} corresponda a ${targetLayer.name}. No se aplico ningun dato ni banda; asigna los metadatos manualmente o carga el sidecar del producto exacto.`);
        return;
      }

      const acquisition = readField(["IMAGING_DATE", "EARLIESTACQTIME", "FIRSTLINETIME", "ACQUISITION_DATE", "ACQUISITION_TIME"], ["imagingDate", "earliestAcqTime", "firstLineTime", "acquisitionDate"]);
      const acquisitionDate = acquisition.match(/\d{4}-\d{2}-\d{2}/)?.[0] || "";
      const processing = readField(["PRODUCTLEVEL", "PROCESSING_LEVEL", "SCENE_PROCESSING_LEVEL", "PROCESSINGLEVEL"], ["productLevel", "processingLevel"]);
      const radiometricLevel = readField([], ["radiometricLevel"]);
      const panSharpenAlgorithm = readField([], ["panSharpenAlgorithm"]);
      const radiometricText = readField(["RADIOMETRIC_UNIT", "RADIOMETRICUNIT", "DATA_UNIT", "DATAUNIT", "QUANTIFICATION_UNIT"], ["radiometricUnit", "dataUnit", "quantificationUnit"]).toLowerCase();
      let declaredUnit: SceneProfile["radiometric_unit"] | undefined;
      if (/surface\s+reflectance/.test(radiometricText)) declaredUnit = "surface_reflectance";
      else if (/toa|top.of.atmosphere/.test(radiometricText) && /reflectance/.test(radiometricText)) declaredUnit = "toa_reflectance";
      else if (/radiance/.test(radiometricText)) declaredUnit = "radiance";
      else if (/^\s*dn\s*$|digital numbers?/.test(radiometricText)) declaredUnit = "dn";

      let sourceCatalog: IndexCatalog | null = null;
      let catalogWarning = "";
      try {
        sourceCatalog = await getIndexCatalog(projectId, targetLayer.id, token);
        if (selectedLayerIdRef.current === targetLayer.id) setCatalog(sourceCatalog);
      } catch (reason) {
        sourceCatalog = catalog;
        catalogWarning = ` No pude releer la lista TIFF (${reason instanceof Error ? reason.message : "error desconocido"}); no se cambiaron bandas automáticamente.`;
      }
      if (selectedLayerIdRef.current !== targetLayer.id) {
        setMetadataMismatch(true);
        setMetadataMessage("Cambio la imagen seleccionada mientras se verificaban sus bandas. No se aplico ningun dato; vuelve a cargar el sidecar para la imagen actual.");
        return;
      }

      const resolvedSensor = sensor || scene.sensor;
      const bandList = rasterProvenance(targetLayer, sourceCatalog).parsed_band_list || [];
      const wv3Mapping = resolvedSensor === "worldview3" ? worldView3VnirMapping(bandList, rasterBandCount(targetLayer)) : null;
      const fasatMapping = resolvedSensor === "fasat_charlie"
        ? fasatCharlieBandMapping({ red: xmlValue("RED_CHANNEL"), green: xmlValue("GREEN_CHANNEL"), blue: xmlValue("BLUE_CHANNEL") }, rasterBandCount(targetLayer))
        : null;
      const autoMapping = wv3Mapping || fasatMapping;
      const mappingLabel = wv3Mapping ? "bandas WV-3 VNIR" : fasatMapping ? "bandas FASat-Charlie" : "";
      const data: Partial<SceneProfile> = {};
      if (sensor) data.sensor = sensor;
      if (product) data.product_id = product;
      if (acquisitionDate) data.acquisition_date = acquisitionDate;
      if (processing) data.processing_level = processing;
      if (declaredUnit && resolvedSensor !== "worldview3") data.radiometric_unit = declaredUnit;
      if (resolvedSensor === "worldview3") {
        data.radiometric_unit = "dn";
        data.scale_factor = 1;
        data.additive_offset = 0;
      }
      const sourceNote = `Sidecar ${file.name} cotejado con ${targetLayer.name}${wv3Mapping ? `; WV-3 VNIR Multi-8, bandList TIFF=[${bandList.join(", ")}] conservado como procedencia; canales según orden Multi-8 estándar; valores almacenados en DN${radiometricLevel ? `; radiometricLevel=${radiometricLevel}` : ""}${panSharpenAlgorithm ? `; panSharpenAlgorithm=${panSharpenAlgorithm}` : ""}` : fasatMapping ? "; FASat-Charlie RGB obtenido de Band_Display_Order y NIR en la banda restante; calibracion por banda no aplicada" : "."}`;
      setScene((current) => {
        const existingNotes = current.notes.trim();
        return {
          ...current,
          ...data,
          band_mapping: autoMapping ? { ...current.band_mapping, ...autoMapping } : current.band_mapping,
          notes: existingNotes.includes(sourceNote) ? current.notes : existingNotes ? `${existingNotes}\n${sourceNote}` : sourceNote,
        };
      });
      if (autoMapping) {
        const rgb = rgbBandsFromMapping(autoMapping, rasterBandCount(targetLayer));
        if (rgb) setRgbBands(rgb);
      }
      const imported = [sensor && "sensor", product && "producto", acquisitionDate && "fecha", processing && "nivel", mappingLabel].filter(Boolean);
      const mappingNotice = wv3Mapping
        ? `Mapeo WV-3 VNIR Multi-8 aplicado en el orden estándar del TIFF: Rojo ${wv3Mapping.red}, Verde ${wv3Mapping.green}, Azul ${wv3Mapping.blue}, NIR1 ${wv3Mapping.nir}; SWIR queda sin asignar. La lista bandList se conserva como procedencia, no como orden de los planos. El raster se registra como DN, no radiancia/reflectancia; el .IMD aporta absCalFactor/effectiveBandwidth y la conversión requiere también GAIN/OFFSET vigentes.`
        : fasatMapping
          ? `Mapeo FASat-Charlie aplicado desde Band_Display_Order: Rojo ${fasatMapping.red}, Verde ${fasatMapping.green}, Azul ${fasatMapping.blue}, NIR ${fasatMapping.nir}; SWIR queda sin asignar. La unidad no se infiere de coeficientes por banda y estos no se aplicaron.`
          : "No se pudo verificar un mapeo automático compatible; conserva o completa las bandas manualmente.";
      const followUp = `Metadatos de ${file.name} cotejados e importados${imported.length ? ` (${imported.join(", ")})` : ""}. ${mappingNotice} Revisa los datos y pulsa «Guardar ficha y bandas» para conservarlos.${catalogWarning}`;
      setMetadataMessage(followUp);
    } catch (reason) {
      setError(`No pude leer los metadatos: ${reason instanceof Error ? reason.message : "error desconocido"}`);
    }
  };

  const saveScene = async (event: FormEvent) => {
    event.preventDefault();
    if (!layer) return;
    setSceneBusy(true);
    setError("");
    setSavedMessage("");
    try {
      const saved = await putSceneProfile(projectId, { ...scene, layer_id: layer.id }, token);
      const indexData = await getIndexCatalog(projectId, layer.id, token);
      setScene(saved);
      setCatalog(indexData);
      setSavedMessage("Ficha de escena guardada.");
    } catch (reason) { setError((reason as Error).message); }
    finally { setSceneBusy(false); }
  };

  const startNewPolygon = () => {
    setSelectedSampleId(null);
    setEditingId(null);
    setDraft([]);
    setClassLabel("sin_confirmar");
    setSpeciesName("Sin confirmar");
    setVerification("unverified");
    setNotes("");
    setDrawing(true);
    setSavedMessage("");
  };

  const finishPolygon = () => {
    if (!draft || draft.length < 3) { setError("Marca al menos tres vertices para cerrar el poligono."); return; }
    setDrawing(false);
    setError("");
  };

  const saveSample = async (event: FormEvent) => {
    event.preventDefault();
    if (!layer) return;
    if (!editingId && (drawing || !draft || draft.length < 3)) { setError("Cierra el poligono antes de guardar la etiqueta."); return; }
    setSampleBusy(true);
    setError("");
    setSavedMessage("");
    try {
      if (editingId) {
        await updateCannabisSample(projectId, editingId, { class_label: classLabel, species_name: speciesName.trim(), verification_status: verification, notes }, token);
        setSavedMessage("Etiqueta del poligono actualizada.");
      } else {
        const payload: CannabisSamplePayload = {
          layer_id: layer.id,
          class_label: classLabel,
          species_name: speciesName.trim(),
          verification_status: verification,
          notes,
          geometry_pixel: draft || [],
        };
        await createCannabisSample(projectId, payload, token);
        setSavedMessage("Poligono y etiqueta de investigacion guardados.");
      }
      await refreshSamples(layer.id);
      setDraft(null);
      setEditingId(null);
      setDrawing(false);
    } catch (reason) { setError((reason as Error).message); }
    finally { setSampleBusy(false); }
  };

  const editSample = (sample: CannabisSample) => {
    setSelectedSampleId(sample.id);
    setEditingId(sample.id);
    setDraft(null);
    setDrawing(false);
    setClassLabel(sample.class_label);
    setSpeciesName(sample.species_name);
    setVerification(sample.verification_status);
    setNotes(sample.notes);
    setError("");
    setSavedMessage("");
  };

  const removeSample = async (sample: CannabisSample) => {
    if (!window.confirm(`¿Eliminar el poligono “${sample.species_name}” y su etiqueta? El raster original no se modifica.`)) return;
    try {
      await deleteCannabisSample(projectId, sample.id, token);
      if (layer) await refreshSamples(layer.id);
      if (selectedSampleId === sample.id) setSelectedSampleId(null);
      if (editingId === sample.id) setEditingId(null);
      setSavedMessage("Poligono de investigacion eliminado.");
    } catch (reason) { setError((reason as Error).message); }
  };

  const exportCsv = async () => {
    if (!layer) return;
    try {
      await downloadSpectralSignatures(projectId, layer.id, token, csvOutputMode, pointsPerPolygon);
      setSavedMessage(csvOutputMode === "summary"
        ? "CSV resumen generado: una fila por poligono con estadisticas de sus pixeles validos."
        : `CSV de pixeles generado con hasta ${pointsPerPolygon} muestras por poligono.`);
    }
    catch (reason) { setError((reason as Error).message); }
  };

  const visibleSamples = samples.filter((sample) => sample.layer_id === layer?.id);
  const currentDraft = draft && draft.length ? draft : null;
  const pixelExportPending = visibleSamples.filter((sample) =>
    !["cannabis", "otra_especie"].includes(sample.class_label)
    || !["field_confirmed", "reference"].includes(sample.verification_status),
  );
  const indexNeedsMapping = mode === "index" && (!selectedIndexInfo?.available || !indexMappingComplete);
  const profileIsReflectance = scene.radiometric_unit === "toa_reflectance" || scene.radiometric_unit === "surface_reflectance";

  return <div className="cannabis-research-overlay" role="dialog" aria-modal="true" aria-label="Modulo de investigacion Cannabis">
    <header className="cr-header">
      <div className="cr-brand"><span><FlaskConical size={19} /></span><div><strong>Investigacion Cannabis</strong><small>Etiquetas de campo, firmas espectrales e indices exploratorios</small></div></div>
      <div className="cr-header-actions"><span className="cr-isolated"><Layers3 size={13} /> Datos aislados del flujo operacional</span><button type="button" className="cr-close" onClick={onClose} aria-label="Cerrar modulo"><X size={20} /></button></div>
    </header>
    <div className="cr-layout">
      <aside className="cr-sidebar">
        <section className="cr-section">
          <div className="cr-section-title"><div><span className="cr-eyebrow">ESCENA</span><h2>Raster de investigacion</h2></div><MapPin size={17} /></div>
          {rasterLayers.length ? <label className="cr-field">Imagen multibanda
            <select value={layer?.id || ""} onChange={(event) => setLayerId(Number(event.target.value))}>
              {rasterLayers.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
            </select>
          </label> : <p className="cr-empty">No hay raster en este proyecto. Carga primero un GeoTIFF multibanda.</p>}
          {layer && <div className="cr-raster-facts"><span>{widthHeight.width.toLocaleString("es-CL")} × {widthHeight.height.toLocaleString("es-CL")} px</span><span>{bandCount} bandas</span><span className="cr-hash" title={layer.checksum_sha256}>SHA-256 {layer.checksum_sha256.slice(0, 12)}…</span></div>}
        </section>

        {layer && <>
          <form className="cr-section cr-scene-form" onSubmit={saveScene}>
            <div className="cr-section-title"><div><span className="cr-eyebrow">PROCEDENCIA</span><h2>Ficha de escena</h2></div></div>
            <p className="cr-hint">Al cargar un sidecar .IMD, .XML o .DIM se coteja su producto con esta imagen. Si coincide y el TIFF confirma WV-3 VNIR Multi-8, se asigna el orden estándar de sus canales (1 costero, 2 azul, 3 verde, 4 amarillo, 5 rojo, 6 borde rojo, 7 NIR1, 8 NIR2). Si no coincide o no se puede verificar, puedes completar la ficha y asignar bandas manualmente.</p>
            <label className="cr-field cr-metadata-file">Cargar sidecar de metadatos<input type="file" accept=".imd,.xml,.dim" onChange={(event) => void importSceneMetadata(event)} /></label>
            {metadataMessage && <p className={metadataMismatch ? "cr-warning" : "cr-metadata-message"} role={metadataMismatch ? "alert" : "status"}>{metadataMessage}</p>}
            <label className="cr-field">Sensor
              <select value={scene.sensor} onChange={(event) => updateScene({ sensor: event.target.value as SceneProfile["sensor"] })}>
                <option value="unknown">Desconocido</option><option value="worldview2">WorldView-2</option><option value="worldview3">WorldView-3</option><option value="fasat_charlie">FASat-Charlie</option><option value="other">Otro</option>
              </select>
            </label>
            <label className="cr-field">Identificador del producto<input value={scene.product_id} maxLength={255} onChange={(event) => updateScene({ product_id: event.target.value })} placeholder="Nombre o ID del producto" /></label>
            <div className="cr-grid-two">
              <label className="cr-field">Fecha de captura<input type="date" value={scene.acquisition_date} onChange={(event) => updateScene({ acquisition_date: event.target.value })} /></label>
              <label className="cr-field">Nivel de proceso<input value={scene.processing_level} maxLength={80} onChange={(event) => updateScene({ processing_level: event.target.value })} placeholder="Ej. ortorrectificado" /></label>
            </div>
            <label className="cr-field">Unidad radiometrica
              <select value={scene.radiometric_unit} onChange={(event) => updateScene({ radiometric_unit: event.target.value as SceneProfile["radiometric_unit"] })}>
                <option value="unknown">Desconocida</option><option value="dn">DN</option><option value="radiance">Radiancia</option><option value="toa_reflectance">Reflectancia TOA</option><option value="surface_reflectance">Reflectancia de superficie</option>
              </select>
            </label>
            <div className="cr-grid-two">
              <label className="cr-field">Factor reflectancia<input type="number" step="any" value={scene.scale_factor} onChange={(event) => updateScene({ scale_factor: Number(event.target.value) })} disabled={!profileIsReflectance} /></label>
              <label className="cr-field">Offset reflectancia<input type="number" step="any" value={scene.additive_offset} onChange={(event) => updateScene({ additive_offset: Number(event.target.value) })} disabled={!profileIsReflectance} /></label>
            </div>
            <p className="cr-hint">Transformacion uniforme por banda: valor almacenado × factor + offset. Verifica el manual antes de declararla; no reemplaza calibracion especifica por banda.</p>
            {scene.sensor === "worldview3" && scene.radiometric_unit === "dn" && <p className="cr-warning">DN son conteos digitales, no radiancia ni reflectancia. Aunque el .IMD indique radiometricLevel=Corrected, eso no equivale a radiancia física. El .IMD aporta absCalFactor/effectiveBandwidth; hacen falta GAIN/OFFSET vigentes y, para reflectancia, la conversión TOA. {wv3PanSharpenAlgorithm ? `Este .IMD registra panSharpenAlgorithm=${wv3PanSharpenAlgorithm}; Maxar advierte que el pan-sharpen puede alterar DN de forma no lineal.` : "Maxar recomienda cautela con productos pan-sharpened porque pueden alterar DN de forma no lineal."} Las firmas siguen siendo exploratorias y no comparables físicamente entre sensores.</p>}
            <label className="cr-zero-mask"><input type="checkbox" checked={scene.zero_is_nodata} onChange={(event) => updateScene({ zero_is_nodata: event.target.checked })} /> Excluir pixeles donde todas las bandas valen cero (fondo/no dato)</label>
            <div className="cr-band-mapping"><strong>Correspondencia de bandas</strong><small>Se asigna automáticamente solo cuando el sidecar coincide y el orden del producto se puede verificar. También puedes ajustar cada rol manualmente.</small>
              {Object.entries(ROLE_LABELS).map(([role, title]) => <label className="cr-field cr-mapping-field" key={role}>{title}
                <select value={scene.band_mapping[role] || ""} onChange={(event) => updateScene({ band_mapping: { ...scene.band_mapping, [role]: event.target.value } })}>
                  <option value="">Sin asignar</option>{bands.map((band) => <option key={band.index} value={band.index}>{band.index} · {band.name}</option>)}
                </select>
              </label>)}
              <p className="cr-hint cr-swir-help">SWIR 1/2 son roles de algunas fórmulas, no los números de banda del TIFF. Asigna un canal concreto solo tras cotejar su longitud de onda o respuesta espectral con los metadatos del producto. WorldView-2 y FASat-Charlie no incluyen SWIR; WorldView-3 tiene ocho canales SWIR propios, cuya numeración no equivale directamente a esos roles.</p>
            </div>
            <label className="cr-field">Notas de procedencia<textarea rows={2} maxLength={10000} value={scene.notes} onChange={(event) => updateScene({ notes: event.target.value })} placeholder="Proveedor, calibracion, observaciones…" /></label>
            <button className="cr-primary" type="submit" disabled={sceneBusy}>{sceneBusy ? "Guardando ficha…" : <><Save size={14} /> Guardar ficha y bandas</>}</button>
          </form>

          <section className="cr-section">
            <div className="cr-section-title"><div><span className="cr-eyebrow">INDICES</span><h2>Vista espectral</h2></div></div>
            <div className="cr-mode-buttons"><button type="button" className={mode === "rgb" ? "active" : ""} onClick={() => setMode("rgb")}>Composicion</button><button type="button" className={mode === "index" ? "active" : ""} onClick={() => setMode("index")}>Indice</button></div>
            {mode === "rgb" ? <><div className="cr-grid-three">{["R", "G", "B"].map((label, i) => <label className="cr-field" key={label}>{label}<select value={rgbBands[i] || 1} onChange={(event) => setRgbBands((current) => current.map((value, at) => at === i ? Number(event.target.value) : value))}>{bands.map((band) => <option key={band.index} value={band.index}>{band.index}</option>)}</select></label>)}</div><p className="cr-hint">Con mapeo disponible, la composición RGB se inicializa con Rojo, Verde y Azul de la ficha. Puedes cambiar cada canal; la selección de índices se configura aparte.</p></> : <>
              <label className="cr-field">Indice
                <select value={selectedIndex} onChange={(event) => setSelectedIndex(event.target.value)}>{(catalog?.indices || []).map((item) => <option key={item.id} value={item.id} disabled={!item.available}>{item.name}{item.available ? "" : " · no disponible"}</option>)}</select>
              </label>
              {selectedIndexInfo && <div className="cr-index-info"><strong>{selectedIndexInfo.formula}</strong><span>{selectedIndexInfo.description}</span></div>}
              {selectedIndex === "savi" && <label className="cr-field">Factor L · correccion del suelo<input type="number" min="0" max="1" step="0.05" value={lFactor} onChange={(event) => setLFactor(Math.min(1, Math.max(0, Number(event.target.value))))} /></label>}
              {!profileIsReflectance && <p className="cr-warning">Unidad radiometrica no confirmada: los indices que se muestran son exploratorios. EVI, SAVI y MSAVI2 requieren declarar reflectancia.</p>}
              {roles.map((role) => <label className="cr-field" key={role}>{ROLE_LABELS[role] || role}
                <select value={scene.band_mapping[role] || ""} onChange={(event) => updateScene({ band_mapping: { ...scene.band_mapping, [role]: event.target.value } })}>
                  <option value="">Asigna una banda</option>{bands.map((band) => <option key={band.index} value={band.index}>{band.index} · {band.name}</option>)}
                </select>
              </label>)}
              {indexNeedsMapping && <p className="cr-warning">Selecciona un indice disponible y asigna manualmente todas sus bandas para calcularlo.</p>}
            </>}
            {catalog?.raster_metadata?.parsed_band_list?.length ? <p className="cr-hint">bandList en la descripción TIFF: [{catalog.raster_metadata.parsed_band_list.join(", ")}]. Se conserva como procedencia y ayuda a reconocer el producto, pero no representa por sí sola el orden de los planos espectrales.</p> : null}
          </section>

          <section className="cr-section cr-annotation-section">
            <div className="cr-section-title"><div><span className="cr-eyebrow">MUESTRAS</span><h2>Poligonos etiquetados</h2></div><span className="cr-count">{visibleSamples.length}</span></div>
            <div className="cr-draw-actions">
              <button className="cr-primary" type="button" onClick={startNewPolygon} disabled={drawing}><MapPin size={14} /> Dibujar poligono</button>
              {drawing && <><button className="cr-secondary" type="button" onClick={finishPolygon} disabled={(draft?.length || 0) < 3}>Cerrar poligono</button><button className="cr-secondary" type="button" onClick={() => { setDrawing(false); setDraft(null); }}>Cancelar</button></>}
            </div>
            {currentDraft && !drawing && !editingId && <p className="cr-hint">Poligono preparado con {currentDraft.length} vertices. Completa la etiqueta y guardalo.</p>}
            {(editingId || (currentDraft && !drawing)) && <form className="cr-label-form" onSubmit={saveSample}>
              <div className="cr-label-title">{editingId ? "Editar etiqueta" : "Etiqueta del poligono"}</div>
              <label className="cr-field">Clase
                <select value={classLabel} onChange={(event) => setClassLabel(event.target.value as CannabisClassLabel)}><option value="sin_confirmar">Sin confirmar</option><option value="cannabis">Cannabis</option><option value="otra_especie">Otra especie</option></select>
              </label>
              <label className="cr-field">Especie / descripcion<input value={speciesName} onChange={(event) => setSpeciesName(event.target.value)} maxLength={180} required /></label>
              <p className="cr-hint">La clase y la verificación alimentan la etiqueta binaria de presencia. El nombre de especie es un detalle taxonómico adicional; conserva «Sin confirmar» si no tienes confirmación. No se completará por inferencia.</p>
              <label className="cr-field">Verificacion
                <select value={verification} onChange={(event) => setVerification(event.target.value as VerificationStatus)}><option value="unverified">Sin verificar</option><option value="field_confirmed">Confirmada en terreno</option><option value="reference">Referencia bibliografica</option></select>
              </label>
              <label className="cr-field">Notas<textarea value={notes} onChange={(event) => setNotes(event.target.value)} maxLength={10000} rows={2} /></label>
              <button className="cr-primary" type="submit" disabled={sampleBusy}>{sampleBusy ? "Guardando…" : "Guardar etiqueta"}</button>
            </form>}
            <div className="cr-sample-list">{visibleSamples.map((sample) => {
              const taxonPending = hasPendingCannabisTaxon(sample);
              return <article key={sample.id} className={`cr-sample-row ${selectedSampleId === sample.id ? "selected" : ""}`} onClick={() => setSelectedSampleId(sample.id)}>
              <span className="cr-sample-dot" style={{ background: sampleColor(sample) }} />
              <div className="cr-sample-main"><strong>{sample.species_name.trim() || "Especie sin indicar"}</strong><small>{sample.class_label === "cannabis" ? "Cannabis" : sample.class_label === "otra_especie" ? "Otra especie" : "Sin confirmar"} · {sample.verification_status === "field_confirmed" ? "Terreno" : sample.verification_status === "reference" ? "Referencia" : "Sin verificar"}</small>{taxonPending && <small className="cr-hint">Presencia de Cannabis confirmada; resolución de especie pendiente.</small>}</div>
              <button type="button" title="Editar etiqueta" onClick={(event) => { event.stopPropagation(); editSample(sample); }}><Pencil size={14} /></button>
              <button type="button" title="Eliminar poligono" onClick={(event) => { event.stopPropagation(); void removeSample(sample); }}><Trash2 size={14} /></button>
              </article>;
            })}</div>
            <div className="cr-mode-buttons" role="group" aria-label="Modo de exportacion CSV">
              <button type="button" className={csvOutputMode === "summary" ? "active" : ""} aria-pressed={csvOutputMode === "summary"} onClick={() => setCsvOutputMode("summary")}>Resumen por poligono</button>
              <button type="button" className={csvOutputMode === "pixels" ? "active" : ""} aria-pressed={csvOutputMode === "pixels"} onClick={() => setCsvOutputMode("pixels")}>Una fila por pixel</button>
            </div>
            {csvOutputMode === "pixels" ? <>
              <label className="cr-field cr-points-field">Pixeles muestreados por poligono<input type="number" min={1} max={10000} step={1} value={pointsPerPolygon} onChange={(event) => setPointsPerPolygon(Number(event.target.value))} aria-describedby="cr-points-help" /></label>
              <p className="cr-hint" id="cr-points-help">Se solicita una muestra aleatoria reproducible de hasta esta cantidad de pixeles validos por poligono. El valor predeterminado es 100; si hay menos pixeles, se usan todos.</p>
              {pixelExportPending.length > 0 && <p className="cr-warning" role="status">El CSV por pixel requiere clase y verificacion aptas. Hay {pixelExportPending.length} poligono(s) pendiente(s); edita esas etiquetas. El CSV resumen sigue disponible.</p>}
            </> : <p className="cr-hint">El resumen conserva una fila por poligono con estadisticas calculadas a partir de sus pixeles validos.</p>}
            <button className="cr-secondary cr-export" type="button" onClick={() => void exportCsv()} disabled={!visibleSamples.length || (csvOutputMode === "pixels" && (pixelExportPending.length > 0 || !Number.isInteger(pointsPerPolygon) || pointsPerPolygon < 1 || pointsPerPolygon > 10000))}><Download size={14} /> {csvOutputMode === "pixels" ? "Exportar CSV por pixel" : "Exportar CSV resumen"}</button>
            <p className="cr-hint">Ambos formatos pertenecen al flujo de investigacion; no se envian al entrenamiento operacional.</p>
          </section>
        </>}
      </aside>

      <main className="cr-map-stage">
        <div className="cr-map-toolbar"><div><span className="cr-live-dot" />{layer ? `${layer.name} · ${widthHeight.width.toLocaleString("es-CL")} × ${widthHeight.height.toLocaleString("es-CL")} px` : "Carga una imagen para empezar"}</div><div className="cr-map-legend"><span><i className="confirmed" /> Cannabis confirmado</span><span><i className="hypothesis" /> Cannabis por verificar</span><span><i className="other" /> Otra especie</span></div></div>
        {layer && widthHeight.width > 0 && widthHeight.height > 0 ? <MapContainer crs={L.CRS.Simple} center={[-widthHeight.height / 2, widthHeight.width / 2]} zoom={-3} minZoom={-12} maxZoom={5} zoomSnap={0.25} scrollWheelZoom doubleClickZoom={!drawing} className="cr-map">
          <ZoomControl position="bottomright" />
          <ResearchCursorCoordinates />
          <FitResearchRaster width={widthHeight.width} height={widthHeight.height} />
          <AuthenticatedResearchTiles projectId={projectId} layerId={layer.id} token={token} query={query} width={widthHeight.width} height={widthHeight.height} onError={onTileError} />
          <DrawEvents enabled={drawing} width={widthHeight.width} height={widthHeight.height} onPoint={onDrawPoint} />
          {visibleSamples.map((sample) => <Polygon key={sample.id} positions={sample.geometry_pixel.map(pixelToMap)} pathOptions={{ color: sampleColor(sample), weight: selectedSampleId === sample.id ? 3 : 2, fillColor: sampleColor(sample), fillOpacity: selectedSampleId === sample.id ? 0.32 : 0.18 }} eventHandlers={{ click: () => setSelectedSampleId(sample.id) }} />)}
          {currentDraft && <><Polyline positions={currentDraft.map(pixelToMap)} pathOptions={{ color: "#51e0b0", weight: 2, dashArray: "5 4" }} />{currentDraft.map((point, i) => <CircleMarker key={`draft-${i}`} center={pixelToMap(point)} radius={4} pathOptions={{ color: "#17251f", fillColor: "#51e0b0", fillOpacity: 1 }} />)}{!drawing && currentDraft.length > 2 && <Polygon positions={currentDraft.map(pixelToMap)} pathOptions={{ color: "#51e0b0", fillColor: "#51e0b0", fillOpacity: 0.16, dashArray: "5 4" }} />}</>}
        </MapContainer> : <div className="cr-map-empty"><Layers3 size={35} /><strong>El mapa de investigacion esta listo</strong><span>Sube o selecciona un GeoTIFF raster en el proyecto Cannabis.</span></div>}
        {mode === "index" && selectedIndexInfo && <div className="cr-map-index-badge"><strong>{selectedIndexInfo.name}</strong><span>{profileIsReflectance ? `${scene.radiometric_unit.replace(/_/g, " ")} · factor ${scene.scale_factor}` : "Vista exploratoria · radiometria pendiente"}</span></div>}
        {drawing && <div className="cr-draw-tip">Haz clic para agregar vertices al poligono. Pulsa «Cerrar poligono» al terminar.</div>}
        {error && <div className="cr-toast cr-toast-error" role="alert"><span>{error}</span><button type="button" onClick={() => setError("")} aria-label="Cerrar error"><X size={14} /></button></div>}
        {savedMessage && <div className="cr-toast cr-toast-success" role="status">{savedMessage}<button type="button" onClick={() => setSavedMessage("")} aria-label="Cerrar aviso"><X size={14} /></button></div>}
      </main>
    </div>
  </div>;
}
