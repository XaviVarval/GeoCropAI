import { useEffect, useState } from "react";
import * as L from "leaflet";
import { MapContainer, ZoomControl, useMap } from "react-leaflet";
import { X } from "lucide-react";
import { API_BASE, type Layer } from "./api";

function FitRaster({ width, height }: { width: number; height: number }) {
  const map = useMap();
  useEffect(() => { map.fitBounds([[-height, 0], [0, width]], { animate: false }); }, [map, width, height]);
  return null;
}

function AuthenticatedTiles({ layerId, token, bands, width, height, onError }: { layerId: number; token: string; bands: number[]; width: number; height: number; onError: (message: string) => void }) {
  const map = useMap();
  const bandKey = bands.join(",");
  useEffect(() => {
    const controllers = new Set<AbortController>();
    class RasterGrid extends L.GridLayer {
      createTile(coords: { x: number; y: number; z: number }, done: (error?: Error, tile?: HTMLElement) => void): HTMLElement {
        const tile = document.createElement("img");
        tile.alt = "";
        const controller = new AbortController();
        controllers.add(controller);
        const url = `${API_BASE}/api/v1/layers/${layerId}/tiles/${coords.z}/${coords.x}/${coords.y}?bands=${encodeURIComponent(bandKey)}`;
        fetch(url, { headers: { Authorization: `Bearer ${token}` }, signal: controller.signal })
          .then(async (response) => {
            if (response.status === 204) { done(undefined, tile); return; }
            if (!response.ok) throw new Error(`No se pudo cargar la tesela (${response.status}).`);
            const objectUrl = URL.createObjectURL(await response.blob());
            tile.onload = () => { URL.revokeObjectURL(objectUrl); done(undefined, tile); };
            tile.onerror = () => { URL.revokeObjectURL(objectUrl); done(new Error("Imagen de tesela inválida"), tile); };
            tile.src = objectUrl;
          })
          .catch((error: Error) => {
            if (error.name !== "AbortError") { onError(error.message); done(error, tile); }
          })
          .finally(() => controllers.delete(controller));
        return tile;
      }
    }
    const grid = new RasterGrid({ tileSize: 256, noWrap: true, bounds: L.latLngBounds([[-height, 0], [0, width]]), minZoom: -12, maxZoom: 5, updateWhenZooming: false });
    grid.addTo(map);
    return () => { controllers.forEach((controller) => controller.abort()); map.removeLayer(grid); };
  }, [map, layerId, token, bandKey, width, height, onError]);
  return null;
}

export default function HighQualityRasterViewer({ layer, token, bands, onClose }: { layer: Layer; token: string; bands: number[]; onClose: () => void }) {
  const [error, setError] = useState("");
  const width = Number(layer.metadata.width || layer.metadata.raster_width || 0);
  const height = Number(layer.metadata.height || layer.metadata.raster_height || 0);
  useEffect(() => {
    const close = (event: KeyboardEvent) => { if (event.key === "Escape") onClose(); };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [onClose]);
  return <div className="modal-backdrop quality-viewer-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}>
    <section className="quality-viewer" role="dialog" aria-modal="true" aria-label={`Vista de alta calidad de ${layer.name}`}>
      <header className="quality-viewer-header"><div><strong>{layer.name}</strong><span>GeoTIFF original · {width.toLocaleString("es-CL")} × {height.toLocaleString("es-CL")} píxeles · bandas {bands.join(" / ")}</span></div><button type="button" className="icon-button" aria-label="Cerrar vista de alta calidad" onClick={onClose}><X /></button></header>
      {width > 0 && height > 0 ? <MapContainer crs={L.CRS.Simple} center={[-height / 2, width / 2]} zoom={-3} minZoom={-12} maxZoom={5} zoomSnap={0.25} scrollWheelZoom className="quality-viewer-map" zoomControl={false}>
        <ZoomControl position="bottomright" /><FitRaster width={width} height={height} /><AuthenticatedTiles layerId={layer.id} token={token} bands={bands} width={width} height={height} onError={setError} />
      </MapContainer> : <p>Esta capa no informa dimensiones para abrir la vista.</p>}
      {error && <p className="quality-viewer-error" role="alert">{error}</p>}
      <footer>Acerca con la rueda o los controles. Cada fragmento se lee del TIFF original; la composición RGB es sólo visual.</footer>
    </section>
  </div>;
}
