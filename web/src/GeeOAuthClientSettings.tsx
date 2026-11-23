import { useRef, useState } from "react";
import type { ChangeEvent } from "react";
import { Check, Copy, KeyRound, Trash2, Upload } from "lucide-react";
import { ApiError, deleteGeeOAuthClient, uploadGeeOAuthClient } from "./api";
import type { GeeDriveStatus } from "./api";

type Props = {
  token: string;
  projectId: number;
  status: GeeDriveStatus;
  onStatusChange: (status: GeeDriveStatus) => void;
};

export default function GeeOAuthClientSettings({ token, projectId, status, onStatusChange }: Props) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState("");
  const [error, setError] = useState("");

  async function copyRedirectUri() {
    if (!status.redirect_uri) return;
    try {
      await navigator.clipboard.writeText(status.redirect_uri);
      setFeedback("URL copiada");
      setError("");
    } catch {
      setError("No se pudo copiar automáticamente. Selecciona y copia la URL visible.");
      setFeedback("");
    }
  }

  async function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const input = event.currentTarget;
    const file = input.files?.[0];
    input.value = "";
    if (!file) return;
    setBusy(true);
    setError("");
    setFeedback("");
    try {
      const updated = await uploadGeeOAuthClient(token, projectId, file);
      onStatusChange(updated);
      setFeedback("Cliente guardado cifrado. Ahora conecta tu cuenta Google.");
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : "No se pudo guardar el cliente OAuth.");
    } finally {
      setBusy(false);
    }
  }

  async function removeClient() {
    setBusy(true);
    setError("");
    setFeedback("");
    try {
      onStatusChange(await deleteGeeOAuthClient(token, projectId));
      setFeedback("Cliente propio eliminado. El cliente del sistema queda disponible si está configurado.");
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : "No se pudo eliminar el cliente OAuth.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <details className="gee-credential-help gee-oauth-settings">
      <summary>Configuración de Google OAuth · opcional</summary>
      <div>
        <p>Tu cuenta Google y el proyecto de Google Cloud habilitado para Earth Engine determinan la identidad, cuotas y facturación que Google aplique. El JSON OAuth sólo identifica la aplicación; no concede acceso a GEE ni aumenta cuotas.</p>
        <p>Por defecto puedes usar el cliente OAuth del sistema. Si administras tu propia aplicación, descarga un cliente de tipo <strong>Aplicación web</strong> y registra esta URL exacta en Google Cloud Console → APIs y servicios → Credenciales → URI de redirección autorizadas:</p>
        {status.redirect_uri ? <div className="gee-oauth-callback"><code>{status.redirect_uri}</code><button type="button" className="icon-button" onClick={copyRedirectUri} aria-label="Copiar URL de retorno" title="Copiar URL"><Copy size={14} /></button></div> : <p className="gee-oauth-warning">La URL de retorno aún no está configurada por el administrador del sistema.</p>}
        <p className="gee-oauth-current">Cliente activo: {status.has_custom_oauth_client ? "cliente propio de este usuario/proyecto (secreto cifrado en el servidor)" : status.configured ? "cliente del sistema" : "sin configurar"}.</p>
        <div className="gee-actions gee-oauth-actions">
          <button type="button" className="secondary-button compact" onClick={() => fileInputRef.current?.click()} disabled={busy || !status.redirect_uri}>
            {status.has_custom_oauth_client ? <KeyRound size={13} /> : <Upload size={13} />}
            {busy ? "Guardando…" : status.has_custom_oauth_client ? "Reemplazar JSON" : "Usar mi JSON OAuth"}
          </button>
          {status.has_custom_oauth_client && <button type="button" className="secondary-button compact" onClick={removeClient} disabled={busy}><Trash2 size={13} />Quitar</button>}
          <input ref={fileInputRef} className="file-input" type="file" accept=".json,application/json" onChange={handleFileChange} disabled={busy} />
        </div>
        {feedback && <small className="gee-oauth-feedback" role="status"><Check size={12} />{feedback}</small>}
        {(error || status.message) && <small className="gee-oauth-warning" role="alert">{error || status.message}</small>}
      </div>
    </details>
  );
}
