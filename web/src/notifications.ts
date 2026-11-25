import type { Experiment, Job } from "./api";

export type NotificationFeedItem = {
  key: string;
  title: string;
  status: string;
  description: string;
  updatedAt: string;
  projectName: string;
  active: boolean;
};

function statusLabel(status: string, message = "", interrupted = false): string {
  if (status === "failed" && interrupted) return "Interrumpido";
  if (status === "failed" && /cancel(?:led|ed)/i.test(message)) return "Cancelada";
  if (status === "queued") return "En cola";
  if (status === "running") return "En proceso";
  if (status === "cancelling") return "Cancelando";
  if (status === "cancelled") return "Cancelada";
  if (status === "succeeded") return "Completada";
  if (status === "failed") return "Error";
  return status;
}

function geeTitle(job: Job): string {
  if (job.job_type === "gee_dataset_download") return "Creación de dataset CSV";
  if (job.job_type === "gee_stack_drive_export") return "Stack Sentinel-2 a Drive";
  return "Operación de Earth Engine";
}

function geeDescription(job: Job): string {
  const stage = typeof job.parameters.stage === "string" ? job.parameters.stage : "";
  if (job.status === "failed") return job.error_message || stage || "La operación no pudo completarse.";
  if (job.status === "succeeded") {
    return job.job_type === "gee_dataset_download"
      ? "El CSV está disponible en el flujo de entrenamiento."
      : "La exportación quedó disponible en la carpeta EarthEngine de Drive.";
  }
  if (job.status === "queued") return stage || "Esperando para comenzar.";
  return stage || "Earth Engine está procesando la solicitud.";
}

function trainingDescription(experiment: Experiment, job?: Job): string {
  const interruption = experiment.metrics.interruption_reason;
  const error = experiment.metrics.error;
  if (experiment.status === "failed") {
    if (typeof interruption === "string") return interruption;
    if (typeof error === "string") return error;
    return job?.error_message || "El entrenamiento no pudo completarse.";
  }
  if (experiment.status === "succeeded") {
    const f1 = Number(experiment.metrics.f1_score || 0) * 100;
    return `Modelo listo · F1 ${f1.toFixed(1)}%.`;
  }
  if (experiment.status === "cancelled") return typeof interruption === "string" ? interruption : "Entrenamiento cancelado.";
  if (experiment.status === "queued") return "Esperando para comenzar.";
  const progress = job ? `${Math.round(job.progress * 100)}% · ` : "";
  const stage = typeof job?.parameters.stage === "string" ? job.parameters.stage : "Procesando el entrenamiento";
  return `${progress}${stage}`;
}

export function buildNotificationFeed(
  geeJobs: Job[],
  experiments: Experiment[],
  trainingJobs: Record<string, Job>,
  projectName: string,
): NotificationFeedItem[] {
  const items: NotificationFeedItem[] = [
    ...geeJobs.map((job) => ({
      key: `${job.id}:${job.status}`,
      title: geeTitle(job),
      status: statusLabel(job.status, job.error_message || ""),
      description: geeDescription(job),
      updatedAt: job.updated_at,
      projectName,
      active: ["queued", "running", "cancelling"].includes(job.status),
    })),
    ...experiments.map((experiment) => {
      const job = trainingJobs[experiment.job_id];
      return {
        key: `${experiment.job_id}:${experiment.status}`,
        title: `${experiment.algorithm_id} · entrenamiento`,
        status: statusLabel(experiment.status, "", typeof experiment.metrics.interruption_reason === "string"),
        description: trainingDescription(experiment, job),
        updatedAt: job?.updated_at || experiment.updated_at,
        projectName,
        active: ["queued", "running", "cancelling"].includes(experiment.status),
      };
    }),
  ];

  return items
    .sort((first, second) => Date.parse(second.updatedAt) - Date.parse(first.updatedAt))
    .slice(0, 30);
}
