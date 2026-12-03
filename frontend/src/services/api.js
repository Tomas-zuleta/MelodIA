const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000"
).replace(/\/$/, "");

export class ApiError extends Error {
  constructor(message, code = "INTERNAL_ERROR", status = 0, details = null) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

async function request(path, options = {}) {
  let response;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), path === "/predict" ? 150000 : 90000);

  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      signal: controller.signal,
      headers: {
        "Content-Type": "application/json",
        ...options.headers,
      },
    });
  } catch (error) {
    clearTimeout(timeout);
    if (error.name === "AbortError") throw new ApiError("El análisis superó el tiempo de espera.", "TIMEOUT");
    throw new ApiError(
      "No fue posible comunicarse con el backend. Verifica que FastAPI esté ejecutándose.",
      "BACKEND_UNAVAILABLE",
      0
    );
  }

  const body = await response.json().catch(() => null);
  clearTimeout(timeout);

  if (!response.ok) {
    const error = body?.error;
    throw new ApiError(
      error?.message || "El servidor no pudo completar la solicitud.",
      error?.code || "REQUEST_FAILED",
      response.status,
      error?.details ?? null
    );
  }

  return body;
}

/**
 * @param {string} url URL HTTPS directa a un MP3 o WAV.
 * @returns {Promise<{
 *   genre: string | null,
 *   confidence: number,
 *   probabilities: Array<{genre: string, probability: number}>,
 *   tempo_bpm: number | null,
 *   warning: string | null
 * }>}
 */
export function predictAudio(url) {
  return request("/predict", {
    method: "POST",
    body: JSON.stringify({ url }),
  });
}

export function getHealth() {
  return request("/health", { method: "GET" });
}
