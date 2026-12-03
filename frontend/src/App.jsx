import { useEffect, useRef, useState } from "react";
import { Alert, Button, CircularProgress, TextField } from "@mui/material";
import { AudioLines, AudioWaveform, ChartNoAxesCombined, CircleHelp, FileAudio, FileMusic, Headphones, Link2, ListMusic, RotateCcw, ScanLine, Sparkles } from "lucide-react";
import { getHealth, predictAudio } from "./services/api";
import AudioPlayer from "./AudioPlayer";
import GenreCarousel from "./GenreCarousel";
import ScrollTitle, { typedText } from "./ScrollTitle";
import WaveArtwork from "./WaveArtwork";

const percent = new Intl.NumberFormat("es-CO", { style: "percent", maximumSignificantDigits: 4 });
const number = new Intl.NumberFormat("es-CO", { maximumFractionDigits: 2 });
const genreNames = {
  hip_hop: "Hip hop", reggaeton: "Reggaetón", electronica: "Electrónica",
  musica_clasica: "Música clásica", rnb: "R&B",
  musica_popular_colombiana: "Música popular colombiana",
};

function genreName(genre) {
  const label = genreNames[genre] ?? genre.replaceAll("_", " ");
  return label.charAt(0).toUpperCase() + label.slice(1);
}

function isYoutube(value) {
  try {
    return ["youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"].includes(new URL(value.trim()).hostname);
  } catch { return false; }
}

function validateUrl(value) {
  if (!value.trim()) return "";
  try {
    const url = new URL(value.trim());
    if (url.protocol !== "https:" || url.username || url.password) {
      return "Ingresa un enlace HTTPS público sin credenciales.";
    }
    if (/^(?:.*\.)?(?:spotify\.com)$/i.test(url.hostname)) {
      return "Usa un enlace directo a un archivo MP3 o WAV.";
    }
    if (/\.(?:html?|m4a|mp4|ogg|flac|aac|webm|wma|zip)\/?$/i.test(url.pathname)) {
      return "El enlace debe apuntar directamente a un MP3 o WAV.";
    }
  } catch {
    return "Ingresa una URL HTTPS válida.";
  }
  return "";
}

function GenreResults({ result, busy }) {
  return <section className="panel results" aria-labelledby="results-title" aria-busy={busy} data-scroll-reveal="right">
    {result && <div className="result-confetti" aria-hidden="true">
      {Array.from({ length: 26 }, (_, index) => <i key={index} style={{
        "--piece-x": `${((index * 37) % 100) - 50}vw`,
        "--piece-y": `${110 + ((index * 61) % 240)}px`,
        "--piece-rotation": `${index % 2 ? 440 : -370}deg`,
        "--piece-delay": `${(index % 8) * 28}ms`,
      }} />)}
    </div>}
    <div className="panel-heading">
      <span className="icon-box" aria-hidden="true"><ChartNoAxesCombined size={22} /></span>
      <div><ScrollTitle id="results-title" text="Resultados" /><p>Género, confianza y tempo estimado.</p></div>
    </div>
    {result ? <div className="result-content" aria-live="polite">
      <div className="result-metrics">
        <div><span>Género principal</span><strong>{result.genre ? genreName(result.genre) : "Sin clasificación"}</strong></div>
        <div><span>Confianza</span><strong>{percent.format(result.confidence)}</strong></div>
        <div><span>Tempo</span><strong>{result.tempo_bpm == null ? "Sin estimación" : `${number.format(result.tempo_bpm)} BPM`}</strong></div>
      </div>
      {result.warning && <Alert severity="warning">{result.warning}</Alert>}
      <ScrollTitle as="h3" text="Distribución de probabilidades" />
      <ul className="probabilities">
        {[...result.probabilities].sort((a, b) => b.probability - a.probability).map(({ genre, probability }) =>
          <li key={genre}>
            <div><span>{genreName(genre)}</span><strong>{percent.format(probability)}</strong></div>
            <div className="probability-track" aria-hidden="true"><span style={{ "--bar-width": `${probability * 100}%` }} /></div>
          </li>)}
      </ul>
    </div> : <div className="empty-results" role="status">
      <div className={`icon-box empty-icon${busy ? " listening" : ""}`} aria-hidden="true">
        {busy ? <AudioWaveform size={27} /> : <Headphones size={27} />}
      </div>
      <strong>{busy ? "Analizando tu pista" : "A la espera de una pista"}</strong>
      <p>{busy ? "Estamos procesando el audio y estimando el género." : "Los resultados aparecerán aquí después del análisis."}</p>
    </div>}
  </section>;
}

export default function App() {
  const [url, setUrl] = useState("");
  const [touched, setTouched] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [classes, setClasses] = useState([]);
  const [health, setHealth] = useState("checking");
  const input = useRef(null);
  const requestInFlight = useRef(false);
  const hasRequestedPrediction = useRef(false);
  const problem = validateUrl(url);
  const valid = Boolean(url.trim() && !problem);

  useEffect(() => {
    let active = true;
    getHealth().then(
      (data) => { if (active && !hasRequestedPrediction.current) { setClasses(data.classes ?? []); setHealth(data.model_available ? "ready" : "pending"); } },
      () => { if (active && !hasRequestedPrediction.current) setHealth("offline"); },
    );
    return () => { active = false; };
  }, []);

  useEffect(() => {
    if (typeof IntersectionObserver !== "function") return;
    const observer = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) entry.target.classList.remove("is-visible");
        else if (entry.intersectionRatio >= 0.18) entry.target.classList.add("is-visible");
      }
    }, { threshold: [0, 0.18] });
    for (const section of document.querySelectorAll("[data-scroll-reveal]")) observer.observe(section);
    return () => observer.disconnect();
  }, []);

  function updateUrl(value) {
    setUrl(value);
    setResult(null);
    setError("");
  }

  async function analyze(event) {
    event.preventDefault();
    if (!valid || requestInFlight.current) return;
    requestInFlight.current = true;
    hasRequestedPrediction.current = true;
    setBusy(true);
    setError("");
    setResult(null);
    try {
      const prediction = await predictAudio(url.trim());
      setClasses(prediction.probabilities.map((item) => item.genre));
      setResult(prediction);
      setHealth("ready");
    } catch (failure) {
      setError(failure.message);
      if (failure.code === "MODEL_NOT_READY") setHealth("pending");
      else if (failure.code === "BACKEND_UNAVAILABLE") setHealth("offline");
      else setHealth((previous) => previous === "checking" || previous === "offline" ? "connected" : previous);
    } finally {
      requestInFlight.current = false;
      setBusy(false);
    }
  }

  const healthLabel = {
    checking: "Consultando la API", ready: "Modelo disponible",
    pending: "Modelo pendiente", offline: "API sin conexión", connected: "API conectada",
  }[health];

  return <>
    <div className="landing-aurora" aria-hidden="true" />
    <header className="topbar">
      <div className="shell header-inner">
        <a className="brand" href="#" aria-label="MelodIA, inicio"><span className="brand-icon"><AudioLines size={21} /></span><span className="brand-name">Melod<span>IA</span></span></a>
        <nav aria-label="Navegación principal"><a href="#analizador">Analizador</a><a href="#como-funciona">Cómo funciona</a></nav>
        <span className={`health ${health}`} role="status"><i />{healthLabel}</span>
      </div>
    </header>
    <main className="shell">
      <section className="hero" aria-labelledby="hero-title">
        <div className="hero-copy">
          <div className="hero-kicker">
            <span className="hero-spark" aria-hidden="true" />
            <p className="eyebrow">Análisis musical con <span>IA</span></p>
          </div>
          <h1 id="hero-title" aria-label="Detecta el género de tu música.">
            <span aria-hidden="true">
              {typedText("Detecta el género")}<br className="desktop-break" />{" "}
              {typedText("de ", 18)}<em>{typedText("tu música.", 21)}</em>
            </span>
          </h1>
          <p className="hero-description">Pega el enlace de una pista para descubrir su género, la confianza de la clasificación y el tempo estimado.</p>
        </div>
        {classes.length > 0 && <GenreCarousel key={classes.join(",")} classes={classes} genreName={genreName} />}
      </section>
      <div className="workspace" id="analizador">
        <section className="panel analyzer" aria-labelledby="analyzer-title" data-scroll-reveal="left">
          <div className="panel-heading">
            <span className="icon-box" aria-hidden="true"><FileMusic size={22} /></span>
            <div><ScrollTitle id="analyzer-title" text="Analizar pista" /><p>Ingresa un MP3, WAV o enlace de YouTube autorizado.</p></div>
          </div>
          <form onSubmit={analyze}>
            <label htmlFor="audio-url">Enlace de audio</label>
            <TextField id="audio-url" className="audio-url-field" type="url" fullWidth value={url} inputRef={input} disabled={busy}
              onChange={(event) => updateUrl(event.target.value)} onBlur={() => setTouched(true)}
              placeholder="https://ejemplo.com/pista.mp3" error={Boolean(touched && problem)}
              helperText={touched && problem ? problem : undefined}
              slotProps={{ htmlInput: { autoComplete: "url", spellCheck: false } }}
            />
            <p className="format-note"><FileAudio size={15} /> MP3, WAV o YouTube <span>·</span> Máx. 50 MB <span>·</span> Mín. 10 s</p>
            {isYoutube(url) ? <p>Vista previa disponible en YouTube. Analiza únicamente audio autorizado.</p> : <AudioPlayer key={valid ? url.trim() : ""} url={valid ? url.trim() : ""} />}
            {error && <Alert severity="error" className="request-error">{error}</Alert>}
            <Button type="submit" variant="contained" fullWidth disableElevation disabled={!valid || busy}
              className="analyze-button" startIcon={busy ? <CircularProgress size={16} color="inherit" /> : <Sparkles size={17} />}>
              {busy ? "Analizando audio…" : "Analizar audio"}
            </Button>
            {result && <Button className="reset-button" startIcon={<RotateCcw size={15} />} onClick={() => {
              updateUrl("");
              setTouched(false);
              input.current?.focus();
            }}>Nuevo análisis</Button>}
          </form>
        </section>
        <GenreResults result={result} busy={busy} />
      </div>
      <section className="signal-panel" aria-labelledby="signal-title" data-scroll-reveal="up">
        <div className="signal-copy">
          <span className="icon-box" aria-hidden="true"><AudioWaveform size={22} /></span>
          <ScrollTitle id="signal-title" text="Señal de audio" />
          <p>El modelo trabaja con audio a 22,05 kHz y lo convierte en un espectrograma Mel para estimar el género.</p>
        </div>
        <WaveArtwork />
      </section>
      <section className="workflow" id="como-funciona" aria-labelledby="workflow-title" data-scroll-reveal="cards">
        <ScrollTitle id="workflow-title" text="Cómo funciona" icon={<CircleHelp size={20} aria-hidden="true" />} />
        <div className="workflow-grid">
          <div><span className="icon-box" aria-hidden="true"><Link2 size={20} /></span><ScrollTitle as="h3" text="Comparte el enlace" /><p>Usa una URL HTTPS a un MP3, WAV o video de YouTube autorizado.</p></div>
          <div><span className="icon-box" aria-hidden="true"><ScanLine size={20} /></span><ScrollTitle as="h3" text="Analizamos la señal" /><p>La red neuronal clasifica el audio a partir de un espectrograma Mel.</p></div>
          <div><span className="icon-box" aria-hidden="true"><ListMusic size={20} /></span><ScrollTitle as="h3" text="Explora el resultado" /><p>Consulta el género más probable, la distribución y el tempo estimado.</p></div>
        </div>
      </section>
    </main>
    <footer className="shell footer" data-scroll-reveal="fade"><span><AudioLines size={17} /> MelodIA</span><span>Detector de géneros musicales</span></footer>
  </>;
}
