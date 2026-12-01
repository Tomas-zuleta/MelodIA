import { useRef, useState } from "react";
import { FastForward, Headphones, Pause, Play, Rewind } from "lucide-react";

function formatTime(seconds) {
  const minutes = Math.floor(seconds / 60);
  return `${minutes}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
}

export default function AudioPlayer({ url }) {
  const audio = useRef(null);
  const [playing, setPlaying] = useState(false);
  const [duration, setDuration] = useState(0);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState(false);

  function seek(seconds) {
    if (!duration) return;
    audio.current.currentTime = Math.max(0, Math.min(seconds, duration));
    setElapsed(audio.current.currentTime);
  }

  async function togglePlayback() {
    const track = audio.current;
    if (!track.paused) {
      track.pause();
      return;
    }
    setError(false);
    try {
      await track.play();
    } catch (failure) {
      if (failure.name !== "AbortError") setError(true);
    }
  }

  return <div className="audio-preview">
    <div className="preview-heading"><Headphones size={16} /><span>Vista previa</span></div>
    <div className={`preview-art${playing ? " is-playing" : ""}`} aria-hidden="true">
      <div className="preview-wave">
        {Array.from({ length: 7 }, (_, index) => <i key={index} />)}
      </div>
    </div>
    <audio ref={audio} preload="none" src={url || undefined}
      onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)}
      onTimeUpdate={(event) => setElapsed(event.currentTarget.currentTime)}
      onDurationChange={(event) => {
        const seconds = event.currentTarget.duration;
        setDuration(Number.isFinite(seconds) ? seconds : 0);
      }}
      onError={() => { setError(true); setPlaying(false); }}
    />
    <div className="preview-timeline">
      <span>{formatTime(elapsed)}</span>
      <input type="range" aria-label="Posición de reproducción" aria-valuetext={formatTime(elapsed)} min="0" max={duration || 1} step="0.1"
        value={elapsed} disabled={!duration || error} onChange={(event) => seek(Number(event.target.value))}
        style={{ "--progress": `${duration ? elapsed / duration * 100 : 0}%` }} />
      <span>{formatTime(duration)}</span>
    </div>
    <div className="preview-controls">
      <button type="button" aria-label="Retroceder 10 segundos" disabled={!duration || error} onClick={() => seek(elapsed - 10)}><Rewind size={18} /></button>
      <button type="button" className="preview-play" aria-label={playing ? "Pausar pista" : "Reproducir pista"} disabled={!url} onClick={togglePlayback}>
        {playing ? <Pause size={20} fill="currentColor" /> : <Play size={20} fill="currentColor" />}
      </button>
      <button type="button" aria-label="Avanzar 10 segundos" disabled={!duration || error} onClick={() => seek(elapsed + 10)}><FastForward size={18} /></button>
    </div>
    {error && <p className="preview-error" role="status">La vista previa del audio no está disponible.</p>}
  </div>;
}
