import { useEffect, useRef, useState } from "react";
import { Volume2, VolumeX } from "lucide-react";
import labels from "../../ai/labels.json";
import { playGenrePreview, PREVIEW_SECONDS } from "./genreAudio";
import ScrollTitle from "./ScrollTitle";

const coverOrder = [
  "cumbia", "vallenato", "salsa", "bachata",
  "jazz", "rock", "electronica", "reggaeton",
  "hip_hop", "trap", "drill", "pop",
  "musica_clasica", "rnb", "merengue", "champeta",
  "porro", "bambuco", "currulao", "musica_popular_colombiana",
];
const genres = [...labels.classes].sort((a, b) => coverOrder.indexOf(a) - coverOrder.indexOf(b));
const offsets = [-2, -1, 0, 1, 2];
const bars = [11, 19, 34, 55, 28, 15, 41, 62, 31, 18, 10];

function coverStyle(genre) {
  const index = coverOrder.indexOf(genre);
  if (index < 0) return undefined;
  const columns = index < 16 ? 4 : 2;
  const cell = index < 16 ? index : index - 16;
  const position = 100 / (columns - 1);
  return {
    "--cover-image": `url("${import.meta.env.BASE_URL}genres/${columns === 4 ? "coleccion" : "colombia"}.jpg")`,
    "--cover-size": `${columns * 100}%`,
    "--cover-position": `${cell % columns * position}% ${Math.floor(cell / columns) * position}%`,
  };
}

export default function GenreCarousel({ genreName }) {
  const [index, setIndex] = useState(0);
  const [soundEnabled, setSoundEnabled] = useState(false);
  const [soundError, setSoundError] = useState(false);
  const audioContext = useRef(null);
  const genre = genres[index];

  useEffect(() => {
    const motion = matchMedia("(prefers-reduced-motion: reduce)");
    let timer;
    function sync() {
      clearInterval(timer);
      if (motion.matches) return;
      timer = setInterval(() => setIndex((current) => (current + 1) % genres.length), PREVIEW_SECONDS * 1000);
    }
    sync();
    motion.addEventListener("change", sync);
    return () => {
      clearInterval(timer);
      motion.removeEventListener("change", sync);
    };
  }, [soundEnabled]);

  useEffect(() => {
    if (soundEnabled) return playGenrePreview(audioContext.current, genre);
  }, [genre, soundEnabled]);

  useEffect(() => () => {
    if (audioContext.current) void audioContext.current.close();
  }, []);

  async function toggleSound() {
    if (soundEnabled) {
      setSoundEnabled(false);
      return;
    }
    try {
      audioContext.current ??= new AudioContext();
      await audioContext.current.resume();
      setSoundError(false);
      setSoundEnabled(true);
    } catch {
      setSoundError(true);
    }
  }

  return <div className="genre-showcase">
  <section className="genre-carousel" aria-labelledby="genre-title">
    <ScrollTitle id="genre-title" text="Explora los géneros" />
    <div className="genre-stage">
      <div className="genre-waves" aria-hidden="true">
        {["left", "right"].map((side) => <div key={side} className={`genre-wave wave-${side}`}>
          {bars.map((height, position) => <i key={position} style={{
            "--wave-height": `${height}px`,
            "--wave-delay": `${-(position * .13 + (side === "right" ? .47 : 0))}s`,
            "--wave-duration": `${.78 + position % 4 * .18}s`,
          }} />)}
        </div>)}
      </div>
      <div className="genre-track" aria-hidden="true">
        {offsets.map((offset) => {
          const cardGenre = genres[(index + offset + genres.length) % genres.length];
          return <div key={cardGenre} className="genre-slide" data-position={offset}>
            <div className="genre-cover" style={coverStyle(cardGenre)} />
            <span>{genreName(cardGenre)}</span>
          </div>;
        })}
      </div>
    </div>
    <div className="genre-caption">
      <strong>{genreName(genre)}</strong>
      <span>{index + 1} de {genres.length}</span>
    </div>
  </section>
    <button className="genre-sound" type="button" onClick={toggleSound}>
      {soundEnabled ? <VolumeX size={16} /> : <Volume2 size={16} />}
      {soundEnabled ? "Silenciar melodías" : "Activar sonido de los géneros"}
    </button>
    {soundError && <p className="genre-sound-error" role="status">El navegador no pudo iniciar el sonido.</p>}
  </div>;
}
