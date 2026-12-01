// BPM, lead voice, note offsets from middle C, and sixteenth-note drum hits.
const previews = {
  cumbia: [98, "triangle", [0, 3, 7, 10, 7, 5, 3, 2], [0, 3, 6, 8, 11, 14]],
  vallenato: [112, "sawtooth", [0, 4, 7, 12, 11, 7, 4, 2], [0, 2, 4, 7, 8, 10, 12, 15]],
  salsa: [106, "triangle", [7, 10, 12, 15, 14, 10, 7, 3], [0, 3, 6, 10, 12]],
  bachata: [124, "triangle", [0, 7, 12, 15, 14, 10, 7, 3], [0, 4, 8, 12, 14, 15]],
  jazz: [116, "sine", [0, 4, 7, 11, 14, 13, 10, 7], [0, 4, 7, 8, 12, 15]],
  rock: [126, "sawtooth", [-12, -9, -7, -5, -7, -9, -12, -5], [0, 4, 6, 8, 12, 14]],
  electronica: [128, "square", [0, 12, 3, 15, 7, 19, 10, 22], [0, 4, 8, 12]],
  reggaeton: [94, "square", [0, 3, 7, 3, 0, -2, 3, 5], [0, 3, 6, 8, 11, 14]],
  hip_hop: [88, "sine", [0, 3, 7, 6, 3, 0, -2, -5], [0, 4, 7, 10, 12]],
  trap: [145, "sine", [12, 15, 10, 7, 12, 15, 7, 3], [0, 5, 8, 11, 14]],
  drill: [141, "triangle", [0, 1, 7, 6, 1, -2, 0, -5], [0, 3, 7, 10, 12, 15]],
  pop: [110, "triangle", [0, 4, 7, 9, 12, 9, 7, 4], [0, 4, 8, 12]],
  musica_clasica: [84, "triangle", [0, 4, 7, 12, 11, 7, 5, 2], []],
  rnb: [76, "sine", [0, 3, 7, 10, 14, 10, 7, 5], [0, 4, 9, 12, 15]],
  merengue: [154, "sawtooth", [0, 7, 4, 9, 7, 12, 11, 7], [0, 2, 4, 6, 8, 10, 12, 14]],
  champeta: [112, "triangle", [0, 7, 9, 7, 4, 7, 11, 12], [0, 3, 7, 8, 11, 15]],
  porro: [108, "sawtooth", [0, 4, 7, 9, 12, 10, 7, 4], [0, 4, 6, 8, 12, 14]],
  bambuco: [119, "triangle", [0, 4, 7, 12, 7, 4], [0, 3, 6, 9, 12, 15]],
  currulao: [120, "sine", [0, 2, 5, 7, 9, 7], [0, 3, 5, 8, 11, 14]],
  musica_popular_colombiana: [104, "sawtooth", [0, 4, 7, 12, 9, 7, 4, 2], [0, 4, 8, 12]],
};

export const PREVIEW_SECONDS = 5;

function note(context, output, voice, frequency, start, length, level, endFrequency = frequency) {
  const tone = context.createOscillator();
  const envelope = context.createGain();
  tone.type = voice;
  tone.frequency.setValueAtTime(frequency, start);
  tone.frequency.exponentialRampToValueAtTime(endFrequency, start + length);
  envelope.gain.setValueAtTime(0.001, start);
  envelope.gain.exponentialRampToValueAtTime(level, start + 0.012);
  envelope.gain.exponentialRampToValueAtTime(0.001, start + length);
  tone.connect(envelope).connect(output);
  tone.onended = () => { tone.disconnect(); envelope.disconnect(); };
  tone.start(start);
  tone.stop(start + length);
  return tone;
}

export function playGenrePreview(context, genre) {
  const preview = previews[genre];
  if (!preview) return () => {};
  const [bpm, voice, melody, drums] = preview;
  const start = context.currentTime;
  const beat = 60 / bpm;
  const output = context.createGain();
  output.gain.setValueAtTime(0.6, start);
  output.gain.setValueAtTime(0.6, start + PREVIEW_SECONDS - 0.18);
  output.gain.linearRampToValueAtTime(0, start + PREVIEW_SECONDS);
  output.connect(context.destination);
  const tones = [];
  const add = (type, hz, at, duration, level, endHz) => {
    const remaining = PREVIEW_SECONDS - at;
    if (remaining > 0.03) tones.push(note(context, output, type, hz, start + at, Math.min(duration, remaining), level, endHz));
  };
  for (let step = 0; step * beat / 4 < PREVIEW_SECONDS; step++) {
    const at = step * beat / 4;
    if (step % 2 === 0) {
      const pitch = melody[(step / 2) % melody.length];
      add(voice, 261.63 * 2 ** (pitch / 12), at, beat * 0.52, voice === "sawtooth" || voice === "square" ? 0.052 : 0.1);
    }
    if (step % 8 === 0) {
      const root = step % 16 === 0 ? 65.41 : 98;
      add("triangle", root, at, beat * 1.4, 0.12);
    }
    if (drums.includes(step % 16)) add("sine", step % 8 === 0 ? 120 : 255, at, 0.095, 0.14, 49);
    if (drums.length && (step % 2 === 1 || genre === "trap")) add("square", 430, at, 0.033, 0.017, 205);
  }
  return () => {
    output.disconnect();
    for (const tone of tones) tone.stop();
  };
}
