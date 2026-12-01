import { useEffect, useRef } from "react";

export default function WaveArtwork() {
  const ref = useRef(null);

  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const motion = matchMedia("(prefers-reduced-motion: reduce)");
    let frame;
    let width;
    let height;

    function draw(time) {
      const phase = motion.matches ? 0 : time / 3600;
      ctx.clearRect(0, 0, width, height);
      ctx.save();
      ctx.translate(width * 0.51, height * 0.48);
      const scale = Math.min(width / 510, height / 360);
      ctx.scale(scale, scale);
      const gradient = ctx.createLinearGradient(-240, 85, 225, -110);
      gradient.addColorStop(0, "rgba(166,73,242,0)");
      gradient.addColorStop(0.26, "rgba(175,79,249,.75)");
      gradient.addColorStop(0.50, "rgba(218,143,255,.88)");
      gradient.addColorStop(0.74, "rgba(139,87,255,.83)");
      gradient.addColorStop(1, "rgba(130,83,251,0)");
      ctx.strokeStyle = gradient;
      ctx.lineWidth = 0.8;

      for (let strand = 0; strand < 46; strand++) {
        const layer = strand / 45;
        ctx.beginPath();
        for (let point = 0; point <= 160; point++) {
          const u = point / 160;
          const x = (u - 0.5) * 520;
          const envelope = Math.sin(Math.PI * u) ** 1.24;
          const wave = Math.sin(u * 10.2 + layer * 2.7 + phase) * 69
            + Math.sin(u * 18 - layer * 4 + phase * 0.75) * 28;
          const y = -x * 0.18 + envelope * (wave + (layer - 0.5) * 169);
          if (point === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }
      ctx.restore();
      if (!motion.matches) frame = requestAnimationFrame(draw);
    }

    function resize() {
      cancelAnimationFrame(frame);
      ({ width, height } = canvas.getBoundingClientRect());
      const density = Math.min(devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * density);
      canvas.height = Math.round(height * density);
      ctx.setTransform(density, 0, 0, density, 0, 0);
      draw(performance.now());
    }

    const observer = new ResizeObserver(resize);
    observer.observe(canvas);
    motion.addEventListener("change", resize);
    return () => {
      observer.disconnect();
      motion.removeEventListener("change", resize);
      cancelAnimationFrame(frame);
    };
  }, []);

  return <div className="artwork" aria-hidden="true">
    <div className="art-grid" />
    <div className="orbit orbit-outer" /><div className="orbit orbit-inner" />
    <div className="signal-orb"><div className="signal-orb-core" /></div>
    <canvas ref={ref} />
    <span className="art-cross cross-one">+</span><span className="art-cross cross-two">+</span>
    <span className="art-cross cross-three">+</span>
    <span className="art-coordinate coordinate-top">22.05 kHz</span>
    <span className="art-coordinate coordinate-bottom">SEÑAL DE AUDIO</span>
  </div>;
}
