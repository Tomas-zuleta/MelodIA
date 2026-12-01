import { useLayoutEffect, useRef } from "react";

export function typedText(text, offset = 0) {
  return Array.from(text, (character, index) => character === " " ? " " : (
    <span className="typed-character" key={index} style={{ "--character-index": offset + index }}>{character}</span>
  ));
}

export default function ScrollTitle({ as: Heading = "h2", id, text, icon }) {
  const ref = useRef(null);

  useLayoutEffect(() => {
    if (typeof IntersectionObserver !== "function") return;
    const heading = ref.current;
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.intersectionRatio < 0.5) return;
      heading.classList.replace("awaiting-type", "is-typing");
      observer.disconnect();
    }, { threshold: 0.5 });
    heading.classList.add("awaiting-type");
    observer.observe(heading);
    return () => observer.disconnect();
  }, []);

  return <Heading id={id} className="scroll-title" ref={ref} aria-label={text}>
    {icon}
    <span className="scroll-title-text" aria-hidden="true">{typedText(text)}</span>
  </Heading>;
}
