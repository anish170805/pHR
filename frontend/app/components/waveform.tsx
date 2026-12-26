"use client";

import { useEffect, useRef } from "react";

const BARS = 40;

/** Bars driven by the real audio level of the given track. */
export function Waveform({ track }: { track: MediaStreamTrack | null }) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!track) return;
    const bars = Array.from(ref.current?.children ?? []) as HTMLElement[];
    const context = new AudioContext();
    const analyser = context.createAnalyser();
    analyser.fftSize = 128;
    analyser.smoothingTimeConstant = 0.75;
    context.createMediaStreamSource(new MediaStream([track])).connect(analyser);
    void context.resume();
    const levels = new Uint8Array(analyser.frequencyBinCount);
    let frame = 0;
    const draw = () => {
      analyser.getByteFrequencyData(levels);
      bars.forEach((bar, i) => {
        // Mirrored from the centre so low (voice) frequencies sit in the middle.
        const level = levels[Math.floor(Math.abs(i - (BARS - 1) / 2)) + 1] / 255;
        bar.style.transform = `scaleY(${Math.max(0.06, level)})`;
      });
      frame = requestAnimationFrame(draw);
    };
    draw();
    return () => {
      cancelAnimationFrame(frame);
      bars.forEach((bar) => { bar.style.transform = ""; });
      void context.close();
    };
  }, [track]);

  return (
    <div ref={ref} className="waveform" aria-hidden="true">
      {Array.from({ length: BARS }, (_, i) => <i key={i} />)}
    </div>
  );
}
