'use client';
import { motion, useReducedMotion } from 'framer-motion';

// Deterministic PPG-like trace (illustrative, not a recording)
const pts = Array.from({ length: 121 }, (_, i) => {
  const t = (i / 120) * 6 * Math.PI * 2;
  const y = Math.sin(t) + 0.45 * Math.sin(2 * t - 1.1);
  return { x: Math.round((i / 120) * 4800) / 10, y: Math.round((130 - y * 52) * 10) / 10 };
});
const d = pts.map((p, i) => `${i ? 'L' : 'M'}${p.x} ${p.y}`).join('');

export default function HeroTrace() {
  // Same markup either way (no hydration mismatch); reduced motion just skips to the end.
  const sweep = { duration: useReducedMotion() ? 0 : 3.6, ease: 'linear' as const, delay: 0.2 };
  return (
    <figure className="glass self-center p-3">
      <div className="ecg-grid relative overflow-hidden border border-rule bg-sheet">
        <svg viewBox="0 0 480 260" role="img" aria-label="Illustrative PPG waveform being drawn by a recorder pen across ECG-style grid paper" className="block w-full">
          <clipPath id="hero-sweep">
            <motion.rect y="0" height="260" initial={{ width: 0 }} animate={{ width: 480 }} transition={sweep} />
          </clipPath>
          <path d={d} fill="none" stroke="#15191b" strokeWidth="2" strokeLinejoin="round" clipPath="url(#hero-sweep)" />
          <motion.circle
            r="5" fill="#d62f26"
            initial={{ cx: pts[0].x, cy: pts[0].y }}
            animate={{ cx: pts.map((p) => p.x), cy: pts.map((p) => p.y) }}
            transition={sweep}
          />
        </svg>
      </div>
      <figcaption className="label-mono mt-2 flex justify-between">
        <span>PPG, 16 s window</span>
        <span>illustrative</span>
      </figcaption>
    </figure>
  );
}
