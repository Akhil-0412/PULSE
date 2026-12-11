'use client';
import { motion, useReducedMotion } from 'framer-motion';

// Deterministic PPG-like trace
const pts = Array.from({ length: 121 }, (_, i) => {
  const t = (i / 120) * 6 * Math.PI * 2;
  const y = Math.sin(t) + 0.45 * Math.sin(2 * t - 1.1);
  return `${i ? 'L' : 'M'}${Math.round((i / 120) * 4800) / 10} ${Math.round((130 - y * 52) * 10) / 10}`;
}).join('');

export default function HeroTrace() {
  const reduce = useReducedMotion();
  return (
    <figure className="glass self-center p-3">
      <div className="ecg-grid relative overflow-hidden border border-rule bg-sheet">
        <svg viewBox="0 0 480 260" role="img" aria-label="Illustrative PPG waveform being traced across ECG-style grid paper" className="block w-full">
          <motion.path
            d={pts} fill="none" stroke="#15191b" strokeWidth="2" strokeLinejoin="round" pathLength={1}
            initial={reduce ? false : { pathLength: 0 }}
            animate={{ pathLength: 1 }}
            transition={{ duration: 3, ease: 'easeInOut' }}
          />
          {!reduce && (
            <motion.circle r="4.5" fill="#d62f26" initial={{ cx: 0, cy: 130 }} animate={{ cx: 480 }} transition={{ duration: 3, ease: 'easeInOut' }}>
            </motion.circle>
          )}
        </svg>
      </div>
      <figcaption className="label-mono mt-2 flex justify-between">
        <span><span className="live-dot mr-1.5 inline-block h-1.5 w-1.5 rounded-full bg-signal align-middle" />PPG, 16 s window</span>
        <span>illustrative</span>
      </figcaption>
    </figure>
  );
}
