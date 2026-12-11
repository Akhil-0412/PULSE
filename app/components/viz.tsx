'use client';
import { useState, type ReactNode } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { clsx } from 'clsx';
import { PHASES } from './data';

/* ---------- Motion primitives ---------- */

const EASE = [0.2, 0.7, 0.2, 1] as const;

export function Reveal({ children, delay = 0, className }: { children: ReactNode; delay?: number; className?: string }) {
  const reduce = useReducedMotion();
  return (
    <motion.div
      className={className}
      initial={reduce ? false : { opacity: 0, y: 14 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: '-60px' }}
      transition={{ duration: 0.6, delay, ease: EASE }}
    >
      {children}
    </motion.div>
  );
}

/* ---------- Deterministic signal helpers (SSR-safe, no Math.random) ---------- */

const r1 = (n: number) => Math.round(n * 10) / 10;

function ppgPath(w: number, h: number, beats: number) {
  const pts: string[] = [];
  const n = 160;
  for (let i = 0; i <= n; i++) {
    const t = (i / n) * beats * Math.PI * 2;
    const y = Math.sin(t) + 0.45 * Math.sin(2 * t - 1.1) + 0.06 * Math.sin(13 * t);
    pts.push(`${i ? 'L' : 'M'}${r1((i / n) * w)} ${r1(h / 2 - y * h * 0.27)}`);
  }
  return pts.join('');
}

/* ---------- Pipeline: signal -> spectrogram -> model -> prediction ---------- */

function Stage({ title, caption, children, last }: { title: string; caption: string; children: ReactNode; last?: boolean }) {
  return (
    <li className="relative">
      <div className="glass flex h-full flex-col p-3">
        <div className="ecg-grid mb-3 aspect-[5/3] overflow-hidden border border-rule bg-sheet">{children}</div>
        <h3 className="font-mono text-[0.8rem] font-medium">{title}</h3>
        <p className="mt-1 text-[0.82rem] leading-snug text-graphite">{caption}</p>
      </div>
      {!last && (
        <span
          aria-hidden="true"
          className="absolute -bottom-3 left-1/2 z-10 -translate-x-1/2 text-signal md:-right-3 md:bottom-auto md:left-auto md:top-1/3 md:translate-x-0"
        >
          <svg width="22" height="22" viewBox="0 0 22 22" className="rotate-90 md:rotate-0">
            <path d="M3 11h14m-5-5 5 5-5 5" fill="none" stroke="currentColor" strokeWidth="1.8" />
          </svg>
        </span>
      )}
    </li>
  );
}

const SPEC_COLS = 26;
const SPEC_ROWS = 14;
const specCells = Array.from({ length: SPEC_COLS * SPEC_ROWS }, (_, k) => {
  const c = Math.floor(k / SPEC_ROWS);
  const r = k % SPEC_ROWS;
  const ridge = 9 - 2 * Math.sin(c / 5) - c * 0.05; // heart-rate ridge (row index from top)
  const v = Math.exp(-((r - ridge) ** 2) / 1.2) + 0.45 * Math.exp(-((r - (ridge - 4.5)) ** 2) / 1.5) + 0.08;
  return { c, r, v: Math.min(1, v) };
});

export function PipelineViz() {
  const reduce = useReducedMotion();
  const wave = ppgPath(200, 120, 5);
  return (
    <ol className="grid gap-6 md:grid-cols-4 md:gap-5" aria-label="PULSE pipeline from PPG signal to prediction">
      <Stage title="PPG window" caption="16 s at 100 Hz, 1600 samples, 75% overlap between windows.">
        <svg viewBox="0 0 200 120" role="img" aria-label="Illustrative PPG waveform with a moving scan line" className="h-full w-full">
          <motion.path
            d={wave}
            fill="none"
            stroke="#15191b"
            strokeWidth="1.6"
            pathLength={1}
            initial={reduce ? false : { pathLength: 0 }}
            whileInView={{ pathLength: 1 }}
            viewport={{ once: true }}
            transition={{ duration: 2.2, ease: 'easeInOut' }}
          />
          {!reduce && (
            <motion.rect
              y="0" width="1.5" height="120" fill="#d62f26"
              initial={{ x: 0 }}
              animate={{ x: 198 }}
              transition={{ duration: 4.5, repeat: Infinity, ease: 'linear' }}
            />
          )}
        </svg>
      </Stage>
      <Stage title="STFT spectrogram" caption="Heart rate appears as a bright ridge in time-frequency space.">
        <svg viewBox="0 0 200 120" role="img" aria-label="Illustrative spectrogram with a curving bright ridge" className="h-full w-full">
          {specCells.map((p, i) => (
            <motion.rect
              key={i}
              x={r1(p.c * (200 / SPEC_COLS))} y={r1(p.r * (120 / SPEC_ROWS))}
              width={r1(200 / SPEC_COLS + 0.3)} height={r1(120 / SPEC_ROWS + 0.3)}
              fill={p.v > 0.55 ? '#d62f26' : '#15191b'}
              fillOpacity={p.v > 0.55 ? 0.35 + p.v * 0.65 : p.v * 0.55}
              initial={reduce ? false : { opacity: 0 }}
              whileInView={{ opacity: 1 }}
              viewport={{ once: true }}
              transition={{ delay: 0.6 + p.c * 0.04, duration: 0.3 }}
            />
          ))}
        </svg>
      </Stage>
      <Stage title="CNN-BiLSTM-Attention" caption="AttentionCNNLSTM, about 1.5M parameters.">
        <svg viewBox="0 0 200 120" role="img" aria-label="Model blocks: convolution, BiLSTM, attention, regression head" className="h-full w-full">
          {[['Conv', 8], ['BiLSTM', 56], ['Attn', 104], ['Head', 152]].map(([t, x], i) => (
            <g key={t as string}>
              <motion.rect
                x={x as number} y="38" width="40" height="44" fill={i === 2 ? '#d62f26' : '#f5f6f2'} stroke="#15191b" strokeWidth="1.2"
                initial={reduce ? false : { opacity: 0, y: 46 }}
                whileInView={{ opacity: 1, y: 38 }}
                viewport={{ once: true }}
                transition={{ delay: 0.15 * i, duration: 0.5, ease: EASE }}
              />
              <text x={(x as number) + 20} y="64" textAnchor="middle" fontSize="8.5" fontFamily="var(--font-mono)" fill={i === 2 ? '#fff' : '#15191b'}>{t}</text>
            </g>
          ))}
          {[48, 96, 144].map((x) => <path key={x} d={`M${x} 60h8`} stroke="#15191b" strokeWidth="1.2" />)}
        </svg>
      </Stage>
      <Stage last title="Prediction" caption="Heart rate in BPM with a conformal interval (illustrative).">
        <svg viewBox="0 0 200 120" role="img" aria-label="Illustrative heart-rate trace inside an uncertainty band" className="h-full w-full">
          <path d="M0 52 C40 38 70 70 100 58 S160 44 200 56 L200 82 C160 70 130 92 100 84 S40 96 0 78Z" fill="#d62f26" fillOpacity="0.16" />
          <motion.path
            d="M0 65 C40 54 70 80 100 71 S160 57 200 69"
            fill="none" stroke="#d62f26" strokeWidth="2" pathLength={1}
            initial={reduce ? false : { pathLength: 0 }}
            whileInView={{ pathLength: 1 }}
            viewport={{ once: true }}
            transition={{ delay: 1.2, duration: 1.4, ease: 'easeInOut' }}
          />
        </svg>
      </Stage>
    </ol>
  );
}

/* ---------- Conformal band illustration ---------- */

export function ConformalBand({ className }: { className?: string }) {
  const reduce = useReducedMotion();
  const xs = Array.from({ length: 41 }, (_, i) => i);
  const centre = (i: number) => 150 - 30 * Math.sin(i / 6) - i * 0.9 + 8 * Math.sin(i / 2.3);
  const line = xs.map((i) => `${i ? 'L' : 'M'}${i * 12} ${r1(centre(i))}`).join('');
  const upper = xs.map((i) => `${i ? 'L' : 'M'}${i * 12} ${r1(centre(i) - 24)}`).join('');
  const lower = xs.slice().reverse().map((i) => `L${i * 12} ${r1(centre(i) + 24)}`).join('');
  const truth = xs.map((i) => `${i ? 'L' : 'M'}${i * 12} ${r1(centre(i) + 9 * Math.sin(i * 1.7) * Math.cos(i / 3))}`).join('');
  return (
    <figure className={className}>
      <div className="panel-dark ecg-grid-dark">
        <svg viewBox="0 0 480 280" role="img" aria-label="Illustrative heart-rate prediction line with a shaded 90 percent conformal prediction band and a ground-truth line" className="block w-full">
          <path d={`${upper}${lower}Z`} fill="#d62f26" fillOpacity="0.22" />
          <path d={upper} fill="none" stroke="#d62f26" strokeOpacity="0.55" strokeWidth="0.8" />
          <path d={`M${xs[40] * 12} ${r1(centre(40) + 24)}${xs.slice().reverse().map((i) => `L${i * 12} ${r1(centre(i) + 24)}`).join('')}`} fill="none" stroke="#d62f26" strokeOpacity="0.55" strokeWidth="0.8" />
          <path d={truth} fill="none" stroke="#e9ece6" strokeOpacity="0.8" strokeWidth="1" strokeDasharray="4 4" />
          <motion.path
            d={line} fill="none" stroke="#ff5a4d" strokeWidth="2.2" pathLength={1}
            initial={reduce ? false : { pathLength: 0 }}
            whileInView={{ pathLength: 1 }}
            viewport={{ once: true }}
            transition={{ duration: 2, ease: 'easeInOut' }}
          />
          <text x="10" y="270" fontSize="10" fontFamily="var(--font-mono)" fill="#9aa4a8">time (s)</text>
          <text x="470" y="270" fontSize="10" fontFamily="var(--font-mono)" textAnchor="end" fill="#9aa4a8">illustrative data</text>
        </svg>
      </div>
      <figcaption className="label-mono mt-2 flex flex-wrap gap-x-5 gap-y-1">
        <span><span className="mr-1.5 inline-block h-0.5 w-4 bg-[#ff5a4d] align-middle" />Prediction</span>
        <span><span className="mr-1.5 inline-block h-2.5 w-4 bg-signal/30 align-middle" />90% target interval</span>
        <span><span className="mr-1.5 inline-block w-4 border-t border-dashed border-ink align-middle" />Ground truth</span>
      </figcaption>
    </figure>
  );
}

/* ---------- Phase 1-3 MAE comparison (README table) ---------- */

export function PhaseChart() {
  const reduce = useReducedMotion();
  return (
    <div role="group" aria-label="Mean absolute error in BPM by phase, lower is better">
      <ul className="space-y-5">
        {PHASES.map((p, i) => {
          const best = p.phase === 3;
          return (
            <li key={p.phase}>
              <div className="mb-1.5 flex items-baseline justify-between gap-3">
                <span className="text-sm">
                  <span className="label-mono mr-2">Phase {p.phase}</span>
                  <span className={clsx(best && 'font-semibold')}>{p.name}</span>
                </span>
                <span className={clsx('font-mono text-sm', best ? 'text-signal-deep font-medium' : 'text-graphite')}>
                  {p.mae.toFixed(2)} BPM
                </span>
              </div>
              <div className="h-3 bg-paper-2">
                <motion.div
                  className={clsx('h-full origin-left', best ? 'bg-signal' : 'bg-ink/80')}
                  style={{ width: `${(p.mae / 11.11) * 100}%` }}
                  initial={reduce ? false : { scaleX: 0 }}
                  whileInView={{ scaleX: 1 }}
                  viewport={{ once: true }}
                  transition={{ duration: 0.9, delay: 0.1 + i * 0.15, ease: EASE }}
                />
              </div>
              <p className="label-mono mt-1">{p.arch}, {p.params} parameters, {p.delta}{p.phase > 1 ? ' than baseline' : ''}</p>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

/* ---------- LOSO explainer ---------- */

export function LosoExplainer() {
  const [held, setHeld] = useState(5);
  return (
    <div className="glass p-4 sm:p-5">
      <p className="label-mono mb-3" id="loso-label">Select a subject to hold out. Every other subject trains the model.</p>
      <div role="group" aria-labelledby="loso-label" className="grid grid-cols-11 gap-1.5">
        {Array.from({ length: 22 }, (_, i) => i + 1).map((n) => (
          <button
            key={n}
            type="button"
            aria-pressed={held === n}
            aria-label={`Hold out subject ${n}`}
            onClick={() => setHeld(n)}
            className={clsx(
              'aspect-square font-mono text-[0.7rem] transition-all duration-200 sm:text-xs',
              held === n ? 'scale-110 bg-signal text-white' : 'border border-rule bg-sheet text-graphite hover:border-ink hover:text-ink'
            )}
          >
            {n}
          </button>
        ))}
      </div>
      <div className="mt-4 grid gap-3 text-sm sm:grid-cols-2" aria-live="polite">
        <p><span className="label-mono mr-2">Train</span>21 subjects, including the noisy ones</p>
        <p><span className="label-mono mr-2">Test</span>subject S{held}, never seen in training</p>
      </div>
      <p className="mt-3 text-sm text-graphite">Repeated 22 times so every subject is the test subject once. No subject is excluded.</p>
    </div>
  );
}

/* ---------- Small shared bits ---------- */

export function SectionHead({ id, title, kicker }: { id?: string; title: string; kicker?: string }) {
  return (
    <div className="mb-8 max-w-2xl">
      {kicker && <p className="label-mono mb-2">{kicker}</p>}
      <h2 id={id} className="font-display text-4xl leading-[1.05] sm:text-5xl">{title}</h2>
    </div>
  );
}

export function Stat({ value, unit, label }: { value: string; unit?: string; label: string }) {
  return (
    <div className="border-t border-ink pt-3">
      <p className="font-display text-6xl leading-none">{value}<span className="ml-1 font-mono text-sm text-graphite">{unit}</span></p>
      <p className="mt-2 max-w-[22ch] text-sm text-graphite">{label}</p>
    </div>
  );
}
