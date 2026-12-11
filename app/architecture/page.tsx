import type { Metadata } from 'next';
import Link from 'next/link';
import { PhaseChart, Reveal } from '../components/viz';
import { PHASES } from '../components/data';

export const metadata: Metadata = { title: 'Architecture - PULSE' };

const LAYERS = [
  { name: 'Input', spec: '4 channels x 1600 samples', note: '16 s at 100 Hz: PPG plus accelerometry' },
  { name: 'CNN feature extraction', spec: 'Conv1d 4 to 64 to 128 to 256', note: 'BatchNorm, ReLU and MaxPool after each block' },
  { name: 'BiLSTM temporal encoder', spec: 'LSTM 256 to 128, bidirectional, 2 layers', note: 'Gradient clipping at 1.0' },
  { name: 'Temporal attention', spec: 'Linear 256 to 64, Tanh, softmax weighted sum', note: 'Learns which time steps matter most for heart rate', accent: true },
  { name: 'Regression head', spec: 'Dense 256 to 64 to 1, with dropout', note: 'Outputs heart rate in BPM' },
  { name: 'Conformal prediction', spec: 'Split conformal, alpha = 0.1', note: '90% target coverage around the estimate' },
];

const TRAINING = [
  ['Optimiser', 'AdamW, lr 1e-4, weight decay 1e-2'],
  ['Scheduler', 'Cosine annealing over 50 epochs'],
  ['Precision', 'Automatic mixed precision with GradScaler'],
  ['Validation', 'Leave-One-Subject-Out across all 22 subjects'],
  ['Uncertainty', 'Split conformal prediction, alpha = 0.1'],
];

export default function ArchitecturePage() {
  return (
    <div className="mx-auto max-w-6xl px-5 pt-14">
      <header className="mb-14 max-w-2xl">
        <p className="label-mono mb-3">Model deep dive</p>
        <h1 className="font-display text-5xl leading-[1.02] sm:text-6xl">AttentionCNNLSTM</h1>
        <p className="mt-5 text-lg leading-relaxed text-ink-2">
          A CNN-BiLSTM-Attention hybrid with about 1.5M parameters. Convolutions find local rhythm,
          the BiLSTM follows it through time, and attention weights the moments that carry the heart rate.
        </p>
      </header>

      <div className="grid gap-12 lg:grid-cols-[1.2fr_1fr]">
        <section aria-labelledby="stack-title">
          <h2 id="stack-title" className="sr-only">Layer stack</h2>
          <ol className="space-y-0">
            {LAYERS.map((l, i) => (
              <li key={l.name}>
                <Reveal delay={i * 0.05}>
                  <div className={l.accent ? 'border border-signal bg-signal/10 p-4' : 'glass p-4'}>
                    <div className="flex flex-wrap items-baseline justify-between gap-x-4">
                      <h3 className="font-semibold">{l.name}</h3>
                      <p className="font-mono text-[0.78rem] text-graphite">{l.spec}</p>
                    </div>
                    <p className="mt-1 text-sm text-ink-2">{l.note}</p>
                  </div>
                </Reveal>
                {i < LAYERS.length - 1 && (
                  <div aria-hidden="true" className="mx-auto h-5 w-px bg-ink" />
                )}
              </li>
            ))}
          </ol>
        </section>

        <div className="space-y-10">
          <section aria-labelledby="train-title">
            <h2 id="train-title" className="mb-4 font-display text-3xl">Training</h2>
            <dl className="border-t border-ink">
              {TRAINING.map(([k, v]) => (
                <div key={k} className="grid grid-cols-[6.5rem_1fr] gap-3 border-b border-rule py-2.5 text-sm">
                  <dt className="label-mono pt-0.5">{k}</dt>
                  <dd>{v}</dd>
                </div>
              ))}
            </dl>
          </section>

          <section aria-labelledby="evo-title">
            <h2 id="evo-title" className="mb-4 font-display text-3xl">Architecture evolution</h2>
            <div className="glass p-5"><PhaseChart /></div>
          </section>
        </div>
      </div>

      <section aria-labelledby="table-title" className="mt-20">
        <h2 id="table-title" className="mb-4 font-display text-3xl">Phase comparison</h2>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[560px] border-t border-ink text-left text-sm">
            <caption className="sr-only">Mean absolute error and parameters by phase</caption>
            <thead>
              <tr className="label-mono border-b border-rule">
                <th scope="col" className="py-2 font-normal">Phase</th>
                <th scope="col" className="py-2 font-normal">Model</th>
                <th scope="col" className="py-2 font-normal">Architecture</th>
                <th scope="col" className="py-2 text-right font-normal">MAE (BPM)</th>
                <th scope="col" className="py-2 text-right font-normal">vs baseline</th>
                <th scope="col" className="py-2 text-right font-normal">Parameters</th>
              </tr>
            </thead>
            <tbody>
              {PHASES.map((p) => (
                <tr key={p.phase} className={`border-b border-rule ${p.phase === 3 ? 'font-semibold text-signal-deep' : ''}`}>
                  <td className="py-3 font-mono">{p.phase}</td>
                  <td className="py-3">{p.name}</td>
                  <td className="py-3">{p.arch}</td>
                  <td className="py-3 text-right font-mono">{p.mae.toFixed(2)}</td>
                  <td className="py-3 text-right">{p.delta}</td>
                  <td className="py-3 text-right font-mono">{p.params}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Link href="/dashboard" className="mt-8 inline-block bg-ink px-5 py-3 text-sm text-paper transition-colors hover:bg-signal">
          See per-subject results
        </Link>
      </section>
    </div>
  );
}
