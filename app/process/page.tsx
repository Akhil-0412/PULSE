import type { Metadata } from 'next';
import Link from 'next/link';
import { ConformalBand, LosoExplainer, PhaseChart, PipelineViz, ScrollRail } from '../components/viz';

export const metadata: Metadata = { title: 'Method - PULSE' };

const STEPS = [
  {
    title: 'Start from the PhysioNet PTT-PPG dataset',
    body: '22 healthy subjects performing sit, walk and run activities. Each record has 4-channel PPG, 3-axis accelerometry and an ECG-derived heart rate as ground truth.',
  },
  {
    title: 'Cut the recording into 16 s windows',
    body: 'Windows are 16 seconds at 100 Hz, 1600 samples each. A 4 s step gives 75% overlap. Low-quality windows are kept, not filtered out.',
  },
  {
    title: 'Convert each window to an STFT spectrogram',
    body: 'A short-time Fourier transform produces a log-magnitude, normalised 2-D image. Heart rate becomes a clear spectral peak, which is easier for convolutional filters to find than a raw 1-D trace.',
    viz: 'pipeline',
  },
  {
    title: 'Augment the training set by 15% with a DCGAN',
    body: 'A deep convolutional GAN trained on the real windows generates synthetic PPG, covering motion-artifact morphologies that are under-represented in only 22 subjects.',
  },
  {
    title: 'Train the model in three phases',
    body: 'We started with a Transformer (TransPPG), moved to ResNet-1D as the phase-2 baseline, and settled on AttentionCNNLSTM: a CNN feature extractor, a bidirectional LSTM and temporal attention.',
    viz: 'phases',
  },
  {
    title: 'Validate with Leave-One-Subject-Out',
    body: 'Each of the 22 subjects is held out once while the model trains on the other 21. Noisy subjects are included, so the reported error is not inflated by a clean-only subset.',
    viz: 'loso',
  },
  {
    title: 'Calibrate intervals with split conformal prediction',
    body: 'With alpha = 0.1, a held-out calibration set sets the interval width so intervals target 90% coverage. Each output is an estimate in BPM plus a lower and upper bound.',
    viz: 'cp',
  },
];

export default function ProcessPage() {
  return (
    <div className="mx-auto max-w-6xl px-5 pt-14">
      <header className="mb-14 max-w-2xl">
        <p className="label-mono mb-3">Method</p>
        <h1 className="font-display text-5xl leading-[1.02] sm:text-6xl">How PULSE gets from signal to interval</h1>
        <p className="mt-5 text-lg leading-relaxed text-ink-2">
          Seven steps, from raw PhysioNet recordings to a calibrated heart-rate estimate.
        </p>
      </header>

      <div className="relative">
        <ScrollRail />
        <ol className="space-y-20 pl-7 sm:pl-12">
          {STEPS.map((s, i) => {
            const side = s.viz === 'phases' || s.viz === 'loso' || s.viz === 'cp';
            return (
              <li key={s.title} className={`relative ${side ? 'grid gap-6 lg:grid-cols-2 lg:gap-12' : ''}`}>
                <span className="absolute left-[-41.5px] top-1 flex h-7 w-7 items-center justify-center bg-ink font-mono text-xs text-paper sm:left-[-61.5px]" aria-hidden="true">
                  {i + 1}
                </span>
                <div className="min-w-0">
                  <h2 className="font-display text-3xl leading-tight sm:text-4xl">{s.title}</h2>
                  <p className="mt-3 max-w-[62ch] leading-relaxed text-ink-2">{s.body}</p>
                </div>
                {s.viz === 'pipeline' && <div className="mt-8"><PipelineViz /></div>}
                {side && (
                  <div className="min-w-0">
                    {s.viz === 'phases' && <div className="glass p-5"><PhaseChart /></div>}
                    {s.viz === 'loso' && <LosoExplainer />}
                    {s.viz === 'cp' && <ConformalBand />}
                  </div>
                )}
              </li>
            );
          })}
        </ol>
      </div>

      <div className="mt-20 flex flex-wrap items-center justify-between gap-5 border-t border-ink pt-8">
        <p className="font-display text-3xl leading-tight">Next: the results, subject by subject.</p>
        <Link href="/dashboard" className="btn btn-ink">Open the results dashboard</Link>
      </div>
    </div>
  );
}
