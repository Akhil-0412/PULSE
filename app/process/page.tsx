import type { Metadata } from 'next';
import { ConformalBand, LosoExplainer, PhaseChart, PipelineViz, Reveal } from '../components/viz';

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

      <ol className="relative space-y-16 border-l border-ink pl-7 sm:pl-12">
        {STEPS.map((s, i) => (
          <li key={s.title} className="relative">
            <span className="absolute -left-[2.45rem] top-1 flex h-7 w-7 items-center justify-center bg-ink font-mono text-xs text-paper sm:-left-[3.7rem]" aria-hidden="true">
              {i + 1}
            </span>
            <Reveal>
              <h2 className="font-display text-3xl leading-tight sm:text-4xl">{s.title}</h2>
              <p className="mt-3 max-w-[62ch] leading-relaxed text-ink-2">{s.body}</p>
              <div className="mt-6">
                {s.viz === 'pipeline' && <PipelineViz />}
                {s.viz === 'phases' && <div className="glass max-w-xl p-5"><PhaseChart /></div>}
                {s.viz === 'loso' && <div className="max-w-xl"><LosoExplainer /></div>}
                {s.viz === 'cp' && <ConformalBand className="max-w-xl" />}
              </div>
            </Reveal>
          </li>
        ))}
      </ol>
    </div>
  );
}
