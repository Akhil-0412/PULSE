import Link from 'next/link';
import { ConformalBand, PhaseChart, PipelineViz, SectionHead, Stat } from './components/viz';
import HeroTrace from './components/HeroTrace';
import SubjectSheet from './components/SubjectSheet';

export default function Home() {
  return (
    <>
      <section aria-labelledby="hero-title" className="ecg-grid relative border-b border-rule">
        <div className="mx-auto grid max-w-6xl gap-10 px-5 pb-14 pt-14 lg:grid-cols-[1.15fr_1fr] lg:pt-20">
          <div>
            <p className="label-mono mb-4">PPG-based Uncertainty-aware Learning for Signal Estimation</p>
            <h1 id="hero-title" className="font-display text-[2.9rem] leading-[0.98] sm:text-7xl">
              Heart rate from a wrist signal, with a stated margin of error.
            </h1>
            <p className="mt-6 max-w-[52ch] text-lg leading-relaxed text-ink-2">
              PULSE turns noisy photoplethysmography into spectrograms, reads them with a CNN-BiLSTM-Attention
              model, and wraps every estimate in a conformal prediction interval. It is validated on all 22
              subjects, motion-corrupted ones included.
            </p>
            <div className="mt-8 flex flex-wrap gap-3">
              <Link href="/dashboard" className="btn btn-ink">
                Open the results dashboard
              </Link>
              <Link href="/process" className="btn btn-line">
                Read the method
              </Link>
            </div>
          </div>
          <HeroTrace />
        </div>
      </section>

      <div className="mx-auto max-w-6xl space-y-28 px-5 pt-20">
        <section aria-labelledby="pipe-title">
          <SectionHead id="pipe-title" kicker="Pipeline" title="From raw signal to an estimate with bounds" />
          <PipelineViz />
        </section>

        <section aria-labelledby="results-title">
          <SectionHead id="results-title" kicker="Key results" title="Better accuracy from a smaller model" />
          <div className="grid gap-10 lg:grid-cols-[1fr_1.1fr]">
            <div className="grid grid-cols-2 gap-x-6 gap-y-8">
              <Stat value="5.40" unit="BPM" label="Mean absolute error of AttentionCNNLSTM under LOSO" />
              <Stat value="78%" label="Average coverage across subjects, against a 90% target" />
              <Stat value="1.5M" label="Parameters, down from about 2.0M for ResNet-1D" />
              <Stat value="22" label="Subjects validated, none excluded for noise" />
            </div>
            <div className="glass p-5">
              <PhaseChart />
            </div>
          </div>
        </section>

        <section aria-labelledby="gan-title" className="grid gap-10 lg:grid-cols-2 lg:items-center">
          <div>
            <SectionHead id="gan-title" kicker="Synthetic data" title="A DCGAN adds 15% more training windows" />
            <p className="max-w-[56ch] leading-relaxed text-ink-2">
              The PhysioNet dataset has only 22 subjects, and motion-heavy segments are under-represented.
              A deep convolutional GAN generates plausible 4-channel, 1600-sample PPG windows the model has
              not seen, which improves generalisation.
            </p>
          </div>
          <div className="panel-dark ecg-grid-dark p-5 font-mono text-sm leading-relaxed">
            <p><span className="text-[#9aa4a8]">Generator </span>z(128) to Linear, Reshape(512, 25), ConvT1d up, (4, 1600)</p>
            <p className="mt-3"><span className="text-[#9aa4a8]">Discriminator </span>(4, 1600) to Conv1d down with spectral norm, Linear, real or fake</p>
          </div>
        </section>

        <section aria-labelledby="cp-title" className="grid gap-10 lg:grid-cols-[1fr_1.1fr] lg:items-center">
          <div className="lg:order-2">
            <ConformalBand />
          </div>
          <div>
            <SectionHead id="cp-title" kicker="Uncertainty" title="Every prediction carries an interval" />
            <p className="max-w-[56ch] leading-relaxed text-ink-2">
              Split conformal prediction with alpha = 0.1 calibrates the interval around each estimate to a 90%
              target coverage. A wide band tells you the signal was hard, so you know when to distrust a reading.
            </p>
          </div>
        </section>

        <section aria-labelledby="sheet-title">
          <SectionHead id="sheet-title" kicker="Subject by subject" title="All 22 subjects, the hard ones included" />
          <p className="-mt-4 mb-8 max-w-[62ch] leading-relaxed text-ink-2">
            Each panel is AttentionCNNLSTM on a subject it never trained on: 100 evenly spaced windows of prediction, conformal
            interval and ECG-derived ground truth, all drawn to the same scale. Some track closely; some miss badly.
            Select one to inspect it.
          </p>
          <SubjectSheet />
          <Link href="/dashboard" className="btn btn-signal mt-7">
            Open the results dashboard
          </Link>
        </section>
      </div>
    </>
  );
}
