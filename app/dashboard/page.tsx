'use client';
import { Suspense, useState, useEffect, type ReactNode } from 'react';
import { useSearchParams } from 'next/navigation';
import { clsx } from 'clsx';

import { SUBJECTS_HYBRID, SUBJECTS_RESNET } from '../components/data';
import { Trace, Legend, toPoints, sharedScale, type ModelResult } from './Trace';

type ModelId = 'resnet' | 'hybrid';
type Results = Record<string, Partial<Record<ModelId, ModelResult>>>;

// Model metadata. Colour identifies the model (--color-scope-blue / --color-scope-red).
const MODELS: Record<ModelId, { name: string; avgMae: number; color: string; subjects: typeof SUBJECTS_HYBRID }> = {
    resnet: { name: 'ResNet-1D', avgMae: 5.93, color: '#4f9ec9', subjects: SUBJECTS_RESNET },
    hybrid: { name: 'AttentionCNNLSTM', avgMae: 5.40, color: '#ef5348', subjects: SUBJECTS_HYBRID },
};
const MODEL_IDS: ModelId[] = ['resnet', 'hybrid'];

const STATUS_STYLE: Record<string, { text: string; bg: string; border: string }> = {
    Perfect: { text: 'text-[#2a7a4b]', bg: 'bg-[#2a7a4b]', border: 'border-[#2a7a4b]' },
    Strong: { text: 'text-steel', bg: 'bg-steel', border: 'border-steel' },
    Good: { text: 'text-graphite', bg: 'bg-graphite', border: 'border-graphite' },
    Fair: { text: 'text-[#9a6a08]', bg: 'bg-[#9a6a08]', border: 'border-[#9a6a08]' },
    Poor: { text: 'text-[#b4531a]', bg: 'bg-[#b4531a]', border: 'border-[#b4531a]' },
    Bad: { text: 'text-signal-deep', bg: 'bg-signal-deep', border: 'border-signal-deep' },
    Outlier: { text: 'text-[#8a1a14]', bg: 'bg-[#8a1a14]', border: 'border-[#8a1a14]' },
};
const getStyle = (status: string) => STATUS_STYLE[status] ?? STATUS_STYLE.Good;

const segBtn = (on: boolean) =>
    clsx('min-h-11 px-3.5 text-sm transition-colors', on ? 'bg-ink text-paper' : 'text-graphite hover:text-ink');

const Unit = () => <span className="ml-1 font-mono text-xs text-graphite">BPM</span>;

function Dashboard() {
    const params = useSearchParams();
    const [viewMode, setViewMode] = useState<'single' | 'comparison'>('single');
    const [results, setResults] = useState<Results | null>(null);
    const [failed, setFailed] = useState(false);
    const [attempt, setAttempt] = useState(0);

    // Selection lives in the URL; invalid or missing values fall back to the default
    const selectedModel: ModelId = params.get('model') === 'resnet' ? 'resnet' : 'hybrid';
    const model = MODELS[selectedModel];
    const subjects = model.subjects;
    const requested = params.get('subject');
    const selectedId = subjects.some(s => s.id === requested) ? requested : SUBJECTS_HYBRID[0].id;
    const selectedSubj = subjects.find(s => s.id === selectedId) ?? subjects[0];
    const maxMae = Math.max(...subjects.map(s => s.mae));

    const select = (subject: string, modelId: ModelId) => {
        const next = new URLSearchParams(params);
        next.set('subject', subject);
        next.set('model', modelId);
        window.history.replaceState(null, '', `?${next}`);
    };

    // Fetch the static results once; Retry bumps `attempt`
    useEffect(() => {
        let cancelled = false;
        fetch('/api/results')
            .then(res => {
                if (!res.ok) throw new Error(`HTTP ${res.status}`);
                return res.json();
            })
            .then((full: { data: Results }) => {
                if (!cancelled) setResults(full.data);
            })
            .catch(err => {
                console.error('Failed to load results:', err);
                if (!cancelled) setFailed(true);
            });
        return () => { cancelled = true; };
    }, [attempt]);

    const retry = () => {
        setFailed(false);
        setAttempt(a => a + 1);
    };

    const points = (id: ModelId) => {
        const d = results?.[selectedSubj.id]?.[id];
        return d ? toPoints(d) : [];
    };
    const series = { resnet: points('resnet'), hybrid: points('hybrid') };
    const scale = sharedScale([series.resnet, series.hybrid]);

    const chart = (id: ModelId, height: string, shared?: typeof scale): ReactNode => (
        <div className={clsx('panel-dark ecg-grid-dark p-2', height)}>
            {series[id].length ? (
                <Trace data={series[id]} color={MODELS[id].color} id={id} scale={shared} />
            ) : (
                <div className="flex h-full flex-col items-center justify-center gap-3 text-center font-mono text-sm">
                    {failed ? (
                        <div role="alert" className="flex flex-col items-center gap-3">
                            <p>Could not load the results.</p>
                            <button type="button" onClick={retry} className="btn btn-signal">Retry</button>
                        </div>
                    ) : (
                        <p role="status">{results ? 'No trace for this subject.' : 'Loading traces…'}</p>
                    )}
                </div>
            )}
        </div>
    );

    const statusStyle = getStyle(selectedSubj.status);

    // Comparison ranking data
    const resnetSubj = SUBJECTS_RESNET.find(s => s.id === selectedSubj.id);
    const hybridSubj = SUBJECTS_HYBRID.find(s => s.id === selectedSubj.id);

    return (
        <div className="mx-auto max-w-6xl space-y-6 px-5 pt-14">
            <p aria-live="polite" className="sr-only">
                Selected {selectedSubj.id}, {model.name}: MAE {selectedSubj.mae.toFixed(2)} BPM, {selectedSubj.status}
            </p>

            {/* Controls */}
            <div className="flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between">
                <div>
                    <p className="label-mono mb-2">Leave-One-Subject-Out validation</p>
                    <h1 className="font-display text-5xl leading-none">Result dashboard</h1>
                </div>
                <div className="flex flex-wrap items-center gap-3">
                    <div role="group" aria-label="Model" className="glass flex p-0.5">
                        {MODEL_IDS.map((id) => (
                            <button key={id} type="button" aria-pressed={selectedModel === id}
                                onClick={() => select(selectedSubj.id, id)}
                                className={clsx('flex items-center gap-2', segBtn(selectedModel === id))}>
                                <span aria-hidden="true" className="h-2 w-2" style={{ backgroundColor: MODELS[id].color }} />
                                {MODELS[id].name}
                            </button>
                        ))}
                    </div>
                    <div role="group" aria-label="View mode" className="glass flex p-0.5">
                        <button type="button" aria-pressed={viewMode === 'single'} onClick={() => setViewMode('single')} className={segBtn(viewMode === 'single')}>Single</button>
                        <button type="button" aria-pressed={viewMode === 'comparison'} onClick={() => setViewMode('comparison')} className={segBtn(viewMode === 'comparison')}>Compare</button>
                    </div>
                </div>
            </div>

            {/* Stats */}
            <dl className="grid grid-cols-3 gap-px border border-rule bg-rule">
                {([
                    ['Average MAE', <>{model.avgMae.toFixed(2)}<Unit /></>],
                    ['Total subjects', subjects.length],
                    [`Selected ${selectedSubj.id}`, <>{selectedSubj.mae.toFixed(2)}<Unit /></>],
                ] as [string, ReactNode][]).map(([k, v]) => (
                    <div key={k} className="flex flex-col justify-between bg-sheet p-3 sm:p-4">
                        <dt className="label-mono">{k}</dt>
                        <dd className="mt-1 font-display text-3xl tabular-nums sm:text-4xl">{v}</dd>
                    </div>
                ))}
            </dl>

            <div className="grid gap-6 lg:grid-cols-3">
                {/* Subject picker: chip grid on small screens, ranked list from lg */}
                <section aria-labelledby="subj-title" className="min-w-0 lg:col-span-1">
                    <h2 id="subj-title" className="label-mono mb-3">Subjects, ranked by MAE</h2>
                    <ul className="custom-scrollbar glass grid grid-cols-4 gap-1 p-1.5 sm:grid-cols-6 lg:block lg:max-h-[640px] lg:space-y-px lg:overflow-y-auto">
                        {subjects.map((subj, idx) => {
                            const st = getStyle(subj.status);
                            const on = selectedSubj.id === subj.id;
                            const muted = on ? 'text-[#9aa4a8]' : 'text-graphite';
                            return (
                                <li key={subj.id}>
                                    <button type="button" aria-pressed={on} onClick={() => select(subj.id, selectedModel)}
                                        className={clsx('relative flex min-h-11 w-full flex-col items-center justify-center border px-1 py-1 text-sm transition-colors lg:flex-row lg:gap-3 lg:border-0 lg:px-3',
                                            on ? 'border-ink bg-ink text-paper' : 'border-rule hover:bg-paper-2')}>
                                        <span className={clsx('absolute left-1 top-0.5 font-mono text-[0.65rem] lg:static lg:w-5 lg:text-left lg:text-xs', muted)}>{idx + 1}</span>
                                        <span className="font-mono font-medium lg:w-8 lg:text-left">{subj.id}</span>
                                        <span aria-hidden="true" className={clsx('hidden h-1 flex-1 lg:block', on ? 'bg-white/15' : 'bg-ink/10')}>
                                            <span className={clsx('block h-full', on ? 'bg-paper' : 'bg-graphite')} style={{ width: `${(subj.mae / maxMae) * 100}%` }} />
                                        </span>
                                        <span className="font-mono text-xs lg:w-10 lg:text-right">{subj.mae.toFixed(2)}</span>
                                        <span className={clsx('sr-only font-mono text-xs lg:not-sr-only lg:w-14 lg:text-left', muted)}>{subj.status}</span>
                                        <span aria-hidden="true" className={clsx('absolute right-1 top-1 h-2 w-2 shrink-0 lg:static', st.bg)} />
                                    </button>
                                </li>
                            );
                        })}
                    </ul>
                </section>

                {/* Visualization */}
                <div className="min-w-0 lg:col-span-2">
                    {viewMode === 'single' ? (
                        <div className="glass p-4 sm:p-6">
                            <div className="mb-5 flex items-center justify-between">
                                <h2 className="font-display text-4xl">{selectedSubj.id}</h2>
                                <span className={clsx('border px-2.5 py-1 font-mono text-xs', statusStyle.text, statusStyle.border)}>{selectedSubj.status}</span>
                            </div>
                            <dl className="mb-5 grid grid-cols-2 gap-4 sm:grid-cols-3">
                                <div><dt className="label-mono">MAE</dt><dd className="font-mono text-lg">{selectedSubj.mae.toFixed(2)} BPM</dd></div>
                                <div><dt className="label-mono">Coverage</dt><dd className="font-mono text-lg">{selectedSubj.coverage.toFixed(1)}%</dd></div>
                                <div className="col-span-2 min-w-0 sm:col-span-1"><dt className="label-mono">Model</dt><dd className="break-words text-sm font-medium">{model.name}</dd></div>
                            </dl>

                            {chart(selectedModel, 'h-[360px] sm:h-[400px]')}
                            <Legend color={model.color} />
                        </div>
                    ) : (
                        <div className="space-y-4">
                            <div className="glass p-4">
                                <h2 className="font-display text-3xl">Model comparison: {selectedSubj.id}</h2>
                                <p className="mt-1 text-sm text-graphite">ResNet-1D (phase 2 baseline) beside AttentionCNNLSTM (phase 3). Both charts share one heart-rate scale.</p>
                            </div>
                            <div className="grid gap-4 sm:grid-cols-2">
                                {MODEL_IDS.map((id) => {
                                    const subj = id === 'resnet' ? resnetSubj : hybridSubj;
                                    return subj && (
                                        <div key={id} className="glass min-w-0 p-3 sm:p-4">
                                            <div className="mb-3 flex items-baseline justify-between gap-2">
                                                <h3 className="min-w-0 break-words font-semibold">{MODELS[id].name}</h3>
                                                <span className="shrink-0 font-display text-3xl">{subj.mae.toFixed(2)}<Unit /></span>
                                            </div>
                                            {chart(id, 'h-[260px]', scale)}
                                            <Legend color={MODELS[id].color} />
                                            <p className="label-mono mt-3 flex justify-between"><span>Coverage</span><span className="text-ink">{subj.coverage.toFixed(1)}%</span></p>
                                        </div>
                                    );
                                })}
                            </div>
                            {resnetSubj && hybridSubj && (
                                <div className="flex items-center justify-between gap-4 border border-ink bg-sheet p-4">
                                    <span className="text-sm">AttentionCNNLSTM vs ResNet-1D MAE on {selectedSubj.id}</span>
                                    <span className={clsx('shrink-0 font-display text-3xl', hybridSubj.mae <= resnetSubj.mae ? 'text-[#2a7a4b]' : 'text-signal-deep')}>
                                        {Math.abs((resnetSubj.mae - hybridSubj.mae) / resnetSubj.mae * 100).toFixed(1)}% {hybridSubj.mae <= resnetSubj.mae ? 'lower' : 'higher'}
                                    </span>
                                </div>
                            )}
                        </div>
                    )}
                </div>
            </div>
        </div>
    );
}

export default function DashboardPage() {
    return (
        <Suspense fallback={<p role="status" className="label-mono mx-auto max-w-6xl px-5 pt-14">Loading dashboard…</p>}>
            <Dashboard />
        </Suspense>
    );
}
