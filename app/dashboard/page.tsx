'use client';
import { useState, useEffect } from 'react';
import { clsx } from 'clsx';
import { ResponsiveContainer, ComposedChart, Line, XAxis, YAxis, Tooltip, Area } from 'recharts';

// Model metadata
const MODELS = [
    { id: 'resnet', name: 'ResNet-1D', avgMae: 5.93, color: 'bg-steel' },
    { id: 'hybrid', name: 'AttentionCNNLSTM', avgMae: 5.40, color: 'bg-signal' }
];

// Rankings (Ideally fetched from backend, but hardcoded for reliability in showcase)
const SUBJECTS_RESNET = [
    { id: 'S16', mae: 1.29, status: 'Perfect', coverage: 100 },
    { id: 'S22', mae: 1.59, status: 'Perfect', coverage: 89.9 },
    { id: 'S4', mae: 1.72, status: 'Perfect', coverage: 79.8 },
    { id: 'S3', mae: 2.16, status: 'Medical', coverage: 92.7 },
    { id: 'S5', mae: 2.24, status: 'Medical', coverage: 95.7 },
    { id: 'S17', mae: 2.49, status: 'Medical', coverage: 94.9 },
    { id: 'S20', mae: 2.62, status: 'Medical', coverage: 100 },
    { id: 'S21', mae: 2.76, status: 'Medical', coverage: 98.3 },
    { id: 'S13', mae: 2.89, status: 'Medical', coverage: 94.9 },
    { id: 'S18', mae: 3.58, status: 'Good', coverage: 85.0 },
    { id: 'S1', mae: 3.58, status: 'Good', coverage: 100 },
    { id: 'S11', mae: 4.50, status: 'Good', coverage: 89.9 },
    { id: 'S7', mae: 4.73, status: 'Good', coverage: 78.2 },
    { id: 'S8', mae: 4.73, status: 'Good', coverage: 96.3 },
    { id: 'S6', mae: 4.98, status: 'Fair', coverage: 40.9 },
    { id: 'S12', mae: 5.23, status: 'Fair', coverage: 89.0 },
    { id: 'S15', mae: 5.46, status: 'Fair', coverage: 89.3 },
    { id: 'S10', mae: 6.29, status: 'Fair', coverage: 79.7 },
    { id: 'S19', mae: 6.96, status: 'Poor', coverage: 55.4 },
    { id: 'S9', mae: 11.84, status: 'Bad', coverage: 70.1 },
    { id: 'S14', mae: 16.15, status: 'Outlier', coverage: 2.2 },
    { id: 'S2', mae: 32.61, status: 'Outlier', coverage: 2.1 },
];

const SUBJECTS_HYBRID = [
    { id: 'S1', mae: 1.00, status: 'Perfect', coverage: 100 },
    { id: 'S3', mae: 1.08, status: 'Perfect', coverage: 97.5 },
    { id: 'S5', mae: 1.10, status: 'Perfect', coverage: 98.7 },
    { id: 'S4', mae: 1.95, status: 'Perfect', coverage: 50.8 },
    { id: 'S20', mae: 2.06, status: 'Perfect', coverage: 100 },
    { id: 'S17', mae: 2.15, status: 'Medical', coverage: 96.0 },
    { id: 'S22', mae: 2.15, status: 'Medical', coverage: 92.7 },
    { id: 'S12', mae: 2.41, status: 'Medical', coverage: 100 },
    { id: 'S18', mae: 2.45, status: 'Medical', coverage: 94.4 },
    { id: 'S6', mae: 2.53, status: 'Medical', coverage: 73.3 },
    { id: 'S21', mae: 2.68, status: 'Medical', coverage: 99.2 },
    { id: 'S16', mae: 3.15, status: 'Good', coverage: 99.2 },
    { id: 'S13', mae: 3.25, status: 'Good', coverage: 81.6 },
    { id: 'S10', mae: 3.46, status: 'Good', coverage: 91.5 },
    { id: 'S15', mae: 3.64, status: 'Good', coverage: 100 },
    { id: 'S8', mae: 3.94, status: 'Good', coverage: 73.5 },
    { id: 'S7', mae: 4.27, status: 'Good', coverage: 83.2 },
    { id: 'S19', mae: 6.00, status: 'Fair', coverage: 46.8 },
    { id: 'S11', mae: 6.59, status: 'Fair', coverage: 55.3 },
    { id: 'S14', mae: 11.30, status: 'Bad', coverage: 44.3 },
    { id: 'S9', mae: 12.24, status: 'Bad', coverage: 39.2 },
    { id: 'S2', mae: 39.31, status: 'Outlier', coverage: 0.0 },
];

const STATUS_STYLE: Record<string, { text: string; bg: string; border: string; hex: string }> = {
    Perfect: { text: 'text-[#2a7a4b]', bg: 'bg-[#2a7a4b]', border: 'border-[#2a7a4b]', hex: '#5fd08a' },
    Medical: { text: 'text-steel', bg: 'bg-steel', border: 'border-steel', hex: '#6fb4d8' },
    Good: { text: 'text-graphite', bg: 'bg-graphite', border: 'border-graphite', hex: '#b8c2c6' },
    Fair: { text: 'text-[#9a6a08]', bg: 'bg-[#9a6a08]', border: 'border-[#9a6a08]', hex: '#f0b43c' },
    Poor: { text: 'text-[#b4531a]', bg: 'bg-[#b4531a]', border: 'border-[#b4531a]', hex: '#f0884a' },
    Bad: { text: 'text-signal-deep', bg: 'bg-signal-deep', border: 'border-signal-deep', hex: '#ff6b5e' },
    Outlier: { text: 'text-[#8a1a14]', bg: 'bg-[#8a1a14]', border: 'border-[#8a1a14]', hex: '#ff4a3d' },
};
const DEFAULT_STYLE = STATUS_STYLE.Good;
const getStyle = (status: string) => STATUS_STYLE[status] ?? DEFAULT_STYLE;

interface ModelResult { actuals: number[]; preds: number[]; lower: number[]; upper: number[] }
interface Point {
    time: number;
    groundTruth: number;
    hr: number;
    lowerCi: number;
    upperCi: number;
    ci: [number, number];
    confidence: number;
}
interface TooltipEntry { dataKey?: string | number; value?: number | string; stroke?: string; payload?: Point }
interface TooltipProps { active?: boolean; payload?: TooltipEntry[]; label?: string | number }

function calculateConfidence(width: number) {
    const score = 100 - width * 1.5;
    return Math.max(0, Math.min(100, score));
}

function toPoints(d: ModelResult): Point[] {
    return d.actuals.map((act, i) => ({
        time: i * 4,
        groundTruth: act,
        hr: d.preds[i],
        lowerCi: d.lower[i],
        upperCi: d.upper[i],
        ci: [d.lower[i], d.upper[i]],
        confidence: calculateConfidence(d.upper[i] - d.lower[i]),
    }));
}

const CustomTooltip = ({ active, payload, label }: TooltipProps) => {
    if (active && payload && payload.length) {
        const hr = payload.find((p) => p.dataKey === 'hr');
        const groundTruth = payload.find((p) => p.dataKey === 'groundTruth');
        const point = payload[0]?.payload;
        const conf = point?.confidence ?? 0;
        return (
            <div className="border border-black bg-ink p-3 font-mono text-xs text-paper shadow-xl">
                <p className="mb-2 text-[#9aa4a8]">t = {label} s</p>
                <div className="space-y-2">
                    {hr && (
                        <p className="flex items-center gap-2">
                            <span className="h-2 w-2" style={{ backgroundColor: hr.stroke }} />
                            Prediction <span className="font-medium">{Number(hr.value).toFixed(1)} BPM</span>
                        </p>
                    )}
                    {point && (
                        <div className="space-y-1 border border-white/15 p-2">
                            <div className="flex justify-between gap-4">
                                <span className="text-[#9aa4a8]">Confidence</span>
                                <span className={conf > 80 ? 'text-[#5fd08a]' : conf > 50 ? 'text-[#f0b43c]' : 'text-[#ff6b5e]'}>{conf.toFixed(0)}%</span>
                            </div>
                            <div className="h-1 bg-white/10">
                                <div className={clsx('h-full transition-[width] duration-500', conf > 80 ? 'bg-[#5fd08a]' : conf > 50 ? 'bg-[#f0b43c]' : 'bg-[#ff6b5e]')} style={{ width: `${conf}%` }} />
                            </div>
                            <p className="pt-1 text-[#9aa4a8]">Range {point.lowerCi.toFixed(1)} to {point.upperCi.toFixed(1)}</p>
                        </div>
                    )}
                    {groundTruth && (
                        <p className="border-t border-white/15 pt-2"><span className="text-[#9aa4a8]">Ground truth </span>{Number(groundTruth.value).toFixed(1)}</p>
                    )}
                </div>
            </div>
        );
    }
    return null;
};

const segBtn = (on: boolean) =>
    clsx('px-3.5 py-2 text-sm transition-colors', on ? 'bg-ink text-paper' : 'text-graphite hover:text-ink');

export default function DashboardPage() {
    const [selectedModel, setSelectedModel] = useState<'resnet' | 'hybrid'>('hybrid');
    const [viewMode, setViewMode] = useState<'single' | 'comparison'>('single');
    const [selectedId, setSelectedId] = useState<string>(SUBJECTS_HYBRID[0].id);
    const [graphData, setGraphData] = useState<Point[]>([]);
    const [comparisonData, setComparisonData] = useState<{ resnet: Point[]; hybrid: Point[] } | null>(null);

    // Subjects list and selection are derived: switching model keeps the same subject ID when present
    const subjects = selectedModel === 'resnet' ? SUBJECTS_RESNET : SUBJECTS_HYBRID;
    const selectedSubj = subjects.find(s => s.id === selectedId) ?? subjects[0];

    // Fetch Real Graph Data from Static JSON
    useEffect(() => {
        let cancelled = false;
        fetch('/api/results')
            .then(res => res.json())
            .then((fullData: { data: Record<string, Record<string, ModelResult>> }) => {
                if (cancelled) return;
                const data = fullData.data[selectedSubj.id];
                if (!data) return;

                if (viewMode === 'single') {
                    // Get data for selected model
                    const modelData = data[selectedModel];
                    if (!modelData) return;

                    const formatted = toPoints(modelData);
                    setGraphData(formatted);
                }

                if (viewMode === 'comparison') {
                    const resnetData = data.resnet;
                    const hybridData = data.hybrid;

                    setComparisonData({
                        resnet: resnetData ? toPoints(resnetData) : [],
                        hybrid: hybridData ? toPoints(hybridData) : []
                    });
                }
            })
            .catch(err => console.error("Failed to load results:", err));

        return () => { cancelled = true; };
    }, [selectedSubj, selectedModel, viewMode]);

    const statusStyle = getStyle(selectedSubj.status);
    const activeColor = statusStyle.hex;

    // Comparison ranking data
    const resnetSubj = SUBJECTS_RESNET.find(s => s.id === selectedSubj.id);
    const hybridSubj = SUBJECTS_HYBRID.find(s => s.id === selectedSubj.id);

    return (
        <div className="mx-auto max-w-7xl space-y-6 px-5 pt-12">
            {/* Controls */}
            <div className="flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between">
                <div>
                    <p className="label-mono mb-2">Leave-One-Subject-Out validation</p>
                    <h1 className="font-display text-5xl leading-none">Result dashboard</h1>
                </div>
                <div className="flex flex-wrap items-center gap-3">
                    <div role="group" aria-label="Model" className="glass flex p-0.5">
                        {MODELS.map((model) => (
                            <button key={model.id} type="button" aria-pressed={selectedModel === model.id}
                                onClick={() => setSelectedModel(model.id as 'resnet' | 'hybrid')}
                                className={clsx('flex items-center gap-2', segBtn(selectedModel === model.id))}>
                                <span aria-hidden="true" className={clsx('h-2 w-2', model.color)} />
                                {model.name}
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
                {[
                    ['Average MAE', `${MODELS.find(m => m.id === selectedModel)?.avgMae} BPM`],
                    ['Total subjects', String(subjects.length)],
                    [`Selected ${selectedSubj.id}`, `${selectedSubj.mae.toFixed(2)} BPM`],
                ].map(([k, v]) => (
                    <div key={k} className="bg-sheet p-3 sm:p-4">
                        <dt className="label-mono">{k}</dt>
                        <dd className="mt-1 font-display text-3xl sm:text-4xl">{v}</dd>
                    </div>
                ))}
            </dl>

            <div className="grid gap-6 lg:grid-cols-3">
                {/* Subject list */}
                <section aria-labelledby="subj-title" className="lg:col-span-1">
                    <h2 id="subj-title" className="label-mono mb-3">Subjects, ranked by MAE</h2>
                    <ul className="custom-scrollbar glass max-h-[420px] space-y-px overflow-y-auto p-1.5 lg:max-h-[640px]">
                        {subjects.map((subj, idx) => {
                            const st = getStyle(subj.status);
                            const on = selectedSubj.id === subj.id;
                            return (
                                <li key={subj.id}>
                                    <button type="button" aria-pressed={on} onClick={() => setSelectedId(subj.id)}
                                        className={clsx('flex w-full items-center justify-between border-l-2 px-3 py-2.5 text-sm transition-colors',
                                            on ? clsx('bg-ink text-paper', st.border) : 'border-transparent hover:bg-paper-2')}>
                                        <span className="flex items-center gap-3">
                                            <span className={clsx('w-6 font-mono text-xs', on ? 'text-[#9aa4a8]' : 'text-graphite')}>{idx + 1}</span>
                                            <span className="font-mono font-medium">{subj.id}</span>
                                        </span>
                                        <span className="flex items-center gap-3 font-mono text-xs">
                                            {subj.mae.toFixed(2)}
                                            <span className="sr-only">{subj.status}</span>
                                            <span aria-hidden="true" className={clsx('h-2 w-2', st.bg)} />
                                        </span>
                                    </button>
                                </li>
                            );
                        })}
                    </ul>
                </section>

                {/* Visualization */}
                <div className="lg:col-span-2">
                    {viewMode === 'single' ? (
                        <div className="glass p-4 sm:p-6">
                            <div className="mb-5 flex items-center justify-between">
                                <h2 className="font-display text-4xl">{selectedSubj.id}</h2>
                                <span className={clsx('border px-2.5 py-1 font-mono text-xs', statusStyle.text, statusStyle.border)}>{selectedSubj.status}</span>
                            </div>
                            <dl className="mb-5 grid grid-cols-3 gap-4">
                                <div><dt className="label-mono">MAE</dt><dd className="font-mono text-lg">{selectedSubj.mae.toFixed(2)} BPM</dd></div>
                                <div><dt className="label-mono">Coverage</dt><dd className="font-mono text-lg">{selectedSubj.coverage.toFixed(1)}%</dd></div>
                                <div><dt className="label-mono">Model</dt><dd className="text-sm font-medium">{MODELS.find(m => m.id === selectedModel)?.name}</dd></div>
                            </dl>

                            <div className="panel-dark ecg-grid-dark h-[360px] p-3 sm:h-[400px]">
                                <ResponsiveContainer width="100%" height="100%">
                                    <ComposedChart data={graphData} margin={{ top: 8, right: 16, left: 0, bottom: 12 }}>
                                        <defs>
                                            <linearGradient id="ciGradient" x1="0" y1="0" x2="0" y2="1">
                                                <stop offset="0%" stopColor={activeColor} stopOpacity={0.35} />
                                                <stop offset="100%" stopColor={activeColor} stopOpacity={0.08} />
                                            </linearGradient>
                                        </defs>
                                        <XAxis
                                            dataKey="time"
                                            stroke="#6b767b"
                                            tick={{ fill: '#b8c2c6', fontSize: 11 }}
                                            minTickGap={48}
                                            tickMargin={6}
                                            label={{ value: 'Time (s)', position: 'insideBottom', offset: -6, fill: '#b8c2c6', fontSize: 12 }}
                                            height={52}
                                        />
                                        <YAxis
                                            stroke="#6b767b"
                                            domain={['auto', 'auto']}
                                            tick={{ fill: '#b8c2c6', fontSize: 11 }}
                                            label={{ value: 'Heart rate (BPM)', angle: -90, position: 'insideLeft', offset: 14, fill: '#b8c2c6', fontSize: 12, style: { textAnchor: 'middle' } }}
                                            width={58}
                                        />
                                        <Tooltip content={<CustomTooltip />} />
                                        <Area type="monotone" dataKey="ci" stroke="none" fill="url(#ciGradient)" fillOpacity={1} isAnimationActive={false} />
                                        <Line type="monotone" dataKey="hr" stroke={activeColor} strokeWidth={2} dot={false} isAnimationActive={false} />
                                        <Line type="monotone" dataKey="groundTruth" stroke="#e9ece6" strokeWidth={1} strokeDasharray="5 5" dot={false} isAnimationActive={false} />
                                    </ComposedChart>
                                </ResponsiveContainer>
                            </div>

                            <div className="label-mono mt-4 flex flex-wrap justify-center gap-x-6 gap-y-1">
                                <span className="flex items-center gap-2"><span className="h-0.5 w-4" style={{ backgroundColor: activeColor }} />Prediction</span>
                                <span className="flex items-center gap-2"><span className="h-3 w-4 border" style={{ backgroundColor: `${activeColor}44`, borderColor: activeColor }} />Conformal interval</span>
                                <span className="flex items-center gap-2"><span className="w-4 border-t border-dashed border-ink" />Ground truth</span>
                            </div>
                        </div>
                    ) : (
                        <div className="space-y-4">
                            <div className="glass p-4">
                                <h2 className="font-display text-3xl">Model comparison: {selectedSubj.id}</h2>
                                <p className="mt-1 text-sm text-graphite">ResNet-1D (phase 2 baseline) beside AttentionCNNLSTM (phase 3).</p>
                            </div>
                            <div className="grid gap-4 sm:grid-cols-2">
                                {([
                                    ['ResNet-1D', comparisonData?.resnet, resnetSubj, '#6fb4d8'],
                                    ['AttentionCNNLSTM', comparisonData?.hybrid, hybridSubj, '#ff5a4d'],
                                ] as const).map(([name, data, subj, color]) => data && subj && (
                                    <div key={name} className="glass p-4">
                                        <div className="mb-3 flex items-baseline justify-between">
                                            <h3 className="font-semibold">{name}</h3>
                                            <span className="font-display text-3xl">{subj.mae.toFixed(2)}</span>
                                        </div>
                                        <div className="panel-dark ecg-grid-dark h-[260px] p-2">
                                            <ResponsiveContainer width="100%" height="100%">
                                                <ComposedChart data={data}>
                                                    <XAxis dataKey="time" hide />
                                                    <YAxis domain={['auto', 'auto']} hide />
                                                    <Tooltip content={<CustomTooltip />} />
                                                    <Area type="monotone" dataKey="ci" stroke="none" fill={color} fillOpacity={0.18} isAnimationActive={false} />
                                                    <Line type="monotone" dataKey="hr" stroke={color} strokeWidth={2} dot={false} isAnimationActive={false} />
                                                    <Line type="monotone" dataKey="groundTruth" stroke="#e9ece6" strokeWidth={1} strokeDasharray="5 5" dot={false} isAnimationActive={false} />
                                                </ComposedChart>
                                            </ResponsiveContainer>
                                        </div>
                                        <p className="label-mono mt-3 flex justify-between"><span>Coverage</span><span className="text-ink">{subj.coverage.toFixed(1)}%</span></p>
                                    </div>
                                ))}
                            </div>
                            {resnetSubj && hybridSubj && (
                                <div className="flex items-center justify-between border border-ink bg-sheet p-4">
                                    <span className="text-sm">AttentionCNNLSTM vs ResNet-1D MAE on {selectedSubj.id}</span>
                                    <span className={clsx('font-display text-3xl', hybridSubj.mae <= resnetSubj.mae ? 'text-[#2a7a4b]' : 'text-signal-deep')}>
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
