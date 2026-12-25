import { ResponsiveContainer, ComposedChart, Line, XAxis, YAxis, Tooltip, Area } from 'recharts';

export interface ModelResult { actuals: number[]; preds: number[]; lower: number[]; upper: number[] }
export interface Point {
    window: number;
    groundTruth: number;
    hr: number;
    lowerCi: number;
    upperCi: number;
    ci: [number, number];
}
interface TooltipEntry { dataKey?: string | number; value?: number | string; stroke?: string; payload?: Point }
interface TooltipProps { active?: boolean; payload?: TooltipEntry[]; label?: string | number }

export function toPoints(d: ModelResult): Point[] {
    return d.actuals.map((act, i) => ({
        window: i + 1,
        groundTruth: act,
        hr: d.preds[i],
        lowerCi: d.lower[i],
        upperCi: d.upper[i],
        ci: [d.lower[i], d.upper[i]],
    }));
}

/** One y domain and tick set covering every value in all the given series. */
export function sharedScale(series: Point[][]) {
    const values = series.flat().flatMap(p => [p.lowerCi, p.upperCi, p.groundTruth, p.hr]);
    const min = Math.min(...values);
    const max = Math.max(...values);
    const step = [1, 2, 5, 10, 20, 25, 50].find(s => (max - min) / s <= 5) ?? 100;
    const lo = Math.floor(min / step) * step;
    const hi = Math.ceil(max / step) * step;
    const ticks = Array.from({ length: Math.round((hi - lo) / step) + 1 }, (_, i) => lo + i * step);
    return { domain: [lo, hi] as [number, number], ticks };
}

const CustomTooltip = ({ active, payload, label }: TooltipProps) => {
    if (active && payload && payload.length) {
        const hr = payload.find((p) => p.dataKey === 'hr');
        const groundTruth = payload.find((p) => p.dataKey === 'groundTruth');
        const point = payload[0]?.payload;
        return (
            <div className="border border-black bg-ink p-3 font-mono text-xs text-paper shadow-xl">
                <p className="mb-2 text-[#9aa4a8]">Window {label} of 100</p>
                <div className="space-y-2">
                    {hr && (
                        <p className="flex items-center gap-2">
                            <span className="h-2 w-2" style={{ backgroundColor: hr.stroke }} />
                            Prediction <span className="font-medium">{Number(hr.value).toFixed(1)} BPM</span>
                        </p>
                    )}
                    {point && (
                        <p><span className="text-[#9aa4a8]">Interval </span>{point.lowerCi.toFixed(1)} to {point.upperCi.toFixed(1)}</p>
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

const AXIS_TEXT = { fill: '#b8c2c6', fontSize: 11 };

export function Trace({ data, color, id, scale }: { data: Point[]; color: string; id: string; scale?: ReturnType<typeof sharedScale> }) {
    return (
        <ResponsiveContainer width="100%" height="100%" initialDimension={{ width: 1, height: 1 }}>
            <ComposedChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 4 }} style={{ cursor: 'crosshair' }}>
                <defs>
                    <linearGradient id={`ci-${id}`} x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor={color} stopOpacity={0.3} />
                        <stop offset="100%" stopColor={color} stopOpacity={0.1} />
                    </linearGradient>
                </defs>
                <XAxis
                    dataKey="window"
                    type="number"
                    domain={[1, 100]}
                    ticks={[1, 25, 50, 75, 100]}
                    stroke="#6b767b"
                    tick={AXIS_TEXT}
                    tickMargin={4}
                    height={40}
                    label={{ value: 'Window (100, evenly spaced)', position: 'insideBottom', offset: 0, ...AXIS_TEXT }}
                />
                <YAxis
                    domain={scale?.domain ?? ['auto', 'auto']}
                    ticks={scale?.ticks}
                    stroke="#6b767b"
                    tick={AXIS_TEXT}
                    width={48}
                    label={{ value: 'Heart rate (BPM)', angle: -90, position: 'insideLeft', offset: 10, ...AXIS_TEXT, style: { textAnchor: 'middle' } }}
                />
                <Tooltip content={<CustomTooltip />} cursor={{ stroke: '#b8c2c6', strokeWidth: 1, strokeDasharray: '2 3' }} />
                <Area type="monotone" dataKey="ci" stroke="none" fill={`url(#ci-${id})`} fillOpacity={1} isAnimationActive={false} />
                <Line type="monotone" dataKey="hr" stroke={color} strokeWidth={1.5} dot={false} isAnimationActive={false} />
                <Line type="monotone" dataKey="groundTruth" stroke="#e9ece6" strokeWidth={1} strokeDasharray="5 5" dot={false} isAnimationActive={false} />
            </ComposedChart>
        </ResponsiveContainer>
    );
}

export function Legend({ color }: { color: string }) {
    return (
        <div className="label-mono mt-4 flex flex-wrap justify-center gap-x-5 gap-y-1">
            <span className="flex items-center gap-2"><span aria-hidden="true" className="h-0.5 w-4" style={{ backgroundColor: color }} />Prediction</span>
            <span className="flex items-center gap-2"><span aria-hidden="true" className="h-3 w-4 border" style={{ backgroundColor: `${color}44`, borderColor: color }} />Conformal interval</span>
            <span className="flex items-center gap-2"><span aria-hidden="true" className="w-4 border-t border-dashed border-ink" />Ground truth</span>
        </div>
    );
}
