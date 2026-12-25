import Link from 'next/link';
import { resultsData } from '@/lib/results-data';
import { SUBJECTS_HYBRID } from './data';

/*
 * The signature: every subject's held-out AttentionCNNLSTM run on one sheet.
 * Real values from lib/results-data (the 100 windows per subject the site serves), one shared BPM scale.
 * Server component, so the data stays out of the client bundle.
 */

const W = 100;
const H = 60;

const runs = [...SUBJECTS_HYBRID]
  .sort((a, b) => Number(a.id.slice(1)) - Number(b.id.slice(1)))
  .map((s) => ({ ...s, run: (resultsData.data as Record<string, Record<string, { actuals: number[]; preds: number[]; lower: number[]; upper: number[] }>>)[s.id].hybrid }));

const all = runs.flatMap((r) => [...r.run.actuals, ...r.run.preds, ...r.run.lower, ...r.run.upper]);
const MIN = Math.floor(Math.min(...all));
const MAX = Math.ceil(Math.max(...all));

const point = (v: number, i: number, n: number) => `${((i / (n - 1)) * W).toFixed(1)} ${(H - ((v - MIN) / (MAX - MIN)) * H).toFixed(1)}`;
const line = (vs: number[]) => 'M' + vs.map((v, i) => point(v, i, vs.length)).join('L');
const band = (upper: number[], lower: number[]) =>
  `${line(upper)}L${lower.map((v, i) => point(v, i, lower.length)).reverse().join('L')}Z`;

export default function SubjectSheet() {
  return (
    <div className="panel-dark ecg-grid-dark">
      <ul className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6">
        {runs.map(({ id, mae, run }) => (
          <li key={id} className="border-b border-r border-white/10">
            <Link
              href={`/dashboard?subject=${id}`}
              className="group block p-2.5 transition-colors hover:bg-white/[0.07]"
              aria-label={`Subject ${id}, mean absolute error ${mae.toFixed(2)} BPM. Open in the dashboard`}
            >
              <span className="flex items-baseline justify-between font-mono text-[0.75rem]">
                <span className="text-paper group-hover:underline">{id}</span>
                <span className="text-[#9aa4a8]">{mae.toFixed(2)}</span>
              </span>
              <svg viewBox={`0 -2 ${W} ${H + 4}`} preserveAspectRatio="none" aria-hidden="true" className="sweep mt-1.5 block h-20 w-full">
                <path d={band(run.upper, run.lower)} className="fill-scope-red" fillOpacity="0.22" />
                <path d={line(run.actuals)} fill="none" stroke="#e9ece6" strokeOpacity="0.75" strokeWidth="1" strokeDasharray="3 2" vectorEffect="non-scaling-stroke" />
                <path d={line(run.preds)} fill="none" className="stroke-scope-red" strokeWidth="1.5" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
              </svg>
            </Link>
          </li>
        ))}
        <li className="col-span-2 flex flex-col justify-center gap-1.5 border-b border-white/10 p-3 font-mono text-[0.75rem] text-[#c3cac8]">
          <span className="flex items-center gap-2"><span aria-hidden="true" className="h-0.5 w-5 bg-scope-red" />Prediction</span>
          <span className="flex items-center gap-2"><span aria-hidden="true" className="h-2.5 w-5 bg-scope-red/25" />Conformal interval</span>
          <span className="flex items-center gap-2"><span aria-hidden="true" className="w-5 border-t border-dashed border-paper" />Ground truth</span>
          <span className="text-[#9aa4a8]">Every panel: {MIN} to {MAX} BPM. Number beside each ID: MAE (BPM) over all of that subject’s windows.</span>
        </li>
      </ul>
    </div>
  );
}
