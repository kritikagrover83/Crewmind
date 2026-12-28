import React, { useEffect, useState } from 'react'
import { Download } from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend } from 'recharts'
import { api } from '../api/client'
import MetricCard from '../components/MetricCard'

export default function DatasetComparisonPage({ workflowId }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    if (!workflowId) return
    api
      .getWorkflowRepairs(workflowId)
      .then(setData)
      .catch((e) => setError(e.message))
  }, [workflowId])

  if (!workflowId) {
    return <div className="bg-[#131722] border border-slate-800 rounded-xl p-8 text-center text-slate-400">Select or run a workflow first.</div>
  }

  const cmp = data?.dataset_comparison || {}
  const ml = data?.model_evaluation || {}
  const base = data?.baseline_comparison || {}

  const defectChart = [
    { metric: 'Missing Cells', Original: cmp.missing_before ?? 0, Repaired: cmp.missing_after ?? 0 },
    { metric: 'Duplicate Rows', Original: cmp.duplicates_before ?? 0, Repaired: cmp.duplicates_after ?? 0 },
    { metric: 'Outlier Cells', Original: cmp.outliers_before ?? 0, Repaired: cmp.outliers_after ?? 0 },
  ]

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">Dataset Comparison & ML Evaluation</h2>
          <p className="text-sm text-slate-400 mt-1">
            Before-and-after data quality comparison, Scikit-learn model metrics, and detection-only baseline comparison.
          </p>
        </div>
        {cmp.rows_after != null && (
          <a
            href={api.downloadRepairedUrl(workflowId)}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-sm font-medium"
          >
            <Download className="w-4 h-4" />
            Download Repaired CSV
          </a>
        )}
      </div>

      {error && <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-sm text-rose-300">{error}</div>}

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          title="Quality Score"
          value={`${cmp.quality_before ?? '—'} → ${cmp.quality_after ?? '—'}`}
          subtitle="Composite 0-100 score"
          accent="emerald"
        />
        <MetricCard
          title="Missing Cells"
          value={`${cmp.missing_before ?? '—'} → ${cmp.missing_after ?? '—'}`}
          subtitle="Null & sentinel cells"
          accent="blue"
        />
        <MetricCard
          title="Duplicates"
          value={`${cmp.duplicates_before ?? '—'} → ${cmp.duplicates_after ?? '—'}`}
          subtitle="Exact repeated rows"
          accent="violet"
        />
        <MetricCard
          title="Outlier Cells"
          value={`${cmp.outliers_before ?? '—'} → ${cmp.outliers_after ?? '—'}`}
          subtitle={`Rows: ${cmp.rows_before ?? '—'} → ${cmp.rows_after ?? '—'}`}
          accent="amber"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5">
          <h3 className="text-base font-semibold text-white mb-4">Defect Reduction Comparison</h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={defectChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis dataKey="metric" stroke="#94a3b8" fontSize={12} />
                <YAxis stroke="#94a3b8" fontSize={12} />
                <Tooltip contentStyle={{ backgroundColor: '#0b1120', borderColor: '#334155', borderRadius: '8px' }} />
                <Legend />
                <Bar dataKey="Original" fill="#f43f5e" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Repaired" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5 space-y-4">
          <h3 className="text-base font-semibold text-white">Scikit-Learn Evaluation (Before vs. After Repair)</h3>
          {ml.evaluatable ? (
            <div className="space-y-3">
              <p className="text-xs text-slate-400">
                Task: <strong className="text-slate-200 capitalize">{ml.task_type}</strong> · Target:{' '}
                <strong className="text-blue-300">{ml.target_column}</strong> · Model:{' '}
                <strong className="text-slate-200">{ml.after?.model_name}</strong>
              </p>
              <table className="w-full text-sm text-left">
                <thead className="text-xs uppercase text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="py-2">Metric</th>
                    <th className="py-2">Before Repair (Baseline)</th>
                    <th className="py-2">After Repair (Crewmind)</th>
                    <th className="py-2">Delta</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {Object.keys(ml.after?.metrics || {}).map((m) => {
                    const beforeV = ml.before?.metrics?.[m]
                    const afterV = ml.after?.metrics?.[m]
                    const delta = ml.deltas?.[m]
                    return (
                      <tr key={m}>
                        <td className="py-2.5 font-mono uppercase text-xs text-slate-300">{m}</td>
                        <td className="py-2.5 text-slate-300">{beforeV}</td>
                        <td className="py-2.5 text-emerald-300 font-semibold">{afterV}</td>
                        <td className={`py-2.5 font-mono text-xs ${delta >= 0 ? 'text-blue-300' : 'text-amber-300'}`}>
                          {delta >= 0 ? `+${delta}` : delta}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
              {base.baseline_summary && (
                <div className="p-3 rounded-lg bg-[#0b1120] border border-slate-800 text-xs text-slate-300">
                  <strong>Detection-Only Baseline vs. Crewmind:</strong> Resolution Rate{' '}
                  <span className="text-rose-400">0%</span> →{' '}
                  <span className="text-emerald-400">{(base.crewmind_summary || base.deepfix_summary)?.resolution_rate_pct}%</span> · Quality{' '}
                  <span>{base.baseline_summary?.quality_score}</span> →{' '}
                  <span className="text-emerald-400">{(base.crewmind_summary || base.deepfix_summary)?.quality_score}</span>
                </div>
              )}
            </div>
          ) : (
            <div className="p-4 rounded-lg bg-[#0b1120] border border-slate-800 text-sm text-slate-400">
              {ml.reason || 'Evaluation pending or not applicable for this dataset.'}
            </div>
          )}
        </div>
      </div>

      {cmp.preview_before && cmp.preview_after && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5">
            <h3 className="text-sm font-semibold text-rose-300 mb-3">Original Dataset Sample (First 5 Rows)</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="text-slate-400 border-b border-slate-800">
                  <tr>
                    {Object.keys(cmp.preview_before[0] || {}).map((k) => (
                      <th key={k} className="py-1.5 pr-3 whitespace-nowrap">{k}</th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {cmp.preview_before.slice(0, 5).map((row, idx) => (
                    <tr key={idx}>
                      {Object.keys(row).map((k) => (
                        <td key={k} className="py-1.5 pr-3 whitespace-nowrap text-slate-300">
                          {row[k] === null ? <span className="text-rose-400 italic">NULL</span> : String(row[k])}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5">
            <h3 className="text-sm font-semibold text-emerald-300 mb-3">Repaired Dataset Sample (First 5 Rows)</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="text-slate-400 border-b border-slate-800">
                  <tr>
                    {Object.keys(cmp.preview_after[0] || {}).map((k) => (
                      <th key={k} className="py-1.5 pr-3 whitespace-nowrap">{k}</th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {cmp.preview_after.slice(0, 5).map((row, idx) => (
                    <tr key={idx}>
                      {Object.keys(row).map((k) => (
                        <td key={k} className="py-1.5 pr-3 whitespace-nowrap text-slate-200">
                          {row[k] === null ? <span className="text-rose-400 italic">NULL</span> : String(row[k])}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
