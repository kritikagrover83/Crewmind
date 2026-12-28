import React, { useEffect, useState } from 'react'
import { Lightbulb, Sparkles } from 'lucide-react'
import { api } from '../api/client'
import StatusBadge from '../components/StatusBadge'

export default function ImprovementPage({ workflowId }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    if (!workflowId) return
    api
      .getWorkflowImprovements(workflowId)
      .then(setData)
      .catch((e) => setError(e.message))
  }, [workflowId])

  if (!workflowId) {
    return <div className="bg-[#131722] border border-slate-800 rounded-xl p-8 text-center text-slate-400">Select or run a workflow first.</div>
  }

  const recs = data?.recommendations || []

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-white">Workflow Improvement Recommendations</h2>
        <p className="text-sm text-slate-400 mt-1">
          Prioritized preprocessing, validation split, leakage prevention, and feature engineering suggestions from the Improvement Agent.
        </p>
      </div>

      {error && <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-sm text-rose-300">{error}</div>}

      <div className="space-y-4">
        {recs.map((rec) => (
          <div key={rec.id} className="bg-[#131722] border border-slate-800/90 rounded-xl p-5 space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <Sparkles className="w-4 h-4 text-violet-400 shrink-0" />
                <h3 className="text-base font-semibold text-white">{rec.title}</h3>
              </div>
              <div className="flex items-center gap-2">
                <span className="px-2.5 py-0.5 rounded bg-slate-800 text-xs text-blue-300">{rec.category}</span>
                <StatusBadge status={rec.priority} label={`Priority: ${rec.priority}`} />
              </div>
            </div>
            <p className="text-sm text-slate-300">{rec.explanation}</p>
            <div className="p-3 rounded-lg bg-[#0b1120] border border-slate-800 text-xs text-emerald-300 flex items-start gap-2">
              <Lightbulb className="w-4 h-4 shrink-0 mt-0.5" />
              <span>
                <strong>Suggested Action:</strong> {rec.suggested_action}
              </span>
            </div>
          </div>
        ))}
        {recs.length === 0 && (
          <div className="bg-[#131722] border border-slate-800 rounded-xl p-8 text-center text-slate-500">
            Recommendations will appear once the workflow finishes.
          </div>
        )}
      </div>
    </div>
  )
}
