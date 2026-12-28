import React, { useEffect, useState } from 'react'
import { AlertTriangle, Filter } from 'lucide-react'
import { api } from '../api/client'
import StatusBadge from '../components/StatusBadge'

export default function IssueDetectionPage({ workflowId }) {
  const [data, setData] = useState(null)
  const [severityFilter, setSeverityFilter] = useState('all')
  const [categoryFilter, setCategoryFilter] = useState('all')
  const [error, setError] = useState(null)

  useEffect(() => {
    if (!workflowId) return
    api
      .getWorkflowIssues(workflowId)
      .then(setData)
      .catch((e) => setError(e.message))
  }, [workflowId])

  if (!workflowId) {
    return <div className="bg-[#131722] border border-slate-800 rounded-xl p-8 text-center text-slate-400">Select or run a workflow first.</div>
  }

  const issues = data?.issues || []
  const categories = ['all', ...Array.from(new Set(issues.map((i) => i.category)))]
  const filtered = issues.filter(
    (i) =>
      (severityFilter === 'all' || i.severity === severityFilter) &&
      (categoryFilter === 'all' || i.category === categoryFilter)
  )

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">Issue Detection</h2>
          <p className="text-sm text-slate-400 mt-1">
            Combined Pandas, NumPy, SciPy & Deepchecks findings ({issues.length} total issues detected)
          </p>
        </div>
        <div className="flex items-center gap-3">
          <Filter className="w-4 h-4 text-slate-400" />
          <select
            value={severityFilter}
            onChange={(e) => setSeverityFilter(e.target.value)}
            className="bg-[#131722] border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-slate-200"
          >
            <option value="all">All Severities</option>
            <option value="critical">Critical</option>
            <option value="high">High</option>
            <option value="medium">Medium</option>
            <option value="low">Low</option>
          </select>
          <select
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}
            className="bg-[#131722] border border-slate-700 rounded-lg px-3 py-1.5 text-sm text-slate-200"
          >
            {categories.map((cat) => (
              <option key={cat} value={cat}>
                {cat === 'all' ? 'All Categories' : cat}
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-sm text-rose-300">{error}</div>}

      {data?.deepchecks_meta && (
        <div className="bg-[#131722] border border-slate-800 rounded-xl p-4 text-xs text-slate-300 flex flex-wrap items-center justify-between gap-2">
          <span>
            Deepchecks Status:{' '}
            <strong className={data.deepchecks_meta.deepchecks_available ? 'text-emerald-400' : 'text-amber-300'}>
              {data.deepchecks_meta.deepchecks_available ? 'Active' : 'Fallback Mode'}
            </strong>
          </span>
          <span className="text-slate-400">
            Executed Checks: {(data.deepchecks_meta.checks_executed || []).join(', ') || 'None'}
          </span>
        </div>
      )}

      <div className="space-y-3">
        {filtered.map((issue) => (
          <div key={issue.issue_id} className="bg-[#131722] border border-slate-800/90 rounded-xl p-5 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
                <h3 className="text-base font-semibold text-white">{issue.issue_name}</h3>
              </div>
              <div className="flex items-center gap-2">
                <span className="px-2.5 py-0.5 rounded-md bg-slate-800 text-xs font-mono text-blue-300">
                  {issue.affected_column}
                </span>
                <span className="px-2.5 py-0.5 rounded-md bg-slate-800 text-xs text-slate-300">
                  {issue.affected_records} records
                </span>
                <StatusBadge status={issue.severity} />
              </div>
            </div>
            <p className="text-sm text-slate-300">{issue.explanation}</p>
            <div className="pt-2 border-t border-slate-800/80 text-xs font-mono text-slate-400 overflow-x-auto">
              Evidence: {JSON.stringify(issue.evidence)}
            </div>
          </div>
        ))}
        {filtered.length === 0 && (
          <div className="bg-[#131722] border border-slate-800 rounded-xl p-8 text-center text-slate-500">
            No issues match the selected filters.
          </div>
        )}
      </div>
    </div>
  )
}
