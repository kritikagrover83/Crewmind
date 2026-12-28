import React, { useEffect, useState } from 'react'
import { History, RefreshCw } from 'lucide-react'
import { api } from '../api/client'
import StatusBadge from '../components/StatusBadge'

export default function HistoryPage({ onSelectWorkflow, onNavigate }) {
  const [items, setItems] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const load = async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await api.listWorkflows()
      setItems(data)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    load()
  }, [])

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-2xl font-bold text-white">Workflow Execution History</h2>
          <p className="text-sm text-slate-400 mt-1">All persisted Crewmind runs, repair outcomes, and downloadable reports.</p>
        </div>
        <button
          onClick={load}
          className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-[#131722] border border-slate-700 text-sm text-slate-200 hover:bg-[#1b2030]"
        >
          <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
          Refresh
        </button>
      </div>

      {error && <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-sm text-rose-300">{error}</div>}

      <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5">
        {items.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="text-xs uppercase text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2.5 pr-4">Date</th>
                  <th className="py-2.5 pr-4">Workflow ID</th>
                  <th className="py-2.5 pr-4">Dataset</th>
                  <th className="py-2.5 pr-4">Issues Found / Fixed</th>
                  <th className="py-2.5 pr-4">Quality</th>
                  <th className="py-2.5 pr-4">Status</th>
                  <th className="py-2.5">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {items.map((w) => (
                  <tr key={w.workflow_id} className="hover:bg-[#1b2030]/60">
                    <td className="py-3 pr-4 text-xs text-slate-400 whitespace-nowrap">
                      {new Date(w.created_at).toLocaleString()}
                    </td>
                    <td className="py-3 pr-4 font-mono text-xs text-blue-300">{w.workflow_id}</td>
                    <td className="py-3 pr-4 text-slate-200">{w.dataset_name}</td>
                    <td className="py-3 pr-4 text-slate-300">
                      {w.issues_found} / {w.issues_repaired}
                    </td>
                    <td className="py-3 pr-4 text-slate-300">
                      {w.quality_before ?? '—'} → <span className="text-emerald-400">{w.quality_after ?? '—'}</span>
                    </td>
                    <td className="py-3 pr-4">
                      <StatusBadge status={w.status} />
                    </td>
                    <td className="py-3 flex items-center gap-3">
                      <button
                        onClick={() => {
                          onSelectWorkflow(w.workflow_id)
                          onNavigate('report')
                        }}
                        className="text-xs text-blue-400 hover:text-blue-300 font-medium"
                      >
                        View Report
                      </button>
                      <button
                        onClick={() => {
                          onSelectWorkflow(w.workflow_id)
                          onNavigate('monitor')
                        }}
                        className="text-xs text-slate-400 hover:text-slate-200"
                      >
                        Logs
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="py-10 text-center text-slate-500 flex flex-col items-center gap-2">
            <History className="w-8 h-8 text-slate-600" />
            <p>No workflow executions stored yet.</p>
          </div>
        )}
      </div>
    </div>
  )
}
