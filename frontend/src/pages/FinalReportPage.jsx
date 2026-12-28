import React, { useEffect, useState } from 'react'
import { Download, FileText } from 'lucide-react'
import { api } from '../api/client'
import StatusBadge from '../components/StatusBadge'

export default function FinalReportPage({ workflowId }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    if (!workflowId) return
    api
      .getWorkflowReport(workflowId)
      .then(setData)
      .catch((e) => setError(e.message))
  }, [workflowId])

  if (!workflowId) {
    return <div className="bg-[#131722] border border-slate-800 rounded-xl p-8 text-center text-slate-400">Select or run a workflow first.</div>
  }

  if (error) {
    return <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-sm text-rose-300">{error}</div>
  }

  if (!data?.ready) {
    return (
      <div className="bg-[#131722] border border-slate-800 rounded-xl p-8 text-center text-slate-400">
        {data?.message || 'Generating final report...'}
      </div>
    )
  }

  const r = data.report

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">Final Explainable Audit Report</h2>
          <p className="text-sm text-slate-400 mt-1">
            Dataset: <strong className="text-slate-200">{r.dataset_name}</strong> · Target:{' '}
            <strong className="text-blue-300">{r.target_column}</strong> ({r.task_type})
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge status={r.final_status} />
          <a
            href={api.exportReportUrl(workflowId, 'json')}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#131722] border border-slate-700 text-xs text-slate-200 hover:bg-[#1b2030]"
          >
            <Download className="w-3.5 h-3.5" /> JSON
          </a>
          <a
            href={api.exportReportUrl(workflowId, 'csv')}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[#131722] border border-slate-700 text-xs text-slate-200 hover:bg-[#1b2030]"
          >
            <Download className="w-3.5 h-3.5" /> CSV
          </a>
          <a
            href={api.exportReportUrl(workflowId, 'pdf')}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-xs text-white font-medium"
          >
            <FileText className="w-3.5 h-3.5" /> Export PDF
          </a>
        </div>
      </div>

      <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5 space-y-2">
        <h3 className="text-sm font-semibold text-blue-300 uppercase tracking-wider">Executive Summary</h3>
        <p className="text-sm text-slate-200 leading-relaxed">{r.executive_summary}</p>
      </div>

      <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5 space-y-4">
        <h3 className="text-base font-semibold text-white">Explainable AI Breakdown (Per Issue)</h3>
        <div className="space-y-3">
          {(r.explainable_ai || []).map((item) => (
            <div key={item.issue_id} className="p-4 rounded-lg bg-[#0b1120] border border-slate-800 text-xs space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-sm text-white">{item.issue_name}</span>
                <span className="font-mono text-blue-300">{item.affected_column}</span>
              </div>
              <p><strong className="text-slate-400">What happened:</strong> <span className="text-slate-200">{item.what_happened}</span></p>
              <p><strong className="text-slate-400">What caused it:</strong> <span className="text-slate-200">{item.what_caused_it}</span></p>
              <p><strong className="text-slate-400">How repaired:</strong> <span className="text-emerald-300">{item.how_repaired}</span></p>
              <p><strong className="text-slate-400">Why chosen:</strong> <span className="text-slate-300">{item.why_chosen}</span></p>
            </div>
          ))}
        </div>
      </div>

      <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5 space-y-3">
        <h3 className="text-base font-semibold text-white">Agent Decision Audit Trail ({(r.audit_trail || []).length} events)</h3>
        <div className="max-h-60 overflow-y-auto space-y-1.5 font-mono text-xs">
          {(r.audit_trail || []).map((ev, idx) => (
            <div key={idx} className="p-2 rounded bg-[#0b1120] border border-slate-800/70 flex flex-wrap gap-2">
              <span className="text-slate-500">{new Date(ev.timestamp).toLocaleTimeString()}</span>
              <span className="text-violet-400">[{ev.agent}]</span>
              <span className="text-blue-300">{ev.action}:</span>
              <span className="text-slate-300">{ev.detail}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
