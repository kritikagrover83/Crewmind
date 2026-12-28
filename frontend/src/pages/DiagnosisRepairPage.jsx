import React, { useEffect, useState } from 'react'
import { Check, Play, Wrench } from 'lucide-react'
import { api } from '../api/client'
import StatusBadge from '../components/StatusBadge'

export default function DiagnosisRepairPage({ workflowId, onStatusChange, onNavigate }) {
  const [data, setData] = useState(null)
  const [selectedIds, setSelectedIds] = useState({})
  const [overrides, setOverrides] = useState({})
  const [submitting, setSubmitting] = useState(false)
  const [error, setError] = useState(null)

  const load = async () => {
    if (!workflowId) return
    try {
      const res = await api.getWorkflowDiagnosis(workflowId)
      setData(res)
      onStatusChange?.(res.status)
      const initSel = {}
      ;(res.repair_plan || []).forEach((item) => {
        initSel[item.issue_id] = item.approved
      })
      setSelectedIds(initSel)
    } catch (e) {
      setError(e.message)
    }
  }

  useEffect(() => {
    load()
  }, [workflowId])

  const handleApproveAndRun = async () => {
    setSubmitting(true)
    setError(null)
    try {
      const approved_issue_ids = Object.entries(selectedIds)
        .filter(([, v]) => v)
        .map(([k]) => k)
      await api.approveWorkflow(workflowId, {
        approve_all: false,
        approved_issue_ids,
        strategy_overrides: overrides,
      })
      onNavigate('monitor')
    } catch (e) {
      setError(e.message)
    } finally {
      setSubmitting(false)
    }
  }

  if (!workflowId) {
    return <div className="bg-[#131722] border border-slate-800 rounded-xl p-8 text-center text-slate-400">Select or run a workflow first.</div>
  }

  const repairMap = Object.fromEntries((data?.repairs || []).map((r) => [r.issue_id, r]))
  const planMap = Object.fromEntries((data?.repair_plan || []).map((p) => [p.issue_id, p]))
  const awaitingApproval = data?.status === 'awaiting_approval'

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">Diagnosis & Automatic Repair</h2>
          <p className="text-sm text-slate-400 mt-1">
            Root-cause analysis, RAG-retrieved repair rationale, evidence-based confidence, and repair execution status.
          </p>
        </div>
        {awaitingApproval && (
          <button
            onClick={handleApproveAndRun}
            disabled={submitting}
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-gradient-to-r from-violet-600 to-blue-600 text-white text-sm font-semibold hover:opacity-95"
          >
            <Play className="w-4 h-4" />
            {submitting ? 'Resuming...' : 'Approve & Execute Selected Repairs'}
          </button>
        )}
      </div>

      {awaitingApproval && (
        <div className="p-4 rounded-xl bg-violet-500/10 border border-violet-500/30 text-sm text-violet-200">
          Human Approval Gate active: review the proposed strategies below, adjust selections if needed, and click{' '}
          <strong>Approve & Execute Selected Repairs</strong>.
        </div>
      )}

      {error && <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-sm text-rose-300">{error}</div>}

      <div className="space-y-4">
        {(data?.diagnosis || []).map((diag) => {
          const rep = repairMap[diag.issue_id]
          const plan = planMap[diag.issue_id]
          const rag = (data?.rag_matches || {})[diag.issue_id]?.[0]
          return (
            <div key={diag.issue_id} className="bg-[#131722] border border-slate-800/90 rounded-xl p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2.5">
                  {awaitingApproval && plan?.auto_repairable && (
                    <input
                      type="checkbox"
                      checked={Boolean(selectedIds[diag.issue_id])}
                      onChange={(e) => setSelectedIds((s) => ({ ...s, [diag.issue_id]: e.target.checked }))}
                      className="rounded border-slate-600 bg-[#0b1120]"
                    />
                  )}
                  <Wrench className="w-4 h-4 text-violet-400" />
                  <h3 className="text-base font-semibold text-white">{diag.issue_name}</h3>
                </div>
                <div className="flex items-center gap-2">
                  <span className="px-2.5 py-0.5 rounded bg-slate-800 text-xs font-mono text-blue-300">
                    Confidence: {Math.round((diag.confidence?.score || 0) * 100)}% ({diag.confidence?.level})
                  </span>
                  {rep ? <StatusBadge status={rep.status} /> : <StatusBadge status="pending" label="Planned" />}
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-3 text-xs">
                <div className="p-3 rounded-lg bg-[#0b1120] border border-slate-800">
                  <p className="text-slate-400 uppercase font-semibold mb-1">Root Cause & Symptom Separation</p>
                  <p className="text-slate-200">{diag.root_cause}</p>
                  <p className="text-slate-400 mt-1">{diag.symptom_vs_cause}</p>
                </div>
                <div className="p-3 rounded-lg bg-[#0b1120] border border-slate-800">
                  <p className="text-slate-400 uppercase font-semibold mb-1">
                    Selected Strategy {rag ? `(${rag.kb_id}: ${rag.title})` : ''}
                  </p>
                  {awaitingApproval && plan?.auto_repairable ? (
                    <select
                      value={overrides[diag.issue_id] || diag.selected_strategy}
                      onChange={(e) => setOverrides((o) => ({ ...o, [diag.issue_id]: e.target.value }))}
                      className="mb-1.5 bg-[#131722] border border-slate-700 rounded px-2 py-1 text-xs text-blue-300"
                    >
                      <option value={diag.selected_strategy}>Primary: {diag.selected_strategy}</option>
                      {diag.alternative_strategy && diag.alternative_strategy !== diag.selected_strategy && (
                        <option value={diag.alternative_strategy}>Alternative: {diag.alternative_strategy}</option>
                      )}
                    </select>
                  ) : (
                    <p className="font-mono text-blue-300 font-semibold">{diag.selected_strategy}</p>
                  )}
                  <p className="text-slate-300 mt-1">{diag.rationale}</p>
                </div>
              </div>

              {rep && (
                <div className="p-3 rounded-lg bg-emerald-500/5 border border-emerald-500/20 text-xs flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 text-emerald-300">
                    <Check className="w-4 h-4 shrink-0" />
                    <span>{rep.summary}</span>
                  </div>
                  <span className="font-mono text-slate-400">Modified: {rep.rows_modified} records</span>
                </div>
              )}
            </div>
          )
        })}
      </div>
    </div>
  )
}
