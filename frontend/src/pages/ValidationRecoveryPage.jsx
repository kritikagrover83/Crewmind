import React, { useEffect, useState } from 'react'
import { CheckCircle2, RotateCcw, ShieldAlert, XCircle } from 'lucide-react'
import { api } from '../api/client'
import StatusBadge from '../components/StatusBadge'

export default function ValidationRecoveryPage({ workflowId }) {
  const [data, setData] = useState(null)
  const [msg, setMsg] = useState(null)
  const [error, setError] = useState(null)

  const load = async () => {
    if (!workflowId) return
    try {
      const res = await api.getWorkflowValidation(workflowId)
      setData(res)
    } catch (e) {
      setError(e.message)
    }
  }

  useEffect(() => {
    load()
  }, [workflowId])

  const handleRollback = async (cpId) => {
    setMsg(null)
    setError(null)
    try {
      const res = await api.rollbackWorkflow(workflowId, cpId)
      setMsg(`Rolled back to checkpoint ${res.restored_checkpoint.label} (Quality Score: ${res.quality_score}).`)
      load()
    } catch (e) {
      setError(e.message)
    }
  }

  if (!workflowId) {
    return <div className="bg-[#131722] border border-slate-800 rounded-xl p-8 text-center text-slate-400">Select or run a workflow first.</div>
  }

  const val = data?.validation || {}
  const passedChecks = val.passed_checks || []
  const failedChecks = val.failed_checks || []
  const recovery = data?.recovery_attempts || []
  const remaining = val.remaining_issues || []
  const checkpoints = data?.checkpoints || []

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">Validation & Recovery</h2>
          <p className="text-sm text-slate-400 mt-1">
            Post-repair validation gates, automated recovery retry history, remaining advisory issues, and safe rollback checkpoints.
          </p>
        </div>
        <StatusBadge status={val.passed ? 'passed' : 'failed'} label={val.passed ? 'Validation Passed' : 'Validation Pending / Failed'} />
      </div>

      {msg && <div className="p-4 rounded-xl bg-emerald-500/10 border border-emerald-500/30 text-sm text-emerald-300">{msg}</div>}
      {error && <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-sm text-rose-300">{error}</div>}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5 space-y-3">
          <h3 className="text-base font-semibold text-emerald-300">Passed Validation Checks ({passedChecks.length})</h3>
          {passedChecks.map((c, idx) => (
            <div key={idx} className="p-3 rounded-lg bg-[#0b1120] border border-slate-800 flex items-start gap-2.5 text-xs">
              <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
              <div>
                <p className="font-semibold text-slate-200">{c.check}</p>
                <p className="text-slate-400 mt-0.5">{c.detail}</p>
              </div>
            </div>
          ))}
        </div>

        <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5 space-y-3">
          <h3 className="text-base font-semibold text-rose-300">Failed Validation Checks ({failedChecks.length})</h3>
          {failedChecks.length > 0 ? (
            failedChecks.map((c, idx) => (
              <div key={idx} className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/25 flex items-start gap-2.5 text-xs">
                <XCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
                <div>
                  <p className="font-semibold text-rose-200">{c.check}</p>
                  <p className="text-rose-300/80 mt-0.5">{c.detail}</p>
                </div>
              </div>
            ))
          ) : (
            <p className="text-sm text-slate-500">Zero failed validation checks.</p>
          )}
        </div>
      </div>

      <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5 space-y-3">
        <h3 className="text-base font-semibold text-white">
          Recovery Agent Retry History ({data?.retry_count ?? 0} / {data?.max_retries ?? 2} retries)
        </h3>
        {recovery.length > 0 ? (
          recovery.map((r, idx) => (
            <div key={idx} className="p-4 rounded-lg bg-[#0b1120] border border-amber-500/30 text-xs space-y-1.5">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-amber-300">Retry #{r.retry_number}</span>
                <span className="text-slate-500 font-mono">{r.restored_checkpoint}</span>
              </div>
              <p className="text-slate-200">{r.action}</p>
              {r.strategy_switches?.length > 0 && (
                <p className="text-slate-400 font-mono">Switches: {r.strategy_switches.join(' | ')}</p>
              )}
            </div>
          ))
        ) : (
          <p className="text-sm text-slate-500">Primary repair attempt passed without requiring recovery retries.</p>
        )}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5 space-y-3">
          <h3 className="text-base font-semibold text-white">Safe Rollback Checkpoints ({checkpoints.length})</h3>
          {checkpoints.map((cp) => (
            <div key={cp.checkpoint_id} className="p-3 rounded-lg bg-[#0b1120] border border-slate-800 flex items-center justify-between gap-3 text-xs">
              <div>
                <p className="font-semibold text-slate-200">{cp.label}</p>
                <p className="text-slate-400 font-mono">
                  {cp.checkpoint_id} · Quality: {cp.quality_score ?? '—'}
                </p>
              </div>
              <button
                onClick={() => handleRollback(cp.checkpoint_id)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Restore
              </button>
            </div>
          ))}
        </div>

        <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5 space-y-3">
          <h3 className="text-base font-semibold text-white">Remaining Advisory / Unrepaired Issues ({remaining.length})</h3>
          {remaining.length > 0 ? (
            remaining.map((iss) => (
              <div key={iss.issue_id} className="p-3 rounded-lg bg-[#0b1120] border border-slate-800 text-xs space-y-1">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-amber-300 flex items-center gap-1.5">
                    <ShieldAlert className="w-3.5 h-3.5" />
                    {iss.issue_name}
                  </span>
                  <StatusBadge status={iss.severity} />
                </div>
                <p className="text-slate-400">{iss.explanation}</p>
              </div>
            ))
          ) : (
            <p className="text-sm text-emerald-400">Zero remaining issues detected after repair!</p>
          )}
        </div>
      </div>
    </div>
  )
}
