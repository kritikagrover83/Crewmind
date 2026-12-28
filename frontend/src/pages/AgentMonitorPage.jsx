import React, { useEffect, useState } from 'react'
import { Cpu, RefreshCw, Terminal } from 'lucide-react'
import { api } from '../api/client'
import StatusBadge from '../components/StatusBadge'

const AGENTS = [
  { key: 'manager_agent', label: '1. Manager Agent', desc: 'Orchestrates shared LangGraph state & baseline checkpoint' },
  { key: 'workflow_analyzer_agent', label: '2. Workflow Analyzer Agent', desc: 'Inspects schema, target column, and task type' },
  { key: 'detection_agent', label: '3. Detection Agent', desc: 'Runs Pandas, NumPy, SciPy & Deepchecks checks' },
  { key: 'research_rag_agent', label: '4. Research / RAG Agent', desc: 'Retrieves repair knowledge from local KB' },
  { key: 'diagnosis_agent', label: '5. Diagnosis Agent', desc: 'Separates root causes vs symptoms & builds plan' },
  { key: 'repair_agent', label: '6. Repair Agent', desc: 'Applies non-destructive repairs on isolated copy' },
  { key: 'validation_agent', label: '7. Validation Agent', desc: 'Verifies repair success & regression gates' },
  { key: 'recovery_agent', label: '8. Recovery Agent', desc: 'Restores checkpoints & switches fallback strategies' },
  { key: 'improvement_agent', label: '9. Improvement Agent', desc: 'Suggests preprocessing, CV & leakage improvements' },
  { key: 'report_agent', label: '10. Report Agent', desc: 'Trains ML evaluation & compiles audit report' },
]

export default function AgentMonitorPage({ workflowId, onStatusChange, onNavigate }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)

  const fetchLogs = async () => {
    if (!workflowId) return
    try {
      const res = await api.getWorkflowLogs(workflowId)
      setData(res)
      onStatusChange?.(res.status)
    } catch (e) {
      setError(e.message)
    }
  }

  useEffect(() => {
    fetchLogs()
    if (!workflowId) return
    const timer = setInterval(() => {
      fetchLogs()
    }, 1500)
    return () => clearInterval(timer)
  }, [workflowId])

  if (!workflowId) {
    return (
      <div className="bg-[#131722] border border-slate-800 rounded-xl p-8 text-center">
        <p className="text-slate-400">No active workflow selected. Upload a dataset or select one from History.</p>
      </div>
    )
  }

  const statuses = data?.agent_statuses || {}

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">LangGraph Agent Monitor</h2>
          <p className="text-sm text-slate-400 mt-1">
            Live execution status & backend audit logs for <span className="font-mono text-blue-300">{workflowId}</span>
          </p>
        </div>
        <div className="flex items-center gap-3">
          <StatusBadge status={data?.status || 'pending'} />
          {data?.status === 'awaiting_approval' && (
            <button
              onClick={() => onNavigate('diagnosis')}
              className="px-4 py-2 rounded-lg bg-violet-600 hover:bg-violet-500 text-white text-sm font-medium"
            >
              Review & Approve Repairs
            </button>
          )}
          <button
            onClick={fetchLogs}
            className="inline-flex items-center gap-2 px-3 py-2 rounded-lg bg-[#131722] border border-slate-700 text-sm text-slate-200 hover:bg-[#1b2030]"
          >
            <RefreshCw className="w-4 h-4" />
            Poll
          </button>
        </div>
      </div>

      {error && <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-sm text-rose-300">{error}</div>}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        {AGENTS.map((ag) => (
          <div
            key={ag.key}
            className="bg-[#131722] border border-slate-800/90 rounded-xl p-4 flex items-center justify-between gap-4"
          >
            <div className="flex items-start gap-3">
              <Cpu className="w-5 h-5 text-blue-400 mt-0.5 shrink-0" />
              <div>
                <p className="text-sm font-semibold text-white">{ag.label}</p>
                <p className="text-xs text-slate-400 mt-0.5">{ag.desc}</p>
              </div>
            </div>
            <StatusBadge status={statuses[ag.key] || 'pending'} />
          </div>
        ))}
      </div>

      <div className="bg-[#0b1120] border border-slate-800 rounded-xl p-5">
        <div className="flex items-center gap-2 mb-3">
          <Terminal className="w-4 h-4 text-violet-400" />
          <h3 className="text-sm font-semibold text-white">Real Backend Execution Logs ({data?.logs?.length || 0})</h3>
        </div>
        <div className="space-y-2 max-h-96 overflow-y-auto font-mono text-xs">
          {(data?.logs || []).map((log) => (
            <div key={log.id} className="p-2.5 rounded-lg bg-[#131722] border border-slate-800/80 flex flex-wrap gap-2">
              <span className="text-slate-500">{new Date(log.timestamp).toLocaleTimeString()}</span>
              <span className="text-blue-400 font-semibold">[{log.agent_name}]</span>
              <span className={log.level === 'ERROR' ? 'text-rose-400' : log.level === 'WARNING' ? 'text-amber-300' : 'text-slate-200'}>
                {log.message}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
