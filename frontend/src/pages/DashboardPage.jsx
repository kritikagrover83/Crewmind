import React, { useEffect, useState } from 'react'
import { Activity, AlertTriangle, CheckCircle2, Layers, RefreshCw, ShieldCheck, Wrench } from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from 'recharts'
import { api } from '../api/client'
import MetricCard from '../components/MetricCard'
import StatusBadge from '../components/StatusBadge'

export default function DashboardPage({ onSelectWorkflow, onNavigate }) {
  const [overview, setOverview] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  const load = async () => {
    setLoading(true)
    setError(null)
    try {
      const data = await api.dashboardOverview()
      setOverview(data)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    load()
  }, [])

  const chartData = (overview?.recent_executions || [])
    .slice()
    .reverse()
    .map((ex) => ({
      name: ex.dataset_name.slice(0, 14),
      Before: ex.quality_before ?? 0,
      After: ex.quality_after ?? 0,
    }))

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">Crewmind Command Dashboard</h2>
          <p className="text-sm text-slate-400 mt-1">
            Agentic AI-Based ML Workflow Bug Detection, Diagnosis, Automatic Repair & Validation System
          </p>
        </div>
        <div className="flex items-center gap-3">
          <button
            onClick={load}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-[#131722] border border-slate-700 text-sm text-slate-200 hover:bg-[#1b2030]"
          >
            <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          <button
            onClick={() => onNavigate('upload')}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-gradient-to-r from-blue-600 to-violet-600 text-sm font-medium text-white hover:opacity-95 shadow-lg shadow-blue-600/20"
          >
            New Workflow
          </button>
        </div>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-sm text-rose-300">
          Backend connection error: {error}
        </div>
      )}

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          title="Total Workflows"
          value={overview?.total_workflows ?? 0}
          subtitle={`${overview?.total_datasets ?? 0} datasets registered`}
          icon={Layers}
          accent="blue"
        />
        <MetricCard
          title="Issues Detected"
          value={overview?.issues_detected ?? 0}
          subtitle="Across Pandas, NumPy & Deepchecks"
          icon={AlertTriangle}
          accent="amber"
        />
        <MetricCard
          title="Issues Repaired"
          value={overview?.issues_repaired ?? 0}
          subtitle="Non-destructive audited fixes"
          icon={Wrench}
          accent="violet"
        />
        <MetricCard
          title="Validation Success"
          value={`${overview?.validation_success_rate ?? 0}%`}
          subtitle={
            overview?.avg_quality_after != null
              ? `Avg Quality: ${overview.avg_quality_before ?? '—'} → ${overview.avg_quality_after}`
              : 'Run a workflow to measure quality'
          }
          icon={ShieldCheck}
          accent="emerald"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 bg-[#131722] border border-slate-800/90 rounded-xl p-5">
          <div className="flex items-center justify-between mb-4">
            <div>
              <h3 className="text-base font-semibold text-white">Dataset Quality Summary (Before vs. After)</h3>
              <p className="text-xs text-slate-400">Real computed Data Quality Scores across recent runs</p>
            </div>
            <Activity className="w-4 h-4 text-blue-400" />
          </div>
          {chartData.length > 0 ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                  <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                  <YAxis domain={[0, 100]} stroke="#94a3b8" fontSize={12} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#0b1120', borderColor: '#334155', borderRadius: '8px' }}
                  />
                  <Bar dataKey="Before" fill="#6366f1" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="After" fill="#10b981" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="h-64 flex flex-col items-center justify-center text-slate-500 text-sm">
              <p>No workflow executions recorded yet.</p>
              <button
                onClick={() => onNavigate('upload')}
                className="mt-3 text-blue-400 hover:text-blue-300 underline"
              >
                Load the built-in Housing Demo Dataset to get started
              </button>
            </div>
          )}
        </div>

        <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5">
          <h3 className="text-base font-semibold text-white mb-2">10-Agent LangGraph Architecture</h3>
          <p className="text-xs text-slate-400 mb-4">
            Stateful closed-loop pipeline with RAG retrieval, checkpointed repair, validation gates, and automated recovery.
          </p>
          <ul className="space-y-2 text-xs text-slate-300">
            {[
              '1. Manager Agent — Orchestration & Checkpoints',
              '2. Workflow Analyzer — Schema & Task Inference',
              '3. Detection Agent — Pandas, NumPy & Deepchecks',
              '4. Research / RAG Agent — Local Repair KB',
              '5. Diagnosis Agent — Root Cause & Strategy',
              '6. Repair Agent — Isolated Copy Execution',
              '7. Validation Agent — Quality & Regression Gates',
              '8. Recovery Agent — Rollback & Retry Loop',
              '9. Improvement Agent — Pipeline Recommendations',
              '10. Report Agent — ML Eval & Audit Export',
            ].map((step) => (
              <li key={step} className="flex items-center gap-2 py-1 border-b border-slate-800/60 last:border-0">
                <CheckCircle2 className="w-3.5 h-3.5 text-violet-400 shrink-0" />
                <span>{step}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5">
        <h3 className="text-base font-semibold text-white mb-4">Recent Executions</h3>
        {overview?.recent_executions?.length ? (
          <div className="overflow-x-auto">
            <table className="w-full text-sm text-left">
              <thead className="text-xs uppercase text-slate-400 border-b border-slate-800">
                <tr>
                  <th className="py-2.5 pr-4">Workflow</th>
                  <th className="py-2.5 pr-4">Dataset</th>
                  <th className="py-2.5 pr-4">Task</th>
                  <th className="py-2.5 pr-4">Issues (Det / Rep)</th>
                  <th className="py-2.5 pr-4">Quality</th>
                  <th className="py-2.5 pr-4">Status</th>
                  <th className="py-2.5">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {overview.recent_executions.map((ex) => (
                  <tr key={ex.workflow_id} className="hover:bg-[#1b2030]/60">
                    <td className="py-3 pr-4 font-mono text-xs text-blue-300">{ex.workflow_id}</td>
                    <td className="py-3 pr-4 text-slate-200">{ex.dataset_name}</td>
                    <td className="py-3 pr-4 text-slate-400 capitalize">{ex.task_type || '—'}</td>
                    <td className="py-3 pr-4 text-slate-300">
                      {ex.issues_detected} / {ex.issues_repaired}
                    </td>
                    <td className="py-3 pr-4 text-slate-300">
                      {ex.quality_before ?? '—'} → <span className="text-emerald-400 font-medium">{ex.quality_after ?? '—'}</span>
                    </td>
                    <td className="py-3 pr-4">
                      <StatusBadge status={ex.status} />
                    </td>
                    <td className="py-3">
                      <button
                        onClick={() => {
                          onSelectWorkflow(ex.workflow_id)
                          onNavigate('monitor')
                        }}
                        className="text-xs text-blue-400 hover:text-blue-300 font-medium"
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <p className="text-sm text-slate-500">No executions yet.</p>
        )}
      </div>
    </div>
  )
}
