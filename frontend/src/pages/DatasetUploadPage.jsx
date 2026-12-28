import React, { useState } from 'react'
import { Database, Play, Sparkles, UploadCloud } from 'lucide-react'
import { api } from '../api/client'
import StatusBadge from '../components/StatusBadge'

export default function DatasetUploadPage({ onWorkflowStarted }) {
  const [dataset, setDataset] = useState(null)
  const [targetCol, setTargetCol] = useState('')
  const [requireApproval, setRequireApproval] = useState(false)
  const [maxRetries, setMaxRetries] = useState(2)
  const [forceRecoveryTest, setForceRecoveryTest] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const [loading, setLoading] = useState(false)
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState(null)

  const handleFile = async (file) => {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const res = await api.uploadDataset(file)
      setDataset(res)
      setTargetCol(res.suggested_target || '')
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  const handleDemo = async () => {
    setLoading(true)
    setError(null)
    try {
      const res = await api.loadDemoDataset()
      setDataset(res)
      setTargetCol(res.suggested_target || 'sale_price')
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  const handleTargetChange = async (newTarget) => {
    setTargetCol(newTarget)
    if (!dataset) return
    try {
      const res = await api.getDatasetProfile(dataset.dataset_id, newTarget)
      setDataset((prev) => ({ ...prev, profile: res.profile, task_type: res.profile.task_type }))
    } catch {
      // keep existing profile if quick refresh fails
    }
  }

  const handleStartWorkflow = async () => {
    if (!dataset) return
    setStarting(true)
    setError(null)
    try {
      const res = await api.startWorkflow({
        dataset_id: dataset.dataset_id,
        target_column: targetCol || null,
        require_approval: requireApproval,
        max_retries: Number(maxRetries),
        force_recovery_test: forceRecoveryTest,
      })
      onWorkflowStarted(res.workflow_id)
    } catch (e) {
      setError(e.message)
    } finally {
      setStarting(false)
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold text-white">Dataset Upload & Profiling</h2>
          <p className="text-sm text-slate-400 mt-1">
            Upload a CSV or Excel dataset, or load the built-in Housing Demo Dataset with tracked injected defects.
          </p>
        </div>
        <button
          onClick={handleDemo}
          disabled={loading}
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-violet-600/20 border border-violet-500/40 text-violet-200 text-sm font-medium hover:bg-violet-600/30 disabled:opacity-50"
        >
          <Sparkles className="w-4 h-4" />
          Load Built-In Housing Demo
        </button>
      </div>

      {error && (
        <div className="p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 text-sm text-rose-300">{error}</div>
      )}

      <div
        onDragOver={(e) => {
          e.preventDefault()
          setDragOver(true)
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragOver(false)
          handleFile(e.dataTransfer.files?.[0])
        }}
        className={`border-2 border-dashed rounded-xl p-8 text-center transition-colors ${
          dragOver ? 'border-blue-400 bg-blue-500/10' : 'border-slate-700 bg-[#131722] hover:border-slate-600'
        }`}
      >
        <UploadCloud className="w-10 h-10 text-blue-400 mx-auto mb-3" />
        <p className="text-sm font-medium text-slate-200">
          {loading ? 'Loading and profiling dataset...' : 'Drag and drop your CSV or Excel (.xlsx/.xls) dataset here'}
        </p>
        <p className="text-xs text-slate-500 mt-1">Max file size 25 MB. Original files remain strictly immutable.</p>
        <label className="mt-4 inline-flex items-center px-4 py-2 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm font-medium cursor-pointer">
          Browse File
          <input
            type="file"
            accept=".csv,.xlsx,.xls"
            className="hidden"
            onChange={(e) => handleFile(e.target.files?.[0])}
          />
        </label>
      </div>

      {dataset && (
        <div className="space-y-6">
          <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-3">
                <Database className="w-5 h-5 text-blue-400" />
                <div>
                  <h3 className="text-base font-semibold text-white">{dataset.filename}</h3>
                  <p className="text-xs text-slate-400">
                    {dataset.rows} rows × {dataset.columns} columns · Baseline Quality Score:{' '}
                    <span className="text-amber-300 font-semibold">{dataset.profile.quality_score}/100</span>
                  </p>
                </div>
              </div>
              {dataset.is_demo && <StatusBadge status="awaiting_approval" label="Demo Dataset (Injected Issues Tracked)" />}
            </div>

            <div className="grid grid-cols-1 md:grid-cols-4 gap-4 pt-2 border-t border-slate-800">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Target Column</label>
                <select
                  value={targetCol}
                  onChange={(e) => handleTargetChange(e.target.value)}
                  className="w-full bg-[#0b1120] border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-100"
                >
                  {dataset.column_names.map((col) => (
                    <option key={col} value={col}>
                      {col} ({dataset.dtypes[col]})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Detected Task Type</label>
                <div className="bg-[#0b1120] border border-slate-800 rounded-lg px-3 py-2 text-sm text-blue-300 capitalize">
                  {dataset.task_type}
                </div>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Max Recovery Retries</label>
                <input
                  type="number"
                  min={0}
                  max={5}
                  value={maxRetries}
                  onChange={(e) => setMaxRetries(e.target.value)}
                  className="w-full bg-[#0b1120] border border-slate-700 rounded-lg px-3 py-2 text-sm text-slate-100"
                />
              </div>
              <div className="flex flex-col justify-end gap-2">
                <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={requireApproval}
                    onChange={(e) => setRequireApproval(e.target.checked)}
                    className="rounded border-slate-600 bg-[#0b1120]"
                  />
                  Require Human Approval before Repair
                </label>
                <label className="inline-flex items-center gap-2 text-xs text-slate-400 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={forceRecoveryTest}
                    onChange={(e) => setForceRecoveryTest(e.target.checked)}
                    className="rounded border-slate-600 bg-[#0b1120]"
                  />
                  Exercise Recovery Loop (Test Rollback)
                </label>
              </div>
            </div>

            <div className="flex justify-end pt-2">
              <button
                onClick={handleStartWorkflow}
                disabled={starting}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-gradient-to-r from-blue-600 to-violet-600 text-white text-sm font-semibold hover:opacity-95 disabled:opacity-50 shadow-lg shadow-blue-600/20"
              >
                <Play className="w-4 h-4" />
                {starting ? 'Starting LangGraph Pipeline...' : 'Start Crewmind Workflow'}
              </button>
            </div>
          </div>

          {dataset.injected_manifest && (
            <div className="bg-[#131722] border border-violet-500/30 rounded-xl p-5">
              <h3 className="text-sm font-semibold text-violet-300 mb-3">
                Demo Ground-Truth: Intentionally Injected Issues vs. Natural Data Variance
              </h3>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {dataset.injected_manifest.map((item, idx) => (
                  <div key={idx} className="p-3 rounded-lg bg-[#0b1120] border border-slate-800 text-xs">
                    <div className="flex items-center justify-between mb-1">
                      <span className="font-semibold text-slate-200">{item.category}</span>
                      <span className="text-violet-400 font-mono">{item.column} ({item.count})</span>
                    </div>
                    <p className="text-slate-400">{item.description}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5">
            <h3 className="text-sm font-semibold text-white mb-3">Column Schema & Data Types</h3>
            <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
              {dataset.profile.columns_info.map((c) => (
                <div key={c.name} className="p-3 rounded-lg bg-[#0b1120] border border-slate-800">
                  <p className="text-xs font-semibold text-slate-200 truncate">{c.name}</p>
                  <p className="text-[11px] font-mono text-blue-400 mt-0.5">{c.dtype}</p>
                  <p className="text-[11px] text-slate-400 mt-1">
                    Missing: {c.missing_count} ({c.missing_pct}%) · Unique: {c.unique_count}
                  </p>
                </div>
              ))}
            </div>
          </div>

          <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5">
            <h3 className="text-sm font-semibold text-white mb-3">Dataset Preview (First 15 Rows)</h3>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="text-slate-400 border-b border-slate-800 uppercase">
                  <tr>
                    {dataset.column_names.map((col) => (
                      <th key={col} className="py-2 pr-4 whitespace-nowrap">{col}</th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {dataset.preview.map((row, idx) => (
                    <tr key={idx} className="hover:bg-[#1b2030]/50">
                      {dataset.column_names.map((col) => (
                        <td key={col} className="py-2 pr-4 whitespace-nowrap text-slate-300">
                          {row[col] === null || row[col] === undefined ? (
                            <span className="text-rose-400 italic">NULL</span>
                          ) : (
                            String(row[col])
                          )}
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
