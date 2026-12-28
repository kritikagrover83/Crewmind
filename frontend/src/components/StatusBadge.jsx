import React from 'react'

const STYLES = {
  completed: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  passed: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  applied: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  running: 'bg-blue-500/15 text-blue-300 border-blue-500/30 animate-pulse',
  retrying: 'bg-amber-500/15 text-amber-300 border-amber-500/30 animate-pulse',
  awaiting_approval: 'bg-violet-500/15 text-violet-300 border-violet-500/30',
  completed_with_warnings: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  pending: 'bg-slate-700/40 text-slate-300 border-slate-600/40',
  failed: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  critical: 'bg-rose-500/20 text-rose-300 border-rose-500/40',
  high: 'bg-orange-500/15 text-orange-300 border-orange-500/30',
  medium: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
  low: 'bg-sky-500/15 text-sky-300 border-sky-500/30',
}

export default function StatusBadge({ status, label }) {
  const key = String(status || 'pending').toLowerCase()
  const cls = STYLES[key] || STYLES.pending
  const text = label || String(status || 'pending').replaceAll('_', ' ')
  return (
    <span className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium border capitalize ${cls}`}>
      {text}
    </span>
  )
}
