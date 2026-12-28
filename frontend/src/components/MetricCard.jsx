import React from 'react'

export default function MetricCard({ title, value, subtitle, icon: Icon, accent = 'blue' }) {
  const accentMap = {
    blue: 'from-blue-500/20 to-blue-600/5 border-blue-500/25 text-blue-400',
    violet: 'from-violet-500/20 to-violet-600/5 border-violet-500/25 text-violet-400',
    emerald: 'from-emerald-500/20 to-emerald-600/5 border-emerald-500/25 text-emerald-400',
    amber: 'from-amber-500/20 to-amber-600/5 border-amber-500/25 text-amber-400',
  }

  return (
    <div className="bg-[#131722] border border-slate-800/90 rounded-xl p-5 shadow-lg hover:border-slate-700 transition-colors">
      <div className="flex items-start justify-between">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">{title}</p>
          <p className="mt-2 text-2xl font-bold text-slate-100">{value ?? '—'}</p>
          {subtitle && <p className="mt-1 text-xs text-slate-400">{subtitle}</p>}
        </div>
        {Icon && (
          <div className={`p-2.5 rounded-lg bg-gradient-to-br border ${accentMap[accent] || accentMap.blue}`}>
            <Icon className="w-5 h-5" />
          </div>
        )}
      </div>
    </div>
  )
}
