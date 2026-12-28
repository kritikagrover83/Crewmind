import React from 'react'
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Cpu,
  FileText,
  History,
  LayoutDashboard,
  Sparkles,
  UploadCloud,
  Wrench,
} from 'lucide-react'

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'upload', label: 'Dataset Upload', icon: UploadCloud },
  { id: 'monitor', label: 'Agent Monitor', icon: Cpu },
  { id: 'issues', label: 'Issue Detection', icon: AlertTriangle },
  { id: 'diagnosis', label: 'Diagnosis & Repair', icon: Wrench },
  { id: 'comparison', label: 'Dataset Comparison', icon: BarChart3 },
  { id: 'validation', label: 'Validation & Recovery', icon: CheckCircle2 },
  { id: 'improvement', label: 'Improvement', icon: Sparkles },
  { id: 'report', label: 'Final Report', icon: FileText },
  { id: 'history', label: 'History', icon: History },
]

export default function Sidebar({ activePage, onNavigate, activeWorkflowId, workflowStatus }) {
  return (
    <aside className="w-64 shrink-0 bg-[#0b1120] border-r border-slate-800/90 flex flex-col min-h-screen">
      <div className="p-5 border-b border-slate-800/90">
        <div className="flex items-center gap-2.5">
          <div className="w-9 h-9 rounded-lg bg-gradient-to-br from-blue-500 to-violet-600 flex items-center justify-center shadow-lg shadow-blue-500/20">
            <Activity className="w-5 h-5 text-white" />
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-tight text-white">
              Crew<span className="text-violet-400">mind</span>
            </h1>
            <p className="text-[11px] text-slate-400">LangGraph ML Repair</p>
          </div>
        </div>
      </div>

      <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon
          const active = activePage === item.id
          return (
            <button
              key={item.id}
              onClick={() => onNavigate(item.id)}
              className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all ${
                active
                  ? 'bg-gradient-to-r from-blue-600/25 to-violet-600/20 text-white border border-blue-500/30 shadow-sm'
                  : 'text-slate-400 hover:text-slate-200 hover:bg-[#131722]'
              }`}
            >
              <Icon className={`w-4 h-4 ${active ? 'text-blue-400' : 'text-slate-500'}`} />
              <span>{item.label}</span>
            </button>
          )
        })}
      </nav>

      <div className="p-4 border-t border-slate-800/90 bg-[#0d1324]">
        <p className="text-[11px] uppercase tracking-wider text-slate-500 font-semibold">Active Workflow</p>
        {activeWorkflowId ? (
          <div className="mt-1.5 space-y-1">
            <p className="text-xs font-mono text-blue-300 truncate">{activeWorkflowId}</p>
            <p className="text-xs text-slate-400 capitalize">
              Status: <span className="text-slate-200 font-medium">{String(workflowStatus || 'unknown').replaceAll('_', ' ')}</span>
            </p>
          </div>
        ) : (
          <p className="mt-1 text-xs text-slate-500">No workflow selected</p>
        )}
      </div>
    </aside>
  )
}
