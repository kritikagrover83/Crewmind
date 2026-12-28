import React, { useState } from 'react'
import Sidebar from './components/Sidebar'
import DashboardPage from './pages/DashboardPage'
import DatasetUploadPage from './pages/DatasetUploadPage'
import AgentMonitorPage from './pages/AgentMonitorPage'
import IssueDetectionPage from './pages/IssueDetectionPage'
import DiagnosisRepairPage from './pages/DiagnosisRepairPage'
import DatasetComparisonPage from './pages/DatasetComparisonPage'
import ValidationRecoveryPage from './pages/ValidationRecoveryPage'
import ImprovementPage from './pages/ImprovementPage'
import FinalReportPage from './pages/FinalReportPage'
import HistoryPage from './pages/HistoryPage'

export default function App() {
  const [activePage, setActivePage] = useState('dashboard')
  const [activeWorkflowId, setActiveWorkflowId] = useState(null)
  const [workflowStatus, setWorkflowStatus] = useState(null)

  const handleWorkflowStarted = (wfId) => {
    setActiveWorkflowId(wfId)
    setWorkflowStatus('running')
    setActivePage('monitor')
  }

  const renderPage = () => {
    switch (activePage) {
      case 'dashboard':
        return <DashboardPage onSelectWorkflow={setActiveWorkflowId} onNavigate={setActivePage} />
      case 'upload':
        return <DatasetUploadPage onWorkflowStarted={handleWorkflowStarted} />
      case 'monitor':
        return (
          <AgentMonitorPage
            workflowId={activeWorkflowId}
            onStatusChange={setWorkflowStatus}
            onNavigate={setActivePage}
          />
        )
      case 'issues':
        return <IssueDetectionPage workflowId={activeWorkflowId} />
      case 'diagnosis':
        return (
          <DiagnosisRepairPage
            workflowId={activeWorkflowId}
            onStatusChange={setWorkflowStatus}
            onNavigate={setActivePage}
          />
        )
      case 'comparison':
        return <DatasetComparisonPage workflowId={activeWorkflowId} />
      case 'validation':
        return <ValidationRecoveryPage workflowId={activeWorkflowId} />
      case 'improvement':
        return <ImprovementPage workflowId={activeWorkflowId} />
      case 'report':
        return <FinalReportPage workflowId={activeWorkflowId} />
      case 'history':
        return <HistoryPage onSelectWorkflow={setActiveWorkflowId} onNavigate={setActivePage} />
      default:
        return <DashboardPage onSelectWorkflow={setActiveWorkflowId} onNavigate={setActivePage} />
    }
  }

  return (
    <div className="min-h-screen flex bg-[#070b14] text-slate-100">
      <Sidebar
        activePage={activePage}
        onNavigate={setActivePage}
        activeWorkflowId={activeWorkflowId}
        workflowStatus={workflowStatus}
      />
      <main className="flex-1 p-6 lg:p-8 overflow-y-auto">
        <div className="max-w-7xl mx-auto">{renderPage()}</div>
      </main>
    </div>
  )
}
