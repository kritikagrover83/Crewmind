const API_BASE = import.meta.env.VITE_API_BASE || '/api'

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options)
  if (!res.ok) {
    let detail = `Request failed (${res.status})`
    try {
      const body = await res.json()
      detail = body.detail || detail
    } catch {
      // ignore json parse error
    }
    throw new Error(detail)
  }
  return res.json()
}

export const api = {
  health: () => request('/health'),
  dashboardOverview: () => request('/dashboard/overview'),

  uploadDataset: (file, targetColumn) => {
    const form = new FormData()
    form.append('file', file)
    const q = targetColumn ? `?target_column=${encodeURIComponent(targetColumn)}` : ''
    return request(`/datasets/upload${q}`, { method: 'POST', body: form })
  },

  loadDemoDataset: () => request('/datasets/demo', { method: 'POST' }),

  getDatasetProfile: (datasetId, targetColumn) => {
    const q = targetColumn ? `?target_column=${encodeURIComponent(targetColumn)}` : ''
    return request(`/datasets/${datasetId}/profile${q}`)
  },

  startWorkflow: (payload) =>
    request('/workflows/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  approveWorkflow: (workflowId, payload) =>
    request(`/workflows/${workflowId}/approve`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  rollbackWorkflow: (workflowId, checkpointId) =>
    request(`/workflows/${workflowId}/rollback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ checkpoint_id: checkpointId }),
    }),

  listWorkflows: () => request('/workflows'),
  getWorkflowStatus: (workflowId) => request(`/workflows/${workflowId}/status`),
  getWorkflowLogs: (workflowId) => request(`/workflows/${workflowId}/logs`),
  getWorkflowIssues: (workflowId) => request(`/workflows/${workflowId}/issues`),
  getWorkflowDiagnosis: (workflowId) => request(`/workflows/${workflowId}/diagnosis`),
  getWorkflowRepairs: (workflowId) => request(`/workflows/${workflowId}/repairs`),
  getWorkflowValidation: (workflowId) => request(`/workflows/${workflowId}/validation`),
  getWorkflowImprovements: (workflowId) => request(`/workflows/${workflowId}/improvements`),
  getWorkflowReport: (workflowId) => request(`/workflows/${workflowId}/report`),

  exportReportUrl: (workflowId, format) => `${API_BASE}/workflows/${workflowId}/report/export?format=${format}`,
  downloadRepairedUrl: (workflowId) => `${API_BASE}/workflows/${workflowId}/download`,
}
