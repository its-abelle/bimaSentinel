import type { ClaimCreate, ClaimEvent, ClaimResponse, ClaimSummary, CustomerInfo, DecisionBody } from "@/types/claim"

const BASE = "/api"

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${url}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(err.detail || `HTTP ${res.status}`)
  }
  return res.json()
}

export function lookupCustomer(customerId: string): Promise<CustomerInfo> {
  return request(`/customers/${customerId}`)
}

export function createClaim(data: ClaimCreate): Promise<ClaimResponse> {
  return request("/claims", {
    method: "POST",
    body: JSON.stringify(data),
  })
}

export function getClaim(id: string): Promise<ClaimResponse> {
  return request(`/claims/${id}`)
}

export function listClaims(): Promise<ClaimResponse[]> {
  return request("/claims")
}

export function startInvestigation(claimId: string): Promise<{ claim_id: string; status: string }> {
  return request(`/claims/${claimId}/investigate`, { method: "POST" })
}

export async function stopInvestigation(claimId: string): Promise<{ claim_id: string; status: "stopped" }> {
  try {
    return await request(`/claims/${claimId}/investigate/stop`, { method: "POST" })
  } catch (error) {
    if (error instanceof Error && error.message === "Not Found") {
      throw new Error("The running backend lacks the stop endpoint. Restart the backend, then try again.")
    }
    throw error
  }
}

export function makeDecision(claimId: string, data: DecisionBody): Promise<{ claim_id: string; status: string; decision: string }> {
  return request(`/dashboard/claims/${claimId}/decision`, {
    method: "POST",
    body: JSON.stringify(data),
  })
}

export function getClaimEvents(claimId: string): Promise<ClaimEvent[]> {
  return request(`/claims/${claimId}/events`)
}

export function dashboardClaims(): Promise<ClaimSummary[]> {
  return request("/dashboard/claims")
}

export function uploadDocument(claimId: string, file: File, docType: string): Promise<{ id: string; claim_id: string; filename: string }> {
  const form = new FormData()
  form.append("file", file)
  if (docType) form.append("doc_type", docType)
  return fetch(`${BASE}/claims/${claimId}/documents`, {
    method: "POST",
    body: form,
  }).then(async (r) => {
    if (!r.ok) {
      const error = await r.json().catch(() => null)
      throw new Error(typeof error?.detail === "string" ? error.detail : `Upload failed (${r.status}).`)
    }
    return r.json()
  })
}

export function listDocuments(claimId: string): Promise<Array<{ id: string; claim_id: string; filename: string; doc_type: string; uploaded_at: string }>> {
  return request(`/claims/${claimId}/documents`)
}

export function getInvestigationStreamUrl(claimId: string): string {
  return `${BASE}/claims/${claimId}/stream`
}
