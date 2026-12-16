import type { ClaimCreate, ClaimEvent, ClaimResponse, ClaimSummary, CustomerInfo, DecisionBody, Officer } from "@/types/claim"

const BASE = "/api"

/** Fired when the server rejects the session, so the app can return to the sign-in page. */
export const SESSION_EXPIRED_EVENT = "bima:session-expired"

export class UnauthorizedError extends Error {}

function errorDetail(detail: unknown, status: number): string {
  if (typeof detail === "string") return detail
  if (Array.isArray(detail) && typeof detail[0]?.msg === "string") return detail[0].msg
  return `HTTP ${status}`
}

async function checked(res: Response): Promise<Response> {
  if (res.status === 401) {
    window.dispatchEvent(new Event(SESSION_EXPIRED_EVENT))
    const err = await res.json().catch(() => null)
    throw new UnauthorizedError(errorDetail(err?.detail, res.status))
  }
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }))
    throw new Error(errorDetail(err?.detail, res.status))
  }
  return res
}

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  // The session cookie is HttpOnly and SameSite=Strict; the Vite proxy keeps API calls same-origin.
  const res = await checked(await fetch(`${BASE}${url}`, {
    credentials: "same-origin",
    headers: { "Content-Type": "application/json" },
    ...options,
  }))
  return res.status === 204 ? (undefined as T) : res.json()
}

export function login(username: string, password: string): Promise<Officer> {
  return request("/auth/login", { method: "POST", body: JSON.stringify({ username, password }) })
}

export function logout(): Promise<void> {
  return request("/auth/logout", { method: "POST" })
}

export async function currentOfficer(): Promise<Officer | null> {
  const res = await fetch(`${BASE}/auth/me`, { credentials: "same-origin" })
  if (res.status === 401) return null
  return (await checked(res)).json()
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
    credentials: "same-origin",
    body: form,
  }).then(async (r) => (await checked(r)).json())
}

export function listDocuments(claimId: string): Promise<Array<{ id: string; claim_id: string; filename: string; doc_type: string; uploaded_at: string }>> {
  return request(`/claims/${claimId}/documents`)
}

export function getInvestigationStreamUrl(claimId: string): string {
  return `${BASE}/claims/${claimId}/stream`
}
