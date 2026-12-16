export interface ClaimCreate {
  vehicle_registration: string
  customer_id: string
  policy_number: string
  documents_submitted: string[]
  police_report_number: string
  incident_date: string
  damage_description: string
  claim_amount: number
  customer_name: string
  customer_email: string
  customer_phone: string
}

export interface EvidenceItem {
  key?: string
  value?: unknown
  domain?: string
  source?: string | null
  ref?: string | null
  status?: "checked" | "missing" | "conflict" | "unavailable"
  [field: string]: unknown
}

export interface ClaimResponse {
  id: string
  status: string
  investigation_id: string | null
  // Decidable, but no saved investigation result matches this run; it must be investigated again.
  needs_rerun: boolean
  vehicle_registration: string
  customer_id: string
  policy_number: string
  incident_date: string
  police_report_number: string
  damage_description: string
  claim_amount: number
  customer_name: string
  customer_email: string
  customer_phone: string
  overall_risk_score: number
  overall_risk_level: string
  final_recommendation: string
  recommendation_category: string
  rationale: string
  settlement_amount: number
  breakdown: Record<string, { score: number; level: string }>
  findings: string[]
  evidence: EvidenceItem[]
  human_decision: string | null
  human_decision_notes: string
  human_decision_at: string | null
  human_decision_by?: string | null
  created_at: string
  updated_at: string
  conditions: string[]
  actions: string[]
}

export interface ClaimSummary {
  id: string
  status: string
  customer_name: string
  vehicle_registration: string
  overall_risk_level: string
  overall_risk_score: number
  final_recommendation: string
  recommendation_category: string
  settlement_amount: number
  human_decision: string | null
  created_at: string
}

export interface SSEEvent {
  event: string
  data: Record<string, unknown>
}

export interface CustomerInfo {
  customer_id: string
  full_name: string
  phone: string
  email: string
  id_number: string
  kyc_verified: boolean
  vehicles: Array<{
    registration: string
    make: string
    model: string
    year: number
  }>
  policies: Array<{
    policy_number: string
    type: string
    insurance_company: string
    vehicle_registration: string
    status: string
  }>
}

export interface DecisionBody {
  decision: "APPROVE" | "REJECT" | "CONDITIONAL"
  notes: string
  /** The investigation the officer reviewed; the server rejects the decision if the claim has moved on. */
  investigation_id: string
}

export interface Officer {
  username: string
  display_name: string
  role: "officer" | "admin"
}

export interface ClaimEvent {
  id: number
  claim_id: string
  event_type: "investigation_completed" | "decision_recorded" | string
  actor: string
  created_at: string
  payload: Record<string, unknown>
}
