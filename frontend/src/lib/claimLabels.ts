export const statusLabels: Record<string, string> = {
  pending: "Awaiting investigation",
  investigating: "Investigating",
  failed: "Investigation failed",
  stopped: "Investigation stopped",
  completed: "Ready for review",
  decision_pending: "Ready for review",
  finalized: "Closed",
}

export const decisionLabels: Record<string, string> = {
  APPROVE: "Approved",
  CONDITIONAL: "Conditionally approved",
  REJECT: "Rejected",
}

export const recommendationLabels: Record<string, string> = {
  STANDARD_REVIEW: "Standard review",
  AUTO_APPROVE: "Approve",
  CONDITIONAL_APPROVE: "Approve with conditions",
  MANUAL_REVIEW: "Manual review",
  REJECT_CLAIM: "Reject",
}

export const domainLabels: Record<string, string> = {
  vehicle: "Vehicle",
  policy: "Policy coverage",
  customer: "Customer history",
  document: "Documents",
  police: "Police report",
  damage: "Damage assessment",
  fraud: "Fraud indicators",
}

export const evidenceStatusLabels: Record<string, string> = {
  checked: "Checked",
  missing: "Missing",
  conflict: "Conflict",
  unavailable: "Unavailable",
}

export const documentLabels: Record<string, string> = {
  police_abstract: "Police abstract",
  p50_form: "P50 form",
  id_card: "National ID",
  driving_license: "Driving licence",
  damage_photo: "Damage photo",
  other: "Other",
}

export function claimDate(value: string) {
  const date = value.includes("T") && !/(?:Z|[+-]\d\d:\d\d)$/.test(value) ? `${value}Z` : value
  const timestamp = Date.parse(date)
  return Number.isNaN(timestamp) ? "—" : new Intl.DateTimeFormat("en-KE", { dateStyle: "medium", timeZone: "Africa/Nairobi" }).format(timestamp)
}
