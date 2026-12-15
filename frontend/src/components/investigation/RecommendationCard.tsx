import { useEffect, useState, type FormEvent } from "react"
import { Loader2 } from "lucide-react"
import type { ClaimEvent, ClaimResponse, DecisionBody } from "@/types/claim"
import { claimDate, decisionLabels, recommendationLabels } from "@/lib/claimLabels"
import { getClaimEvents, makeDecision } from "@/lib/api"
import RiskBadge from "@/components/dashboard/RiskBadge"

const choices = [
  ["APPROVE", "Approve"],
  ["CONDITIONAL", "Approve with conditions"],
  ["REJECT", "Reject"],
] as const

const MIN_NOTES = 20

// Mirrors the backend rule in backend/routers/dashboard.py.
function notesRequired(decision: DecisionBody["decision"] | "", claim: ClaimResponse) {
  if (!decision) return false
  const risk = claim.overall_risk_level || "UNKNOWN"
  return decision === "REJECT"
    || (decision === "APPROVE" && claim.final_recommendation === "MANUAL_REVIEW")
    || ["UNKNOWN", "HIGH", "CRITICAL"].includes(risk)
}

function eventSummary(event: ClaimEvent) {
  const payload = event.payload
  if (event.event_type === "investigation_completed") {
    const recommendation = String(payload.recommendation ?? "")
    return `Investigation completed: ${recommendationLabels[recommendation] || recommendation || "no routing"}, ${String(payload.overall_risk_level || "unknown").toLowerCase()} risk`
  }
  if (event.event_type === "decision_recorded") {
    const decision = String(payload.decision ?? "")
    return `Decision recorded: ${decisionLabels[decision] || decision}`
  }
  return event.event_type.replace(/_/g, " ")
}

function Timeline({ claim }: { claim: ClaimResponse }) {
  const [events, setEvents] = useState<ClaimEvent[] | null>(null)
  const [error, setError] = useState(false)

  useEffect(() => {
    let active = true
    getClaimEvents(claim.id)
      .then((items) => { if (active) { setEvents(items); setError(false) } })
      .catch(() => { if (active) setError(true) })
    return () => { active = false }
  }, [claim.id, claim.status, claim.human_decision])

  return (
    <div className="border-t border-border p-5">
      <h3 className="text-sm font-semibold">Audit trail</h3>
      {error ? <p role="alert" className="mt-2 text-sm text-negative">Could not load the audit trail.</p>
        : events === null ? <p className="mt-2 text-sm text-text-secondary">Loading…</p>
        : events.length === 0 ? <p className="mt-2 text-sm text-text-secondary">No events recorded yet.</p>
        : (
          <ol className="mt-3 space-y-3 border-l border-border pl-4 text-sm">
            {events.map((event) => (
              <li key={event.id}>
                <p className="font-medium">{eventSummary(event)}</p>
                <p className="text-xs text-text-secondary">{event.actor} · {claimDate(event.created_at)}</p>
                {typeof event.payload.notes === "string" && event.payload.notes && (
                  <p className="mt-1 whitespace-pre-wrap text-text-secondary">{event.payload.notes}</p>
                )}
              </li>
            ))}
          </ol>
        )}
    </div>
  )
}

export default function RecommendationCard({ claim, onDecided }: { claim: ClaimResponse; onDecided: () => Promise<void> }) {
  const [choice, setChoice] = useState<DecisionBody["decision"] | "">("")
  const [notes, setNotes] = useState("")
  const [reviewer, setReviewer] = useState("")
  const needsNotes = notesRequired(choice, claim)
  const notesShort = needsNotes && notes.trim().length < MIN_NOTES
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState("")

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!choice || saving || notesShort || reviewer.trim().length < 2) return
    setSaving(true)
    setError("")
    try {
      await makeDecision(claim.id, { decision: choice, reviewer: reviewer.trim(), notes: notes.trim() })
      await onDecided()
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not record the decision.")
    } finally {
      setSaving(false)
    }
  }

  return (
    <section className="overflow-hidden rounded-xl border border-border bg-surface">
      <div className="p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-xl font-semibold">Recommendation</h2>
          {claim.overall_risk_level && <RiskBadge level={claim.overall_risk_level} score={claim.overall_risk_score} />}
        </div>
        <p className="mt-3 text-base font-semibold">{recommendationLabels[claim.final_recommendation] || claim.final_recommendation || "Unavailable"}</p>
        {claim.rationale && <p className="mt-2 text-sm leading-relaxed text-text-secondary">{claim.rationale}</p>}
        {claim.conditions?.length > 0 && (
          <ul className="mt-3 list-disc space-y-1 pl-5 text-sm text-text-secondary">
            {claim.conditions.map((condition, index) => <li key={index}>{condition}</li>)}
          </ul>
        )}
      </div>

      {claim.status === "finalized" || claim.human_decision ? (
        <div className="border-t border-border bg-background p-5">
          <h3 className="text-sm font-semibold">Recorded decision</h3>
          <p className="mt-2 font-medium">{decisionLabels[claim.human_decision ?? ""] || claim.human_decision || "Unavailable"}</p>
          {claim.human_decision_at && <p className="mt-1 text-xs text-text-secondary">{claimDate(claim.human_decision_at)}</p>}
          {claim.human_decision_notes && <p className="mt-2 whitespace-pre-wrap text-sm text-text-secondary">{claim.human_decision_notes}</p>}
        </div>
      ) : (
        <form onSubmit={save} className="space-y-4 border-t border-border p-5">
          <fieldset disabled={saving} className="space-y-2">
            <legend className="mb-3 text-sm font-semibold">Record a decision</legend>
            {choices.map(([value, label]) => (
              <label key={value} className="flex cursor-pointer items-center gap-3 rounded-md border border-border px-3 py-2.5 text-sm has-checked:border-primary-light has-checked:bg-background">
                <input type="radio" name="decision" value={value} checked={choice === value} onChange={() => setChoice(value)} className="accent-primary-light" required />
                {label}
              </label>
            ))}
          </fieldset>
          <label className="block text-sm font-medium">
            Reviewer name
            <input value={reviewer} onChange={(event) => setReviewer(event.target.value)} disabled={saving} required minLength={2} maxLength={100}
              autoComplete="name" className="mt-1.5 w-full rounded-md border border-border p-2.5 font-normal" />
          </label>
          <label className="block text-sm font-medium">
            Notes <span className="font-normal text-text-secondary">{needsNotes ? `(required, at least ${MIN_NOTES} characters)` : "(optional)"}</span>
            <textarea value={notes} onChange={(event) => setNotes(event.target.value)} disabled={saving} required={needsNotes}
              aria-describedby={needsNotes ? "notes-hint" : undefined}
              className="mt-1.5 w-full rounded-md border border-border p-2.5 font-normal" rows={3} />
            {needsNotes && (
              <span id="notes-hint" className="mt-1 block text-xs font-normal text-text-secondary">
                Explain the evidence behind this decision. {notes.trim().length}/{MIN_NOTES}
              </span>
            )}
          </label>
          {error && <p role="alert" className="text-sm text-negative">{error}</p>}
          <button type="submit" disabled={saving || !choice || notesShort || reviewer.trim().length < 2}
            className="flex w-full items-center justify-center gap-2 rounded-md bg-primary px-4 py-2.5 text-sm font-semibold text-white hover:bg-primary-light disabled:opacity-50">
            {saving && <Loader2 size={16} className="animate-spin" />} {saving ? "Recording…" : "Record final decision"}
          </button>
        </form>
      )}
      <Timeline claim={claim} />
    </section>
  )
}
