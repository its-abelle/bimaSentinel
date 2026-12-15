import { useCallback, useEffect, useState } from "react"
import { Link, useParams } from "react-router-dom"
import { ArrowLeft, ArrowUpRight, Check, Circle, FileText, Loader2, Play, Square } from "lucide-react"
import { getClaim, getInvestigationStreamUrl, listDocuments, startInvestigation, stopInvestigation, uploadDocument } from "@/lib/api"
import { claimDate, documentLabels, domainLabels, evidenceStatusLabels, statusLabels } from "@/lib/claimLabels"
import { useSSE } from "@/hooks/useSSE"
import type { ClaimResponse, EvidenceItem } from "@/types/claim"
import RecommendationCard from "@/components/investigation/RecommendationCard"
import RiskBadge from "@/components/dashboard/RiskBadge"
import ImageUpload, { type ClaimAttachment } from "@/components/claim-form/ImageUpload"

const checks = Object.entries({
  ...domainLabels,
  risk_assessment: "Risk assessment",
  recommendation: "Recommendation",
  communication: "Communications",
})

const evidenceGroupLabels: Record<string, string> = { ...domainLabels, assessment: "Risk and routing", other: "Other evidence" }

const statusStyles: Record<string, string> = {
  checked: "text-positive",
  conflict: "text-negative",
  missing: "text-negative",
  unavailable: "text-text-secondary",
}

function groupEvidence(items: EvidenceItem[]) {
  const groups = new Map<string, EvidenceItem[]>()
  for (const item of items) {
    const domain = typeof item.domain === "string" && item.domain ? item.domain : "other"
    groups.set(domain, [...(groups.get(domain) ?? []), item])
  }
  const order = Object.keys(evidenceGroupLabels)
  return [...groups.entries()].sort(([a], [b]) => (order.indexOf(a) + 1 || order.length + 1) - (order.indexOf(b) + 1 || order.length + 1))
}

function evidenceValue(item: EvidenceItem) {
  if (item.value === undefined) return JSON.stringify(item)
  return typeof item.value === "object" ? JSON.stringify(item.value) : String(item.value)
}

function ClaimWorkspace({ id }: { id: string }) {
  const [claim, setClaim] = useState<ClaimResponse | null>(null)
  const [documents, setDocuments] = useState<Awaited<ReturnType<typeof listDocuments>>>([])
  const [documentError, setDocumentError] = useState("")
  const [error, setError] = useState("")
  const [starting, setStarting] = useState(false)
  const [stopping, setStopping] = useState(false)
  const [attachments, setAttachments] = useState<ClaimAttachment[]>([])
  const [connection, setConnection] = useState(0)
  const streaming = claim?.status === "investigating"
  const { nodes, outcome, stopMessage } = useSSE(streaming ? getInvestigationStreamUrl(id) : null, connection)

  const refreshClaim = useCallback(async () => {
    try {
      setClaim(await getClaim(id))
      setError("")
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not load this claim.")
    }
  }, [id])

  useEffect(() => {
    void refreshClaim()
    listDocuments(id)
      .then(setDocuments)
      .catch(() => setDocumentError("Could not load attachments. Reload the page to retry."))
  }, [id, refreshClaim])

  useEffect(() => {
    if (outcome) void refreshClaim()
  }, [outcome, refreshClaim])

  async function start() {
    setStarting(true)
    setError("")
    try {
      for (const attachment of attachments.filter((item) => !item.uploaded)) {
        await uploadDocument(id, attachment.file, attachment.type)
        setAttachments((previous) => previous.map((item) => item.id === attachment.id ? { ...item, uploaded: true } : item))
      }
      await startInvestigation(id)
      await refreshClaim()
      setAttachments([])
      listDocuments(id).then(setDocuments).catch(() => setDocumentError("Could not refresh attachments."))
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not start the investigation.")
    } finally {
      setStarting(false)
    }
  }

  async function stop() {
    setStopping(true)
    setError("")
    try {
      const { status } = await stopInvestigation(id)
      setClaim((current) => current ? { ...current, status } : current)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not stop the investigation.")
    } finally {
      setStopping(false)
    }
  }

  const reviewable = claim && ["completed", "decision_pending", "finalized"].includes(claim.status)
  const canStart = claim && ["pending", "failed", "stopped"].includes(claim.status)

  return (
    <section>
      <Link to="/dashboard" className="mb-5 inline-flex items-center gap-2 rounded text-sm font-semibold text-primary-light hover:underline">
        <ArrowLeft size={16} aria-hidden="true" /> Claims queue
      </Link>

      {error && (
        <div role="alert" className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-negative/25 bg-surface p-4 text-sm">
          <p className="text-negative">{error}</p>
          <button className="font-semibold text-primary-light underline" onClick={refreshClaim}>Refresh claim</button>
        </div>
      )}

      {!claim ? !error && (
        <p role="status" className="flex items-center gap-2 p-6 text-sm text-muted"><Loader2 size={16} className="animate-spin" /> Loading claim…</p>
      ) : (
        <>
          <header className="rounded-xl bg-primary px-6 py-6 text-white sm:px-8 sm:py-7">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <p className="text-sm font-medium text-slate-200">{claim.customer_name || "Claim file"}</p>
                <h1 className="mt-2 font-mono text-3xl font-semibold tracking-tight sm:text-4xl">{claim.vehicle_registration}</h1>
                <p className="mt-2 text-sm text-slate-200">Policy {claim.policy_number}</p>
              </div>
              <span className="rounded-md border border-white/25 bg-white/10 px-3 py-1.5 text-sm font-medium">
                {statusLabels[claim.status] || claim.status}
              </span>
            </div>
            <dl className="mt-6 grid grid-cols-2 gap-4 border-t border-white/20 pt-5 text-sm sm:grid-cols-3">
              <div><dt className="text-slate-200">Claim amount</dt><dd className="mt-1 font-semibold">KES {claim.claim_amount.toLocaleString("en-KE")}</dd></div>
              <div><dt className="text-slate-200">Incident date</dt><dd className="mt-1 font-semibold">{claimDate(claim.incident_date)}</dd></div>
              <div><dt className="text-slate-200">Police report</dt><dd className="mt-1 font-semibold">{claim.police_report_number || "—"}</dd></div>
            </dl>
          </header>

          <div className="mt-6 grid items-start gap-6 lg:grid-cols-[1.45fr_1fr]">
            <div className="space-y-6">
              {canStart && (
                <section className="rounded-xl border border-border bg-surface p-5">
                  <h2 className="text-xl font-semibold">{claim.status === "pending" ? "Ready to investigate" : statusLabels[claim.status]}</h2>
                  {claim.status === "stopped" && stopMessage && <p role="status" className="mt-2 text-sm text-text-secondary">{stopMessage}</p>}
                  <p className="mt-2 text-sm text-text-secondary">
                    {claim.status === "pending" ? "Review the attachments below before starting the investigation." : "The saved claim and its attachments are available for another attempt."}
                  </p>
                  <button type="button" onClick={start} disabled={starting || attachments.some((file) => !file.type)}
                    className="mt-4 inline-flex items-center gap-2 rounded-md bg-primary px-4 py-2.5 text-sm font-semibold text-white hover:bg-primary-light disabled:opacity-50">
                    {starting ? <Loader2 size={16} className="animate-spin" /> : <Play size={16} />}
                    {starting ? "Starting…" : claim.status === "pending" ? "Start investigation" : "Retry investigation"}
                  </button>
                  {attachments.some((file) => !file.type) && <p className="mt-3 text-sm text-text-secondary">Select a type for every attachment to continue.</p>}
                </section>
              )}

              {streaming && (
                <section className="rounded-xl border border-border bg-surface p-5" aria-labelledby="progress-heading">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <h2 id="progress-heading" className="text-xl font-semibold">Investigation progress</h2>
                    <button type="button" onClick={stop} disabled={stopping}
                      className="inline-flex items-center gap-2 rounded-md border border-negative/35 px-3 py-2 text-sm font-semibold text-negative hover:bg-negative/5 disabled:opacity-50">
                      {stopping ? <Loader2 size={15} className="animate-spin" /> : <Square size={14} aria-hidden="true" />}
                      {stopping ? "Stopping…" : "Stop investigation"}
                    </button>
                  </div>
                  {outcome === "disconnected" && (
                    <p role="status" className="mt-3 text-sm text-text-secondary">
                      Progress updates were interrupted. <button type="button" className="font-semibold text-primary-light underline" onClick={() => setConnection((n) => n + 1)}>Reconnect</button>
                    </p>
                  )}
                  <ul className="mt-4 divide-y divide-border text-sm">
                    {checks.map(([name, label]) => {
                      const status = nodes[`run_${name}`]
                      return (
                        <li key={name} className="flex items-center justify-between gap-4 py-2.5">
                          <span>{label}</span>
                          <span className="flex items-center gap-2 text-xs text-text-secondary">
                            {status === "complete" ? <Check size={15} className="text-positive" /> : status === "running" ? <Loader2 size={15} className="animate-spin text-primary-light" /> : <Circle size={12} />}
                            {status === "complete" ? "Complete" : status === "running" ? "Running" : "Waiting"}
                          </span>
                        </li>
                      )
                    })}
                  </ul>
                </section>
              )}

              {reviewable && (
                <section className="rounded-xl border border-border bg-surface p-5" aria-labelledby="findings-heading">
                  <h2 id="findings-heading" className="text-xl font-semibold">Investigation findings</h2>
                  <dl className="mt-4 divide-y divide-border text-sm">
                    {Object.entries(claim.breakdown || {}).map(([domain, result]) => (
                      <div key={domain} className="flex items-center justify-between gap-2 py-2.5">
                        <dt>{domainLabels[domain] || domain}</dt>
                        <dd><RiskBadge level={result.level} score={result.score} /></dd>
                      </div>
                    ))}
                  </dl>
                  {claim.findings.length > 0 && (
                    <details className="mt-4 rounded-md border border-border px-3 py-2.5">
                      <summary className="cursor-pointer text-sm font-semibold text-primary-light">Findings ({claim.findings.length})</summary>
                      <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-text-secondary">
                        {claim.findings.map((finding, index) => <li key={index} className="break-words">{finding}</li>)}
                      </ul>
                    </details>
                  )}
                  {claim.evidence.length > 0 && (
                    <details className="mt-2 rounded-md border border-border px-3 py-2.5">
                      <summary className="cursor-pointer text-sm font-semibold text-primary-light">Recorded evidence ({claim.evidence.length})</summary>
                      <div className="mt-3 space-y-4 text-sm">
                        {groupEvidence(claim.evidence).map(([domain, items]) => (
                          <section key={domain} aria-label={evidenceGroupLabels[domain] || domain}>
                            <h3 className="flex items-center justify-between gap-2 border-b border-border pb-1.5 font-semibold">
                              {evidenceGroupLabels[domain] || domain}
                              {items.some((item) => item.status === "missing" || item.status === "conflict") && (
                                <span className="text-xs font-medium text-negative">Needs review</span>
                              )}
                            </h3>
                            <dl className="divide-y divide-border">
                              {items.map((item, index) => (
                                <div key={index} className="grid gap-1 break-words py-2 sm:grid-cols-[1fr_1.4fr]">
                                  <dt className="font-medium">
                                    {String(item.key ?? item.source ?? "Evidence")}
                                    {item.status && <span className={`ml-2 text-xs font-normal ${statusStyles[item.status] ?? ""}`}>{evidenceStatusLabels[item.status] ?? item.status}</span>}
                                  </dt>
                                  <dd className="text-text-secondary">
                                    {evidenceValue(item)}
                                    {(item.source || item.ref) && (
                                      <span className="mt-0.5 block font-mono text-xs">
                                        {[item.source, item.ref].filter(Boolean).join(" · ")}
                                      </span>
                                    )}
                                  </dd>
                                </div>
                              ))}
                            </dl>
                          </section>
                        ))}
                      </div>
                    </details>
                  )}
                  {!Object.keys(claim.breakdown || {}).length && !claim.findings.length && !claim.evidence.length && (
                    <p className="mt-2 text-sm text-text-secondary">No findings were recorded for this claim.</p>
                  )}
                </section>
              )}
            </div>

            <div className="space-y-6">
              {reviewable && <RecommendationCard claim={claim} onDecided={refreshClaim} />}
              <section className="rounded-xl border border-border bg-surface p-5">
                <h2 className="text-xl font-semibold">Claim details</h2>
                {claim.damage_description && <p className="mt-3 whitespace-pre-wrap text-sm leading-relaxed text-text-secondary">{claim.damage_description}</p>}
                <div className="mt-4 border-t border-border pt-4">
                  <h3 className="text-sm font-semibold">Attachments</h3>
                  {documentError ? <p role="alert" className="mt-2 text-sm text-negative">{documentError}</p> : documents.length ? (
                    <ul className="mt-2 divide-y divide-border">
                      {documents.map((file) => (
                        <li key={file.id}>
                          <a href={`/api/documents/${file.id}`} className="flex items-center gap-3 rounded py-3 text-sm hover:text-primary-light">
                            <FileText size={16} className="shrink-0 text-primary-light" />
                            <span className="min-w-0 flex-1 break-words">
                              {file.filename}<span className="block text-xs text-text-secondary">{documentLabels[file.doc_type] || file.doc_type || "Uncategorized"}</span>
                            </span>
                            <ArrowUpRight size={15} className="shrink-0 text-primary-light" aria-hidden="true" />
                          </a>
                        </li>
                      ))}
                    </ul>
                  ) : <p className="mt-2 text-sm text-text-secondary">No attachments were uploaded.</p>}
                  {canStart && (
                    <div className="mt-4"><ImageUpload files={attachments} onChange={setAttachments} disabled={starting} /></div>
                  )}
                </div>
              </section>
            </div>
          </div>
        </>
      )}
    </section>
  )
}

export default function Investigation() {
  const { id } = useParams<{ id: string }>()
  return id ? <ClaimWorkspace key={id} id={id} /> : null
}
