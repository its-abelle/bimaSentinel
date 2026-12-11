import { useState } from "react"
import { useNavigate } from "react-router-dom"
import { Loader2, Send, Search, UserCheck, AlertCircle } from "lucide-react"
import type { ClaimCreate, CustomerInfo } from "@/types/claim"
import { lookupCustomer, createClaim, startInvestigation, uploadDocument } from "@/lib/api"
import ImageUpload, { type ClaimAttachment } from "./ImageUpload"

type Step = "lookup" | "form"

export default function ClaimForm() {
  const navigate = useNavigate()
  const [step, setStep] = useState<Step>("lookup")
  const [customerId, setCustomerId] = useState("")
  const [customer, setCustomer] = useState<CustomerInfo | null>(null)
  const [lookupError, setLookupError] = useState("")
  const [lookingUp, setLookingUp] = useState(false)
  const [submitting, setSubmitting] = useState(false)
  const [files, setFiles] = useState<ClaimAttachment[]>([])
  const [draftId, setDraftId] = useState<string | null>(null)
  const [submitError, setSubmitError] = useState("")

  const [selectedVehicle, setSelectedVehicle] = useState("")
  const [selectedPolicy, setSelectedPolicy] = useState("")

  const [form, setForm] = useState({
    police_report_number: "",
    incident_date: "",
    damage_description: "",
    claim_amount: 0,
  })

  async function handleLookup() {
    if (!customerId.trim()) return
    setLookingUp(true)
    setLookupError("")
    try {
      const data = await lookupCustomer(customerId.trim())
      setCustomer(data)
      if (data.vehicles.length > 0) setSelectedVehicle(data.vehicles[0].registration)
      const matchingPolicy = data.policies.find(
        (p) => data.vehicles.length > 0 && p.vehicle_registration === data.vehicles[0].registration
      )
      if (matchingPolicy) setSelectedPolicy(matchingPolicy.policy_number)
      else setSelectedPolicy("")
      setStep("form")
    } catch {
      setLookupError("Could not find this customer. Check the ID and try again.")
    } finally {
      setLookingUp(false)
    }
  }

  function handleVehicleChange(reg: string) {
    setSelectedVehicle(reg)
    const matching = customer?.policies.find((p) => p.vehicle_registration === reg)
    if (matching) setSelectedPolicy(matching.policy_number)
    else setSelectedPolicy("")
  }

  const allFieldsFilled =
    selectedVehicle &&
    selectedPolicy &&
    form.police_report_number.trim() !== "" &&
    form.incident_date !== "" &&
    form.damage_description.trim() !== "" &&
    form.claim_amount >= 1

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    if (!customer || !allFieldsFilled || submitting || files.some((file) => !file.type)) return
    setSubmitting(true)
    setSubmitError("")
    try {
      const payload: ClaimCreate = {
        vehicle_registration: selectedVehicle,
        customer_id: customer.customer_id,
        policy_number: selectedPolicy,
        documents_submitted: [],
        police_report_number: form.police_report_number,
        incident_date: form.incident_date,
        damage_description: form.damage_description,
        claim_amount: form.claim_amount,
        customer_name: customer.full_name,
        customer_email: customer.email,
        customer_phone: customer.phone,
      }

      let claimId = draftId
      if (!claimId) {
        claimId = (await createClaim(payload)).id
        setDraftId(claimId)
      }

      for (const attachment of files.filter((item) => !item.uploaded)) {
        try {
          await uploadDocument(claimId, attachment.file, attachment.type)
          setFiles((previous) => previous.map((item) => item.id === attachment.id ? { ...item, uploaded: true } : item))
        } catch (error) {
          const detail = error instanceof Error ? error.message : "Could not upload this file."
          throw new Error(`${attachment.file.name}: ${detail}`)
        }
      }

      await startInvestigation(claimId)
      navigate(`/claims/${claimId}`)
    } catch (error) {
      setSubmitError(error instanceof Error ? error.message : "Could not submit the claim.")
    } finally {
      setSubmitting(false)
    }
  }

  // ── Step 1: Customer Lookup ──
  if (step === "lookup") {
    return (
      <div className="rounded-xl border border-border bg-surface p-5 sm:p-8">
        <div className="mx-auto max-w-lg">
          <h2 className="mb-2 font-display text-xl font-semibold">Find a claimant</h2>
          <p className="mb-6 text-sm text-text-secondary">
            Enter the customer ID to retrieve their vehicles and policies.
          </p>

          <div className="flex flex-wrap gap-2">
            <input
              type="text"
              aria-label="Customer ID"
              value={customerId}
              onChange={(e) => setCustomerId(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && handleLookup()}
              placeholder="e.g. CUS-001"
              className="min-w-0 flex-1 rounded-md border border-border bg-background px-4 py-2.5 text-sm text-text outline-none focus:border-primary-light focus:ring-1 focus:ring-primary-light"
            />
            <button
              onClick={handleLookup}
              disabled={lookingUp || !customerId.trim()}
              className="flex items-center gap-2 rounded-md bg-primary px-5 py-2.5 text-sm font-medium text-white transition-colors hover:bg-primary-light disabled:opacity-50"
            >
              {lookingUp ? <Loader2 size={16} className="animate-spin" /> : <Search size={16} />}
              {lookingUp ? "Looking up..." : "Look Up"}
            </button>
          </div>

          {lookupError && (
            <div className="mt-4 flex items-start gap-2 rounded-md border border-negative/20 bg-negative/5 p-3 text-left text-sm text-negative">
              <AlertCircle size={16} className="mt-0.5 shrink-0" />
              <span>{lookupError}</span>
            </div>
          )}

          <div className="mt-6 text-xs text-muted">
            <p>Test IDs: <code className="rounded bg-background px-1.5 py-0.5 font-mono">CUS-001</code> · <code className="rounded bg-background px-1.5 py-0.5 font-mono">CUS-002</code> · <code className="rounded bg-background px-1.5 py-0.5 font-mono">CUS-003</code></p>
          </div>
        </div>
      </div>
    )
  }

  // ── Step 2: Pre-filled Claim Form ──
  return (
    <form onSubmit={handleSubmit} className="space-y-6">
      {/* Customer info banner */}
      <div className="rounded-lg border border-positive/20 bg-positive/5 p-4">
        <div className="flex items-center gap-2 text-sm font-medium text-positive">
          <UserCheck size={18} />
          {customer?.full_name}
          <span className="ml-auto text-xs text-text-secondary">
            KYC {customer?.kyc_verified ? "✅ Verified" : "⚠️ Not verified"}
          </span>
        </div>
        <div className="mt-1 text-xs text-text-secondary">
          {customer?.email} · {customer?.phone}
        </div>
      </div>

      <fieldset disabled={submitting || draftId !== null} className="space-y-6">
      <div className="rounded-lg border border-border bg-surface p-6">
        <h2 className="mb-4 font-display text-lg font-semibold">Vehicle & Policy</h2>
        <div className="grid gap-4 sm:grid-cols-2">
          <label className="flex flex-col gap-1">
            <span className="text-xs font-medium text-muted uppercase tracking-wider">Vehicle <span className="text-negative">*</span></span>
            <select
              value={selectedVehicle}
              onChange={(e) => handleVehicleChange(e.target.value)}
              className="rounded-md border border-border bg-background px-3 py-2 text-sm text-text outline-none focus:border-primary-light focus:ring-1 focus:ring-primary-light"
            >
              {customer?.vehicles.map((v) => (
                <option key={v.registration} value={v.registration}>
                  {v.registration} — {v.make} {v.model}
                </option>
              ))}
            </select>
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-xs font-medium text-muted uppercase tracking-wider">Policy <span className="text-negative">*</span></span>
            <select
              value={selectedPolicy}
              onChange={(e) => setSelectedPolicy(e.target.value)}
              className="rounded-md border border-border bg-background px-3 py-2 text-sm text-text outline-none focus:border-primary-light focus:ring-1 focus:ring-primary-light"
            >
              {customer?.policies
                .filter((p) => !selectedVehicle || p.vehicle_registration === selectedVehicle)
                .map((p) => (
                  <option key={p.policy_number} value={p.policy_number}>
                    {p.policy_number} — {p.type} ({p.insurance_company})
                  </option>
                ))}
            </select>
          </label>
        </div>
      </div>

      {/* Incident */}
      <div className="rounded-lg border border-border bg-surface p-6">
        <h2 className="mb-4 font-display text-lg font-semibold">Incident</h2>
        <div className="grid gap-4 sm:grid-cols-2">
          <label className="flex flex-col gap-1">
            <span className="text-xs font-medium text-muted uppercase tracking-wider">Police Report No. <span className="text-negative">*</span></span>
            <input
              type="text"
              required
              value={form.police_report_number}
              onChange={(e) => setForm((p) => ({ ...p, police_report_number: e.target.value }))}
              placeholder="OB/XX/2024"
              className="rounded-md border border-border bg-background px-3 py-2 text-sm text-text outline-none focus:border-primary-light focus:ring-1 focus:ring-primary-light"
            />
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-xs font-medium text-muted uppercase tracking-wider">Incident Date <span className="text-negative">*</span></span>
            <input
              type="date"
              required
              value={form.incident_date}
              onChange={(e) => setForm((p) => ({ ...p, incident_date: e.target.value }))}
              className="rounded-md border border-border bg-background px-3 py-2 text-sm text-text outline-none focus:border-primary-light focus:ring-1 focus:ring-primary-light"
            />
          </label>
          <label className="flex flex-col gap-1">
            <span className="text-xs font-medium text-muted uppercase tracking-wider">Claim Amount (KES) <span className="text-negative">*</span></span>
            <input
              type="number"
              required
              min="1"
              step="0.01"
              value={form.claim_amount || ""}
              onChange={(e) => setForm((p) => ({ ...p, claim_amount: e.target.value ? Number(e.target.value) : 0 }))}
              placeholder="250,000"
              className="rounded-md border border-border bg-background px-3 py-2 text-sm text-text outline-none focus:border-primary-light focus:ring-1 focus:ring-primary-light"
            />
          </label>
          <div />
          <div className="sm:col-span-2">
            <label className="flex flex-col gap-1">
              <span className="text-xs font-medium text-muted uppercase tracking-wider">Damage Description <span className="text-negative">*</span></span>
              <textarea
                required
                value={form.damage_description}
                onChange={(e) => setForm((p) => ({ ...p, damage_description: e.target.value }))}
                placeholder="Describe the incident — what happened, when, where, and the extent of damage..."
                className="w-full resize-none rounded-md border border-border bg-background p-3 text-sm text-text outline-none focus:border-primary-light focus:ring-1 focus:ring-primary-light"
                rows={3}
              />
            </label>
          </div>
        </div>
      </div>

      </fieldset>

      {/* Upload */}
      <div className="rounded-lg border border-border bg-surface p-6">
        <h2 className="mb-4 font-display text-lg font-semibold">Upload Documents</h2>
        <p className="mb-3 text-xs text-text-secondary">
          Choose a document type for each file. Uploaded PDFs are available for officer review.
        </p>
        <ImageUpload files={files} onChange={setFiles} disabled={submitting} />
      </div>

      {submitError && (
        <div role="alert" className="rounded-md border border-negative/25 bg-surface p-4 text-sm text-negative">
          <p>{submitError}</p>
          {draftId && <p className="mt-1">Your claim is saved. Correct any remaining attachments and try again.</p>}
        </div>
      )}
      {files.some((file) => !file.type) && <p className="text-sm text-text-secondary">Select a type for every attachment to continue.</p>}
      <button
        type="submit"
        disabled={submitting || !allFieldsFilled || files.some((file) => !file.type)}
        className="flex w-full items-center justify-center gap-2 rounded-lg bg-primary px-6 py-3 font-display text-base font-semibold text-white transition-colors hover:bg-primary-light disabled:opacity-50"
      >
        {submitting ? <Loader2 size={18} className="animate-spin" /> : <Send size={18} />}
        {submitting ? "Saving claim…" : draftId ? "Continue submission" : "Submit and investigate"}
      </button>
    </form>
  )
}
