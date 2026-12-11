import ClaimForm from "@/components/claim-form/ClaimForm"

export default function SubmitClaim() {
  return (
    <div className="animate-fade-in mx-auto max-w-2xl">
      <div className="mb-6">
        <h1 className="text-4xl font-semibold tracking-tight text-text">New claim</h1>
        <p className="mt-2 text-sm text-text-secondary">Find a claimant, record the incident, and attach supporting documents.</p>
      </div>
      <ClaimForm />
    </div>
  )
}
