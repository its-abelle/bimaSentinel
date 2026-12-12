import { useEffect, useState } from "react"
import { Link } from "react-router-dom"
import { Loader2, Plus, RefreshCw, Search } from "lucide-react"
import { dashboardClaims } from "@/lib/api"
import type { ClaimSummary } from "@/types/claim"
import ClaimsTable from "@/components/dashboard/ClaimsTable"

const filters = [
  { label: "All claims", statuses: [] },
  { label: "Ready for review", statuses: ["completed", "decision_pending"] },
  { label: "Investigating", statuses: ["investigating"] },
  { label: "Needs attention", statuses: ["pending", "failed", "stopped"] },
  { label: "Closed", statuses: ["finalized"] },
]

export default function Dashboard() {
  const [claims, setClaims] = useState<ClaimSummary[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState("")
  const [selected, setSelected] = useState(0)
  const [query, setQuery] = useState("")

  async function load() {
    setLoading(true)
    setError("")
    try {
      setClaims(await dashboardClaims())
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not load claims.")
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { void load() }, [])

  const statuses = filters[selected].statuses
  const term = query.trim().toLowerCase()
  const visible = claims.filter((claim) =>
    (!statuses.length || statuses.includes(claim.status)) &&
    [claim.vehicle_registration, claim.customer_name, claim.id].some((value) => value.toLowerCase().includes(term)),
  )

  return (
    <section aria-labelledby="queue-title">
      <div className="mb-7 flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 id="queue-title" className="text-4xl font-semibold tracking-tight text-text sm:text-5xl">Claims queue</h1>
          <p className="mt-2 text-sm text-text-secondary">Open a claim to review its evidence or continue its investigation.</p>
        </div>
        <Link to="/" className="inline-flex items-center gap-2 rounded-md bg-primary px-4 py-2.5 text-sm font-semibold text-white hover:bg-primary-light">
          <Plus size={17} aria-hidden="true" /> New claim
        </Link>
      </div>

      <div className="overflow-hidden rounded-xl border border-border bg-surface shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-4 sm:px-5">
          <label className="flex min-w-0 flex-1 items-center gap-2 rounded-md border border-border px-3 py-2 text-text-secondary focus-within:ring-2 focus-within:ring-primary-light sm:max-w-sm">
            <Search size={17} aria-hidden="true" />
            <span className="sr-only">Search claims</span>
            <input value={query} onChange={(event) => setQuery(event.target.value)}
              placeholder="Search plate, claimant, or claim ID" className="min-w-0 flex-1 text-sm text-text outline-none" />
          </label>
          <button type="button" onClick={load} disabled={loading}
            className="flex items-center gap-2 rounded-md px-3 py-2 text-sm font-medium text-primary-light hover:bg-background disabled:opacity-50">
            <RefreshCw size={15} className={loading ? "animate-spin" : ""} aria-hidden="true" /> Refresh
          </button>
        </div>

        <div className="flex gap-1 overflow-x-auto border-b border-border px-4 sm:px-5" aria-label="Filter claims">
          {filters.map((filter, index) => {
            const active = index === selected
            const count = filter.statuses.length ? claims.filter((claim) => filter.statuses.includes(claim.status)).length : claims.length
            return (
              <button key={filter.label} type="button" aria-pressed={active} onClick={() => setSelected(index)}
                className={`flex shrink-0 items-center gap-2 border-b-2 px-3 pb-3 pt-2 text-sm font-medium ${active ? "border-primary-light text-primary-light" : "border-transparent text-text-secondary hover:text-text"}`}>
                {filter.label}<span className="font-mono text-xs" aria-hidden="true">{count}</span>
              </button>
            )
          })}
        </div>

        {error ? (
          <p className="p-6 text-sm text-negative" role="alert">{error} Use Refresh to try again.</p>
        ) : loading && !claims.length ? (
          <p className="flex items-center justify-center gap-2 p-12 text-sm text-muted" role="status"><Loader2 size={16} className="animate-spin" /> Loading claims…</p>
        ) : visible.length ? (
          <ClaimsTable claims={visible} />
        ) : (
          <p className="p-12 text-center text-sm text-text-secondary">{claims.length ? "No claims match the current filters." : "No claims have been submitted."}</p>
        )}
      </div>
    </section>
  )
}
