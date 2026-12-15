import { useState, type FormEvent } from "react"
import { Navigate, useLocation } from "react-router-dom"
import { Loader2, Shield } from "lucide-react"
import { useAuth } from "@/hooks/useAuth"

export default function Login() {
  const { officer, signIn } = useAuth()
  const location = useLocation()
  const [username, setUsername] = useState("")
  const [password, setPassword] = useState("")
  const [error, setError] = useState("")
  const [busy, setBusy] = useState(false)
  const from = (location.state as { from?: string } | null)?.from
  const target = from && from.startsWith("/") && from !== "/login" ? from : "/dashboard"

  if (officer) return <Navigate to={target} replace />

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    setBusy(true)
    setError("")
    try {
      await signIn(username.trim(), password)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Could not sign in.")
      setPassword("")
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="flex min-h-screen items-center justify-center bg-background px-4">
      <main className="w-full max-w-sm rounded-xl border border-border bg-surface p-6">
        <div className="mb-6 flex items-center gap-2.5">
          <span className="rounded-lg bg-primary p-2 text-white"><Shield size={18} aria-hidden="true" /></span>
          <span className="font-display text-xl font-semibold tracking-tight text-primary">BimaSentinel</span>
        </div>
        <h1 className="text-2xl font-semibold tracking-tight">Officer sign-in</h1>
        <p className="mt-1 text-sm text-text-secondary">Claims and audit records are available to signed-in officers only.</p>
        <form onSubmit={submit} className="mt-5 space-y-4">
          <label className="block text-sm font-medium">
            Username
            <input value={username} onChange={(event) => setUsername(event.target.value)} required autoComplete="username"
              autoFocus disabled={busy} className="mt-1.5 w-full rounded-md border border-border p-2.5 font-normal" />
          </label>
          <label className="block text-sm font-medium">
            Password
            <input type="password" value={password} onChange={(event) => setPassword(event.target.value)} required
              autoComplete="current-password" disabled={busy} className="mt-1.5 w-full rounded-md border border-border p-2.5 font-normal" />
          </label>
          {error && <p role="alert" className="text-sm text-negative">{error}</p>}
          <button type="submit" disabled={busy || !username.trim() || !password}
            className="flex w-full items-center justify-center gap-2 rounded-md bg-primary px-4 py-2.5 text-sm font-semibold text-white hover:bg-primary-light disabled:opacity-50">
            {busy && <Loader2 size={16} className="animate-spin" />} {busy ? "Signing in…" : "Sign in"}
          </button>
        </form>
      </main>
    </div>
  )
}
