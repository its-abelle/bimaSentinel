import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react"
import type { Officer } from "@/types/claim"
import { currentOfficer, login, logout, SESSION_EXPIRED_EVENT } from "@/lib/api"
import { AuthContext } from "@/hooks/useAuth"

export default function AuthProvider({ children }: { children: ReactNode }) {
  const [officer, setOfficer] = useState<Officer | null | undefined>(undefined)

  useEffect(() => {
    let active = true
    currentOfficer()
      .then((value) => { if (active) setOfficer(value) })
      .catch(() => { if (active) setOfficer(null) })
    const expired = () => setOfficer(null)
    window.addEventListener(SESSION_EXPIRED_EVENT, expired)
    return () => {
      active = false
      window.removeEventListener(SESSION_EXPIRED_EVENT, expired)
    }
  }, [])

  const signIn = useCallback(async (username: string, password: string) => {
    setOfficer(await login(username, password))
  }, [])

  const signOut = useCallback(async () => {
    try {
      await logout()
    } finally {
      setOfficer(null)
    }
  }, [])

  const value = useMemo(() => ({ officer, signIn, signOut }), [officer, signIn, signOut])
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}
