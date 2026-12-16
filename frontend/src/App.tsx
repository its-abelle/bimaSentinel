import { BrowserRouter, Routes, Route } from "react-router-dom"
import Layout from "@/components/layout/Layout"
import AuthProvider from "@/components/auth/AuthProvider"
import RequireAuth from "@/components/auth/RequireAuth"
import SubmitClaim from "@/pages/SubmitClaim"
import Investigation from "@/pages/Investigation"
import Dashboard from "@/pages/Dashboard"
import Login from "@/pages/Login"

export default function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <Routes>
          <Route path="/login" element={<Login />} />
          <Route element={<RequireAuth />}>
            <Route element={<Layout />}>
              <Route path="/" element={<SubmitClaim />} />
              <Route path="/claims/:id" element={<Investigation />} />
              <Route path="/dashboard" element={<Dashboard />} />
            </Route>
          </Route>
        </Routes>
      </AuthProvider>
    </BrowserRouter>
  )
}
