import React from 'react'
import ReactDOM from 'react-dom/client'
import { BrowserRouter, Routes, Route } from 'react-router-dom'
import { Navbar } from '@/components/Navbar'
import { Dashboard } from '@/pages/Dashboard'
import { AlertHistory } from '@/pages/AlertHistory'
import { Settings } from '@/pages/Settings'
import { useWebSocket } from '@/hooks/useWebSocket'
import { useState, useCallback } from 'react'
import type { Alert } from '@/types'
import '@/index.css'
import { TestVideo } from '@/pages/TestVideo'



function App() {
  const [newAlertsCount, setNewAlertsCount] = useState(0)

  const handleAlert = useCallback((_alert: Alert) => {
    setNewAlertsCount(n => n + 1)
  }, [])

  const { connected } = useWebSocket({ onAlert: handleAlert })

  const clearAlerts = useCallback(() => {
    setNewAlertsCount(0)
  }, [])

  return (
    <BrowserRouter>
      <div className="flex flex-col h-screen overflow-hidden">
        <Navbar
          wsConnected={connected}
          newAlertsCount={newAlertsCount}
          onClearAlerts={clearAlerts}
        />
        <div className="flex-1 overflow-hidden">
          <Routes>
            <Route path="/"         element={<Dashboard />} />
            <Route path="/history"  element={<AlertHistory />} />
            <Route path="/settings" element={<Settings />} />
            <Route path="/test" element={<TestVideo />} />
          </Routes>
        </div>
      </div>
    </BrowserRouter>
  )
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
)