import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import {
  StudioPreferencesPanel,
  bootstrapStudioPreferences,
} from './components/StudioPreferencesPanel'
import './index.css'
import './studio-preferences.css'
import './studio-2027.css'
import './studio-tabs-polish.css'
import './studio-pro-theme.css'

const rootElement = document.getElementById('root')

if (!rootElement) {
  throw new Error('Nirmal Studio root element was not found.')
}

bootstrapStudioPreferences()

createRoot(rootElement).render(
  <StrictMode>
    <StudioPreferencesPanel />
    <App />
  </StrictMode>,
)
