import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import { ErrorBoundary } from './components/ErrorBoundary'
import {
  StudioPreferencesPanel,
  bootstrapStudioPreferences,
} from './components/StudioPreferencesPanel'
import { openValidatedOutputInExplorer } from './lib/desktopFileOpener'
import { installGlobalErrorHandlers } from './lib/globalErrorHandlers'
import './index.css'

const rootElement = document.getElementById('root')

if (!rootElement) {
  throw new Error('Nirmal Studio root element was not found.')
}

bootstrapStudioPreferences()
installGlobalErrorHandlers()

createRoot(rootElement).render(
  <StrictMode>
    <ErrorBoundary scope="Nirmal Studio">
      <StudioPreferencesPanel />
      <App onOpenOutputFile={openValidatedOutputInExplorer} />
    </ErrorBoundary>
  </StrictMode>,
)
