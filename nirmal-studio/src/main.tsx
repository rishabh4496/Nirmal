import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App'
import { ErrorBoundary } from './components/ErrorBoundary'
import { openValidatedOutputInExplorer } from './lib/desktopFileOpener'
import { installGlobalErrorHandlers } from './lib/globalErrorHandlers'
import './index.css'
import './styles/tokens.css'
import './styles/app.css'
import './styles/stage.css'
import './styles/strip.css'
import './styles/deck.css'
import './styles/paint.css'
import './styles/compare.css'
import './styles/drawers.css'

const rootElement = document.getElementById('root')

if (!rootElement) {
  throw new Error('Nirmal Studio root element was not found.')
}

installGlobalErrorHandlers()

createRoot(rootElement).render(
  <StrictMode>
    <ErrorBoundary scope="Nirmal Studio">
      <App onOpenOutputFile={openValidatedOutputInExplorer} />
    </ErrorBoundary>
  </StrictMode>,
)
