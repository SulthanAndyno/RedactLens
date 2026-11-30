"""Custom CSS tokens and studio layout styling for the RedactLens Streamlit UI."""

STUDIO_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  --rl-bg: #0F1115;
  --rl-surface: #161920;
  --rl-surface-alt: #1C2029;
  --rl-border: #262B36;
  --rl-border-strong: #343B4A;
  --rl-text: #ECEFF4;
  --rl-text-muted: #94A3B8;
  --rl-accent: #2563EB;
  --rl-accent-hover: #3B82F6;
  --rl-ok: #10B981;
  --rl-warn: #F59E0B;
  --rl-radius-sm: 4px;
  --rl-radius-md: 6px;
  --rl-radius-lg: 8px;
}

html, body, [class*="css"] {
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--rl-text);
}

code, pre, .rl-mono {
  font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important;
}

/* Tighten top padding for an immediate studio canvas */
.block-container {
  padding-top: 1.5rem !important;
  padding-bottom: 2.5rem !important;
  max-width: 1400px !important;
}

/* Header strip */
.rl-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding-bottom: 1rem;
  margin-bottom: 1.25rem;
  border-bottom: 1px solid var(--rl-border);
}

.rl-brand-title {
  margin: 0;
  font-size: 1.5rem;
  font-weight: 700;
  letter-spacing: -0.025em;
  line-height: 1.2;
  color: var(--rl-text);
}

.rl-brand-sub {
  margin: 0.25rem 0 0 0;
  font-size: 0.875rem;
  color: var(--rl-text-muted);
  line-height: 1.4;
}

.rl-status-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  align-items: center;
}

.rl-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.375rem;
  padding: 0.3rem 0.625rem;
  font-size: 0.75rem;
  font-weight: 500;
  background: var(--rl-surface);
  border: 1px solid var(--rl-border);
  border-radius: var(--rl-radius-sm);
  color: var(--rl-text);
}

.rl-dot {
  width: 6px;
  height: 6px;
  border-radius: 50%;
  background: var(--rl-ok);
  display: inline-block;
}

.rl-dot-muted {
  background: var(--rl-warn);
}

/* Stage & inspector panels */
.rl-panel {
  background: var(--rl-surface);
  border: 1px solid var(--rl-border);
  border-radius: var(--rl-radius-lg);
  padding: 0.875rem 1rem;
}

.rl-panel-title {
  font-size: 0.8125rem;
  font-weight: 600;
  color: var(--rl-text-muted);
  margin: 0 0 0.5rem 0;
}

.rl-meta-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 1rem;
  padding: 0.625rem 0.875rem;
  margin-bottom: 0.875rem;
  background: var(--rl-surface);
  border: 1px solid var(--rl-border);
  border-radius: var(--rl-radius-md);
  font-size: 0.8125rem;
  color: var(--rl-text-muted);
}

.rl-meta-bar strong {
  color: var(--rl-text);
  font-weight: 600;
}

/* Quiet 3-column empty state */
.rl-empty-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.75rem;
  margin-top: 1rem;
}

.rl-empty-item {
  background: var(--rl-surface);
  border: 1px solid var(--rl-border);
  border-radius: var(--rl-radius-md);
  padding: 0.875rem 1rem;
}

.rl-empty-item h4 {
  margin: 0 0 0.25rem 0;
  font-size: 0.875rem;
  font-weight: 600;
  color: var(--rl-text);
}

.rl-empty-item p {
  margin: 0;
  font-size: 0.8125rem;
  line-height: 1.45;
  color: var(--rl-text-muted);
}

/* Refined interactive surfaces */
div[data-testid="stSidebar"] {
  border-right: 1px solid var(--rl-border);
}

div[data-testid="stFileUploader"] section {
  background: var(--rl-surface) !important;
  border: 1px dashed var(--rl-border-strong) !important;
  border-radius: var(--rl-radius-md) !important;
}

button[kind="primary"] {
  border-radius: var(--rl-radius-md) !important;
  font-weight: 600 !important;
}

button[kind="secondary"] {
  border-radius: var(--rl-radius-md) !important;
  border-color: var(--rl-border-strong) !important;
}

@media (max-width: 768px) {
  .rl-empty-grid {
    grid-template-columns: 1fr;
  }
}

@media (prefers-reduced-motion: reduce) {
  * {
    transition: none !important;
    animation: none !important;
  }
}
</style>
"""
