/**
 * Admin controls (such as adding a topic) are shown only when the build sets
 * VITE_ENABLE_ADMIN=true. The flag only shows the controls: the server still checks the
 * API key on every protected request, and the key itself is never part of the build.
 */
export function isAdminEnabled(): boolean {
  return import.meta.env.VITE_ENABLE_ADMIN === 'true';
}
