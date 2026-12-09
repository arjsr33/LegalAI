/** Browser API transport shared by local and separately hosted frontends. */
export function normalizeApiOrigin(value = '') {
  if (typeof value !== 'string') throw new Error('VITE_API_BASE_URL must be an origin URL.');
  if (!value.trim()) return '';
  let url;
  try { url = new URL(value.trim()); } catch { throw new Error('VITE_API_BASE_URL must be an absolute origin URL.'); }
  const local = ['localhost', '127.0.0.1', '[::1]'].includes(url.hostname);
  if (url.protocol !== 'https:' && !(local && url.protocol === 'http:')) {
    throw new Error('The API origin must use HTTPS, except for loopback development.');
  }
  if (url.username || url.password || url.pathname !== '/' || /[?#]/.test(value)) {
    throw new Error('VITE_API_BASE_URL must contain only the origin, without credentials, a path, query or fragment.');
  }
  return url.origin;
}

export function createApiClient(value = '', {fetchImpl = globalThis.fetch, onUnauthorized = () => {}} = {}) {
  const origin = normalizeApiOrigin(value);
  function apiURL(relative) {
    if (typeof relative !== 'string' || !/^\/api(?:[/?]|$)/.test(relative) || /[\\\u0000-\u0020]/.test(relative)) {
      throw new Error('API requests must use a relative /api path.');
    }
    const url = new URL(relative, 'https://api.invalid');
    if (url.origin !== 'https://api.invalid' || (url.pathname !== '/api' && !url.pathname.startsWith('/api/')) || relative.includes('#')) {
      throw new Error('API requests must stay within /api and cannot contain a fragment.');
    }
    return `${origin}${url.pathname}${url.search}`;
  }
  async function apiFetch(relative, options = {}) {
    const response = await fetchImpl(apiURL(relative), {...options, credentials: 'include'});
    // Rejected sign-in or registration credentials do not revoke an existing session.
    const isAuthSubmit = options.method === 'POST' && ['/api/session', '/api/auth/login', '/api/auth/register'].includes(relative);
    if (response.status === 401 && !isAuthSubmit) onUnauthorized();
    return response;
  }
  return {apiURL, apiFetch};
}

const unauthorizedListeners = new Set();
export function subscribeApiUnauthorized(listener) {
  unauthorizedListeners.add(listener);
  return () => unauthorizedListeners.delete(listener);
}
const client = createApiClient(import.meta.env?.VITE_API_BASE_URL ?? '', {
  onUnauthorized: () => unauthorizedListeners.forEach(listener => listener()),
});
export const apiURL = client.apiURL;
export const apiFetch = client.apiFetch;
