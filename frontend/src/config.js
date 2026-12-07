const configuredApiUrl = import.meta.env.VITE_API_URL?.replace(/\/$/, "");

// The fallback keeps `npm run dev` working without a local frontend .env file.
export const API_URL = configuredApiUrl || "http://127.0.0.1:8000";

export const GOOGLE_CLIENT_ID = import.meta.env.VITE_GOOGLE_CLIENT_ID;
export const GOOGLE_REDIRECT_URI =
  import.meta.env.VITE_GOOGLE_REDIRECT_URI ||
  `${window.location.origin}/oauth-callback`;
