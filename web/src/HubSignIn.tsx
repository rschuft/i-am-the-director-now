// The Hugging Face sign-in inside the app (W16c; the Owner: "We don't need it in the setup instructions, which users
// often skip, if the app just supports the condition"): a password field for an access token, cleared after each try,
// with a link to the page that makes one; the server checks it with Hugging Face and stores it with the Hub library's
// own login. The token is never kept by the page: it is in the field only until Sign in is pressed.

import { useState, type FormEvent } from "react";
import { type HubStatus, signInHub, signOutHub } from "./apiDownloads";
import { TOKENS_URL } from "./downloadRules";

export function HubSignIn({ testid, onSignedIn }: { testid: string; onSignedIn: (status: HubStatus) => void }) {
  const [token, setToken] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const typed = token;
    setToken(""); // cleared at once: never kept in the page
    if (!typed.trim() || busy) return;
    setBusy(true);
    setError(null);
    try {
      onSignedIn(await signInHub(typed));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };
  return (
    <form className="hub-sign-in" data-testid={testid} onSubmit={(e) => void submit(e)} autoComplete="off">
      <label className="hub-sign-in-field">
        <span>Hugging Face access token</span>
        <input
          type="password"
          data-testid={`${testid}-token`}
          value={token}
          autoComplete="off"
          spellCheck={false}
          onChange={(e) => setToken(e.currentTarget.value)}
          aria-label="Hugging Face access token"
        />
      </label>
      <button type="submit" className="primary small" data-testid={`${testid}-submit`} disabled={busy || !token.trim()}>
        {busy ? "Signing in…" : "Sign in"}
      </button>
      <a className="field-note" href={TOKENS_URL} target="_blank" rel="noopener noreferrer" data-testid={`${testid}-tokens`}>
        Make a token on Hugging Face (Read access is enough)
      </a>
      {error && (
        <p className="field-error" data-testid={`${testid}-error`}>
          {error}
        </p>
      )}
    </form>
  );
}

/** Settings: signed in to Hugging Face or not (the account name), Sign in and Sign out. */
export function HubSection({ status, onChanged }: { status: HubStatus | null; onChanged: (s: HubStatus) => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  if (!status || !status.available) return null;
  const signOut = async () => {
    setBusy(true);
    setError(null);
    try {
      onChanged(await signOutHub());
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };
  return (
    <section className="settings-section" data-testid="settings-hub">
      <h3>Hugging Face</h3>
      <p className="field-note" data-testid="settings-hub-status">
        {status.signed_in
          ? `Signed in as ${status.name ?? "your account"}: the gated models (LTX-2.5, the Ingredients IC-LoRA) download with it, once you accepted their licenses.`
          : "Not signed in. The gated models (LTX-2.5, the Ingredients IC-LoRA) need a Hugging Face account that accepted their licenses; the app asks when it needs one."}
      </p>
      {status.error && <p className="ref-warning">{status.error}</p>}
      {status.signed_in ? (
        <button type="button" className="secondary small" data-testid="settings-hub-sign-out" disabled={busy} onClick={() => void signOut()}>
          Sign out
        </button>
      ) : (
        <HubSignIn testid="settings-hub-sign-in" onSignedIn={onChanged} />
      )}
      {error && <p className="field-error">{error}</p>}
    </section>
  );
}
