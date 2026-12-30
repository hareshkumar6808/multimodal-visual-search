import { useEffect, useState, type ReactNode } from "react";
import { platformRequest } from "../services/backendClient";

export function AccountGate({ children }: { children: (logout: () => Promise<void>) => ReactNode }) {
  const [authenticated, setAuthenticated] = useState(false);
  const [checking, setChecking] = useState(true);
  const [register, setRegister] = useState(false);
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [claimLegacy, setClaimLegacy] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => {
    void platformRequest("GET", "/api/auth/session").then(() => setAuthenticated(true))
      .catch(() => setAuthenticated(false)).finally(() => setChecking(false));
  }, []);
  const logout = async () => {
    await platformRequest("POST", "/api/auth/logout");
    setAuthenticated(false);
    setPassword("");
  };
  if (checking) return <main className="account-screen">Checking local session…</main>;
  if (authenticated) return <>{children(logout)}</>;
  return <main className="account-screen">
    <h2>{register ? "Create a local account" : "Sign in to Visual Search"}</h2>
    <form onSubmit={(event) => {
      event.preventDefault();
      setChecking(true);
      setError("");
      void platformRequest("POST", register ? "/api/auth/register" : "/api/auth/login",
        { username, password, claim_legacy: register && claimLegacy })
        .then(() => { setAuthenticated(true); setPassword(""); })
        .catch((reason: Error) => setError(reason.message))
        .finally(() => setChecking(false));
    }}>
      <label>Username<input autoComplete="username" value={username} onChange={(e) => setUsername(e.target.value)} required /></label>
      <label>Password<input type="password" autoComplete={register ? "new-password" : "current-password"} value={password} onChange={(e) => setPassword(e.target.value)} required /></label>
      {register && <label className="check-label"><input type="checkbox" checked={claimLegacy} onChange={(e) => setClaimLegacy(e.target.checked)} /> Claim existing local history (first account only, if it is yours)</label>}
      {error && <p role="alert" className="platform-error">{error}</p>}
      <button className="secondary" type="submit">{register ? "Create account" : "Sign in"}</button>
      <button className="secondary" type="button" onClick={() => { setRegister(!register); setError(""); }}>
        {register ? "Back to sign in" : "Register"}
      </button>
    </form>
  </main>;
}
